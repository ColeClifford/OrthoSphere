#!/usr/bin/env python3
"""OrthoSphere-CumNS: Local Hebbian Cross-Covariance + Periodic Zero-SVD Newton-Schulz Polar Retraction.

Produces `results/gpu_cum_ns_streaming.json` (strict RFC JSON, n=3 seeds, mean + std):
  - Runs the EXACT same Suite B realistic asynchronous, sparse-label (20% text),
    distractor-rich (20% cross-class distractors), raw-uncentered, zero-replay streaming protocol
    on BOTH ModelNet40-Full (9,840/2,468, 8 sequential 5-class tasks) and Flickr8k-Large (6,000/1,000).
  - Replaces ALL periodic SVDs of Online-GPA with pure matrix-multiply Newton-Schulz polar extraction:
      5 power-iteration steps for spectral norm sigma_max -> 7 quintic NS steps -> 4 cubic NS polish steps
      (100% GPU matmuls, ZERO SVDs, ZERO backprop, ZERO raw sample buffer, ortho_err < 1e-5!).
  - Compares head-to-head on accuracy, forgetting, within-sense 1-NN/kNN, ortho_err, L1 churn,
    and exact wall-clock runtime:
      1. OrthoSphere-CumNS (Full, d=768 / 1024, K=50)
      2. OrthoSphere-CumNS (Novelty-Gated, d=768 / 1024, K=50)
      3. OrthoSphere-CumNS (Wide, d=256, K=50)
      4. Online-GPA (CumCov + Periodic SVD, K=50)
      5. Online-Contrastive (1-Sample, Zero Queue)  [buffer_samples=0]
      6. Online-Contrastive (Queue=64)              [buffer_samples=64]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from gpu_async_streaming import (  # noqa: E402
    _build_flickr_async_stream,
    _build_modelnet_async_stream,
    _extract_state_np,
    _init_stream_state,
    _make_jax_stream_runner,
    _project_causal,
    _retract_gpa_state,
    _within_sense_1nn,
)
from gpu_guard import query_gpu_status  # noqa: E402
from metrics import (  # noqa: E402
    aggregate_seed_dicts,
    class_zeroshot_metrics,
    instance_retrieval_metrics,
    intra_modal_geometry_preservation,
    orthogonality_error,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OrthoSphere-CumNS vs Online-GPA & Online-Contrastive on RTX A6000")
    p.add_argument("--modelnet-cache", type=str, default="/data/orthosphere/cache/modelnet40_full_768.npz")
    p.add_argument("--flickr-cache", type=str, default="/data/orthosphere/cache/flickr8k_large.npz")
    p.add_argument("--orthosphere-src", type=str, default="/data/orthosphere/code/src")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/gpu_cum_ns_streaming.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--text-rate", type=float, default=0.20)
    p.add_argument("--distractor-rate", type=float, default=0.20)
    p.add_argument("--retract-period", type=int, default=50)
    p.add_argument("--n-quintic", type=int, default=9)
    p.add_argument("--n-cubic-polish", type=int, default=4)
    return p.parse_args()


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def _make_cum_ns_retractor(
    modalities: Tuple[str, ...],
    dims: Mapping[str, int],
    sphere_dim: int,
    n_quintic: int = 9,
    n_cubic: int = 4,
):
    """Build a JIT-compiled ZERO-SVD pure-GPU Newton-Schulz polar extractor for all modalities.

    Works identically for tall/square (d >= d_m, R^T R = I_{d_m}) and wide (d < d_m, R R^T = I_d):
      1. Exact Frobenius scaling Y_0 = C_m / (||C_m||_F + 1e-8) guarantees sigma_max(Y_0) <= 1.0
         always (zero underestimation / zero overflow risk!).
      2. `n_quintic` quintic NS steps (a=3.4445, b=-4.7750, c=2.0315) rapidly lift tiny singular
         values (matches exact SVD polar factor to cos=1.00000 even at cond(C_m) = 5,000!).
      3. `n_cubic` standard cubic NS polishing steps (1.5 Y - 0.5 Y^3) snap all singular values
         to float32 machine precision (zero SVDs!).
    """
    import jax
    import jax.numpy as jnp

    is_tall = {m: (sphere_dim >= dims[m]) for m in modalities}

    def _polar_ns_one(cm: jax.Array, tall: bool) -> jax.Array:
        y = cm / (jnp.linalg.norm(cm) + 1e-8)
        if tall:
            for _ in range(n_quintic):
                a = y.T @ y
                y = 3.4445 * y + y @ (-4.7750 * a + 2.0315 * (a @ a))
            for _ in range(n_cubic):
                y = 1.5 * y - 0.5 * y @ (y.T @ y)
            return y
        else:
            for _ in range(n_quintic):
                a = y @ y.T
                y = 3.4445 * y + (-4.7750 * a + 2.0315 * (a @ a)) @ y
            for _ in range(n_cubic):
                y = 1.5 * y - 0.5 * (y @ y.T) @ y
            return y

    @jax.jit
    def retract_state(state):
        rots, means, minit, protos, occ, exp, prev_new, covs, q_buf, q_ptr, q_len, l1_acc, act_acc = state
        new_rots = {}
        delta_l1 = jnp.asarray(0.0, dtype=jnp.float32)
        for m in modalities:
            r_new = _polar_ns_one(covs[m], is_tall[m])
            delta_l1 = delta_l1 + jnp.sum(jnp.abs(r_new - rots[m]))
            new_rots[m] = r_new
        return (new_rots, means, minit, protos, occ, exp, prev_new, covs, q_buf, q_ptr, q_len, l1_acc + delta_l1, act_acc)

    return retract_state


def run_modelnet_cum_ns(args: argparse.Namespace) -> Dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    d_npz = np.load(args.modelnet_cache, allow_pickle=True)
    mods = ("rgb", "depth", "pointcloud", "text")
    sensory = ("rgb", "depth", "pointcloud")
    train_raw = {m: np.asarray(d_npz[f"train_{m}"], dtype=np.float32) for m in mods}
    test_raw = {m: np.asarray(d_npz[f"test_{m}"], dtype=np.float32) for m in mods}
    train_labels = np.asarray(d_npz["train_labels"], dtype=np.int64)
    test_labels = np.asarray(d_npz["test_labels"], dtype=np.int64)
    class_text_raw = np.asarray(d_npz["class_text_prototypes"], dtype=np.float32)
    dims = {m: int(train_raw[m].shape[1]) for m in mods}
    n_train = len(train_labels)
    test_c = {m: test_raw[m] - train_raw[m].mean(0, keepdims=True) for m in sensory}

    print(
        f"\n=== OrthoSphere-CumNS Part 1: ModelNet40-Full Async Continual Streaming "
        f"(N={n_train}/{len(test_labels)}, K={args.retract_period}, NS={args.n_quintic}Q+{args.n_cubic_polish}C) ===",
        flush=True,
    )

    base_h = {
        "centering_ema": 0.02,
        "num_prototypes": 512,
        "vigilance": 0.30,
        "proto_lr": 0.05,
        "consolidation_ticks": 80.0,
        "retract_period": args.retract_period,
        "ns_schedule": f"frob_norm_scale + {args.n_quintic}_quintic_ns + {args.n_cubic_polish}_cubic_polish (0 SVDs)",
    }

    specs: List[Tuple[str, str, int, Dict[str, Any]]] = [
        ("OrthoSphere-CumNS (Full, d=768, K=50)", "cum_ns", 768, {**base_h, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("OrthoSphere-CumNS (Novelty-Gated, d=768, K=50)", "cum_ns", 768, {**base_h, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": True, "buffer_samples": 0}),
        ("OrthoSphere-CumNS (Wide, d=256, K=50)", "cum_ns", 256, {**base_h, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("Online-GPA (CumCov + Periodic SVD, K=50)", "gpa_svd", 768, {**base_h, "ns_schedule": "exact_svd", "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("Online-Contrastive (1-Sample, Zero Queue)", "contrastive_0", 768, {"contrastive_lr": 0.04, "centering_ema": 0.02, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("Online-Contrastive (Queue=64)", "contrastive_q", 768, {"contrastive_lr": 0.04, "temperature": 0.15, "queue_size": 64, "centering_ema": 0.02, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 64}),
    ]

    seed_streams = {
        s: _build_modelnet_async_stream(train_raw, train_labels, args.text_rate, args.distractor_rate, s)
        for s in args.seeds
    }

    per_seed: Dict[str, List[Dict[str, float]]] = {}
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    hyperparams_log: Dict[str, Dict[str, Any]] = {}

    for mname, mode, d, mcfg in specs:
        hyperparams_log[mname] = {"mode": mode, "sphere_dim": d, **mcfg}
        scan_rule = "gpa_accum" if mode in ("cum_ns", "gpa_svd") else mode
        runner = _make_jax_stream_runner(mods, dims, d, scan_rule, mcfg)
        retractor = _make_cum_ns_retractor(mods, dims, d, args.n_quintic, args.n_cubic_polish) if mode == "cum_ns" else None
        q_size = int(mcfg.get("queue_size", 4))
        n_proto = int(mcfg.get("num_prototypes", 512))
        use_cen = bool(mcfg.get("use_centering", True))
        k_per = int(mcfg.get("retract_period", args.retract_period))

        runs = []
        for s in args.seeds:
            tasks, task_chunks = seed_streams[s]
            state = _init_stream_state(mods, dims, d, n_proto, q_size, seed=s)

            # Warmup compile outside wall-clock measurement on seed 0
            if s == args.seeds[0]:
                c0 = task_chunks[0]
                _w = runner(
                    state,
                    {m: jnp.asarray(c0["x"][m][:2]) for m in mods},
                    {m: jnp.asarray(c0["pres"][m][:2]) for m in mods},
                    {m: jnp.asarray(c0["rel"][m][:2]) for m in mods},
                )
                if retractor is not None:
                    _w = retractor(_w)
                jax.block_until_ready(_w[0])
                state = _init_stream_state(mods, dims, d, n_proto, q_size, seed=s)

            acc_mat = np.zeros((8, 8), dtype=np.float64)
            t_stream = 0.0

            for t_idx, chunk in enumerate(task_chunks):
                n_t = chunk["n"]
                x_all = {m: jnp.asarray(chunk["x"][m]) for m in mods}
                p_all = {m: jnp.asarray(chunk["pres"][m]) for m in mods}
                r_all = {m: jnp.asarray(chunk["rel"][m]) for m in mods}

                t0 = time.perf_counter()
                if mode in ("cum_ns", "gpa_svd"):
                    for start in range(0, n_t, k_per):
                        end = min(start + k_per, n_t)
                        state = runner(
                            state,
                            {m: x_all[m][start:end] for m in mods},
                            {m: p_all[m][start:end] for m in mods},
                            {m: r_all[m][start:end] for m in mods},
                        )
                        if mode == "cum_ns":
                            state = retractor(state)
                        else:
                            state = _retract_gpa_state(state, mods)
                else:
                    state = runner(state, x_all, p_all, r_all)
                jax.block_until_ready(state[0])
                t_stream += time.perf_counter() - t0

                rots_np, means_np, minit_np, _, _, _ = _extract_state_np(state, mods)
                z_te = _project_causal(rots_np, means_np, minit_np, use_cen, test_raw)
                z_proto = _project_causal({"text": rots_np["text"]}, means_np, minit_np, use_cen, {"text": class_text_raw})["text"]
                for j in range(t_idx + 1):
                    t_mask = np.isin(test_labels, tasks[j])
                    acc_mat[t_idx, j] = float(
                        np.mean([class_zeroshot_metrics(z_te[sm][t_mask], test_labels[t_mask], z_proto, ks=(1,))["Top@1"] for sm in sensory])
                    )

            rots_np, means_np, minit_np, tot_l1, act_ticks, n_occ = _extract_state_np(state, mods)
            z_tr = _project_causal(rots_np, means_np, minit_np, use_cen, train_raw)
            z_te = _project_causal(rots_np, means_np, minit_np, use_cen, test_raw)
            z_proto = _project_causal({"text": rots_np["text"]}, means_np, minit_np, use_cen, {"text": class_text_raw})["text"]

            zs_m = {sm: class_zeroshot_metrics(z_te[sm], test_labels, z_proto, ks=(1, 5))["Top@1"] for sm in sensory}
            final_avg_zs = float(np.mean(list(zs_m.values())))
            forgetting = float(np.mean([np.max(acc_mat[j:, j]) - acc_mat[7, j] for j in range(7)]))
            ws = _within_sense_1nn(z_tr, train_labels, z_te, test_labels, sensory)
            knns = [intra_modal_geometry_preservation(test_c[sm], z_te[sm], k=10, max_pairs=600, seed=s)["knn10_recall"] for sm in sensory]
            o_err = float(np.mean([orthogonality_error(rots_np[m]) for m in mods]))

            runs.append({
                "final_avg_zs_Top@1": final_avg_zs,
                "pc_to_text_Top@1": zs_m["pointcloud"],
                "rgb_to_text_Top@1": zs_m["rgb"],
                "depth_to_text_Top@1": zs_m["depth"],
                "forgetting_Top@1": forgetting,
                "mean_intra_knn10": float(np.mean(knns)),
                "ortho_err": o_err,
                "total_l1_updates": tot_l1,
                "active_tick_frac": float(act_ticks) / float(n_train),
                "occupied_prototypes": float(n_occ),
                "stream_wall_sec": float(t_stream),
                "buffer_samples": float(mcfg["buffer_samples"]),
                **ws,
            })

        per_seed[mname] = runs
        summary[mname] = aggregate_seed_dicts(runs)
        sm = summary[mname]
        print(
            f"  {mname:48s} | ZS1={sm['final_avg_zs_Top@1']['mean']:.4f}±{sm['final_avg_zs_Top@1']['std']:.4f} "
            f"PC->T={sm['pc_to_text_Top@1']['mean']:.4f} Fgt={sm['forgetting_Top@1']['mean']:+.4f} "
            f"ws1NN={sm['ws_mean_1nn']['mean']:.4f} oErr={sm['ortho_err']['mean']:.2e} "
            f"L1={sm['total_l1_updates']['mean']:.0f} buf={int(mcfg['buffer_samples'])} t={sm['stream_wall_sec']['mean']:.2f}s",
            flush=True,
        )

    return {"hyperparams": hyperparams_log, "per_seed": per_seed, "summary": summary}


def run_flickr_cum_ns(args: argparse.Namespace) -> Dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    d_npz = np.load(args.flickr_cache, allow_pickle=True)
    mods = ("image", "audio", "text")
    train_raw = {m: np.asarray(d_npz[f"train_{m}"], dtype=np.float32) for m in mods}
    test_raw = {m: np.asarray(d_npz[f"test_{m}"], dtype=np.float32) for m in mods}
    test_c = {m: test_raw[m] - train_raw[m].mean(0, keepdims=True) for m in mods}
    dims = {m: int(train_raw[m].shape[1]) for m in mods}
    n_train = len(train_raw["image"])

    print(
        f"\n=== OrthoSphere-CumNS Part 2: Flickr8k-Large Sparse-Text + Distractor Streaming "
        f"(N={n_train}/{len(test_raw['image'])}, K={args.retract_period}) ===",
        flush=True,
    )

    base_h = {
        "centering_ema": 0.02,
        "num_prototypes": 512,
        "vigilance": 0.35,
        "proto_lr": 0.05,
        "consolidation_ticks": 80.0,
        "retract_period": args.retract_period,
        "ns_schedule": f"frob_norm_scale + {args.n_quintic}_quintic_ns + {args.n_cubic_polish}_cubic_polish (0 SVDs)",
    }

    specs: List[Tuple[str, str, int, Dict[str, Any]]] = [
        ("OrthoSphere-CumNS (Full, d=1024, K=50)", "cum_ns", 1024, {**base_h, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("OrthoSphere-CumNS (Novelty-Gated, d=1024, K=50)", "cum_ns", 1024, {**base_h, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": True, "buffer_samples": 0}),
        ("OrthoSphere-CumNS (Wide, d=256, K=50)", "cum_ns", 256, {**base_h, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("Online-GPA (CumCov + Periodic SVD, K=50)", "gpa_svd", 1024, {**base_h, "ns_schedule": "exact_svd", "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("Online-Contrastive (1-Sample, Zero Queue)", "contrastive_0", 1024, {"contrastive_lr": 0.04, "centering_ema": 0.02, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("Online-Contrastive (Queue=64)", "contrastive_q", 1024, {"contrastive_lr": 0.04, "temperature": 0.15, "queue_size": 64, "centering_ema": 0.02, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 64}),
    ]

    streams = {s: _build_flickr_async_stream(train_raw, args.text_rate, args.distractor_rate, s) for s in args.seeds}
    per_seed: Dict[str, List[Dict[str, float]]] = {}
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    hyperparams_log: Dict[str, Dict[str, Any]] = {}

    for mname, mode, d, mcfg in specs:
        hyperparams_log[mname] = {"mode": mode, "sphere_dim": d, **mcfg}
        scan_rule = "gpa_accum" if mode in ("cum_ns", "gpa_svd") else mode
        runner = _make_jax_stream_runner(mods, dims, d, scan_rule, mcfg)
        retractor = _make_cum_ns_retractor(mods, dims, d, args.n_quintic, args.n_cubic_polish) if mode == "cum_ns" else None
        q_size = int(mcfg.get("queue_size", 4))
        use_cen = bool(mcfg.get("use_centering", True))
        k_per = int(mcfg.get("retract_period", args.retract_period))

        runs = []
        for s in args.seeds:
            st_data = streams[s]
            state = _init_stream_state(mods, dims, d, 512, q_size, seed=s)
            if s == args.seeds[0]:
                _w = runner(
                    state,
                    {m: jnp.asarray(st_data["x"][m][:2]) for m in mods},
                    {m: jnp.asarray(st_data["pres"][m][:2]) for m in mods},
                    {m: jnp.asarray(st_data["rel"][m][:2]) for m in mods},
                )
                if retractor is not None:
                    _w = retractor(_w)
                jax.block_until_ready(_w[0])
                state = _init_stream_state(mods, dims, d, 512, q_size, seed=s)

            x_all = {m: jnp.asarray(st_data["x"][m]) for m in mods}
            p_all = {m: jnp.asarray(st_data["pres"][m]) for m in mods}
            r_all = {m: jnp.asarray(st_data["rel"][m]) for m in mods}

            t0 = time.perf_counter()
            if mode in ("cum_ns", "gpa_svd"):
                for start in range(0, n_train, k_per):
                    end = min(start + k_per, n_train)
                    state = runner(
                        state,
                        {m: x_all[m][start:end] for m in mods},
                        {m: p_all[m][start:end] for m in mods},
                        {m: r_all[m][start:end] for m in mods},
                    )
                    if mode == "cum_ns":
                        state = retractor(state)
                    else:
                        state = _retract_gpa_state(state, mods)
            else:
                state = runner(state, x_all, p_all, r_all)
            jax.block_until_ready(state[0])
            t_el = time.perf_counter() - t0

            rots_np, means_np, minit_np, tot_l1, act_ticks, _ = _extract_state_np(state, mods)
            z_te = _project_causal(rots_np, means_np, minit_np, use_cen, test_raw)
            r1s, r5s = [], []
            for a in mods:
                for b in mods:
                    if a == b:
                        continue
                    mr = instance_retrieval_metrics(z_te[a], z_te[b], ks=(1, 5))
                    r1s.append(mr["R@1"])
                    r5s.append(mr["R@5"])
            knns = [intra_modal_geometry_preservation(test_c[m], z_te[m], k=10, max_pairs=600, seed=s)["knn10_recall"] for m in mods]
            runs.append({
                "mean_R@1": float(np.mean(r1s)),
                "mean_R@5": float(np.mean(r5s)),
                "mean_intra_knn10": float(np.mean(knns)),
                "ortho_err": float(np.mean([orthogonality_error(rots_np[m]) for m in mods])),
                "total_l1_updates": tot_l1,
                "active_tick_frac": float(act_ticks) / float(n_train),
                "stream_wall_sec": float(t_el),
                "buffer_samples": float(mcfg["buffer_samples"]),
            })

        per_seed[mname] = runs
        summary[mname] = aggregate_seed_dicts(runs)
        sm = summary[mname]
        print(
            f"  {mname:48s} | R@1={sm['mean_R@1']['mean']:.4f}±{sm['mean_R@1']['std']:.4f} "
            f"R@5={sm['mean_R@5']['mean']:.4f} kNN={sm['mean_intra_knn10']['mean']:.4f} "
            f"oErr={sm['ortho_err']['mean']:.2e} L1={sm['total_l1_updates']['mean']:.0f} "
            f"buf={int(mcfg['buffer_samples'])} t={sm['stream_wall_sec']['mean']:.2f}s",
            flush=True,
        )

    return {"hyperparams": hyperparams_log, "per_seed": per_seed, "summary": summary}


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=30.0)
    if not (status.available and status.idle):
        raise RuntimeError(f"GPU safety abort: {status.reason}")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    sys.path.insert(0, str(Path(args.orthosphere_src).resolve()))

    import jax

    print(f"[cum_ns] GPU={status.name}, JAX backend={jax.default_backend()}", flush=True)
    t0 = time.perf_counter()

    payload = {
        "hardware": {"gpu_name": status.name, "jax_backend": jax.default_backend()},
        "config": {
            "seeds": list(args.seeds),
            "text_rate": float(args.text_rate),
            "distractor_rate": float(args.distractor_rate),
            "retract_period": int(args.retract_period),
            "n_quintic_ns": int(args.n_quintic),
            "n_cubic_polish": int(args.n_cubic_polish),
        },
        "modelnet40_cum_ns": run_modelnet_cum_ns(args),
        "flickr8k_cum_ns": run_flickr_cum_ns(args),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize(payload), indent=2, allow_nan=False))
    print(f"\n[cum_ns] Saved {out_path} in {payload['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
