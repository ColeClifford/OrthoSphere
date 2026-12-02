#!/usr/bin/env python3
"""Baseline Fairness Audit on RTX A6000 (`results/gpu_fairness_checks.json`).

Two surgical fairness audits requested for v6 paper integrity (n=3 seeds, mean + std, strict RFC JSON):
  Part 1 (`m32_tuning_audit`):
    - Exact M=32, d=256 synthetic setup from `gpu_scaling_bench.py` (3 seeds).
    - Sweeps lr in {3e-3, 1e-2, 3e-2} x steps in {400, 800} for BOTH `Pairwise-CLIP-Shared`
      and `CentroBind` (plus `OrthoSphere-QR` reference at lr=2e-2, steps=200 & 400),
      testing honestly whether their M=32 drop was learning-rate/step-budget tuning vs. intrinsic high-M lag.
  Part 2 (`gram_native_scoring_modelnet40`):
    - Exact ModelNet40-Full (`modelnet40_full_768.npz`, d=768, steps=250, lr=1e-2, bs=128, 3 seeds)
      `GRAMAligner` evaluated under ALL THREE scoring rules:
        (a) `signed_cosine`               : z_q . z_g
        (b) `native_2way_gram_abs_cos`    : |z_q . z_g|  (strictly monotonic with -sqrt(det G(z_q, z_g)))
        (c) `native_4way_gram_volume`     : -sqrt(det G(z_rgb, z_depth, z_pc, p_text_c)) for multimodal ZS
      Also evaluates `GRAM` trained at 500 steps (2x budget) to rule out under-training.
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
from gpu_guard import query_gpu_status  # noqa: E402
from gpu_scaling_bench import _eval_synth, _make_synth_data  # noqa: E402
from metrics import (  # noqa: E402
    aggregate_seed_dicts,
    class_zeroshot_metrics,
    instance_retrieval_metrics,
    intra_modal_geometry_preservation,
    l2_normalize_np,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fairness Audit: M=32 Tuning + GRAM Native Volume Scoring")
    p.add_argument("--modelnet-cache", type=str, default="/data/orthosphere/cache/modelnet40_full_768.npz")
    p.add_argument("--orthosphere-src", type=str, default="/data/orthosphere/code/src")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/gpu_fairness_checks.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    return p.parse_args()


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Part 1: M=32, d=256 LR & Step-Budget Fairness Sweep (CLIP-Shared & CentroBind)
# ---------------------------------------------------------------------------

def run_m32_tuning_audit(seeds: Sequence[int]) -> Dict[str, Any]:
    import jax
    import numpy as np
    from orthosphere import (
        BaselineConfig,
        CentroBindAligner,
        OrthoSphereConfig,
        PairwiseCLIPAligner,
        SphericalAligner,
    )

    m_cnt = 32
    d = 256
    lrs = [3e-3, 1e-2, 3e-2]
    step_list = [400, 800]

    print(f"\n=== Fairness Part 1: M={m_cnt}, d={d} Tuning Audit (CLIP-Shared & CentroBind) ===", flush=True)

    per_seed: Dict[str, List[Dict[str, float]]] = {}
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}

    # Reference: OrthoSphere-QR at default steps=200 & steps=400
    for steps in (200, 400):
        key = f"OrthoSphere-QR (lr=2e-2, steps={steps})"
        runs = []
        for s in seeds:
            dims, tr, te = _make_synth_data(m_count=m_cnt, sphere_dim=d, n_concepts=24, n_per_concept=12, seed=s + 100 * m_cnt)
            mods = tuple(dims.keys())
            t0 = time.perf_counter()
            mdl = SphericalAligner(dims, sphere_dim=d, parameterization="qr", init_mode="haar", normalize_inputs=False, seed=s)
            mdl.fit_offline(tr, cfg=OrthoSphereConfig(steps=steps, lr=2e-2, uniformity_weight=0.2, batch_size=128, num_slices=64, seed=s))
            jax.block_until_ready(mdl.project(mods[0], te[mods[0]][:2]))
            t_el = time.perf_counter() - t0
            ev = _eval_synth(mods, mdl.project, te, seed=s)
            ev["train_wall_sec"] = float(t_el)
            runs.append(ev)
        per_seed[key] = runs
        summary[key] = aggregate_seed_dicts(runs)
        sm = summary[key]
        print(f"  {key:46s} | R@1={sm['mean_R@1']['mean']:.4f}±{sm['mean_R@1']['std']:.4f} kNN={sm['mean_intra_knn']['mean']:.4f} t={sm['train_wall_sec']['mean']:.2f}s", flush=True)

    # Sweep CLIP-Shared & CentroBind across lr x steps
    best_by_method: Dict[str, Dict[str, Any]] = {}
    for mname, cls, extra_kw in [
        ("Pairwise-CLIP-Shared", PairwiseCLIPAligner, {"shared_head": True}),
        ("CentroBind", CentroBindAligner, {}),
    ]:
        best_r1 = -1.0
        best_entry: Dict[str, Any] = {}
        for lr in lrs:
            for steps in step_list:
                key = f"{mname} (lr={lr:.0e}, steps={steps})"
                runs = []
                for s in seeds:
                    dims, tr, te = _make_synth_data(m_count=m_cnt, sphere_dim=d, n_concepts=24, n_per_concept=12, seed=s + 100 * m_cnt)
                    mods = tuple(dims.keys())
                    t0 = time.perf_counter()
                    mdl = cls(dims, sphere_dim=d, normalize_inputs=False, seed=s, **extra_kw)
                    mdl.fit(tr, cfg=BaselineConfig(steps=steps, lr=lr, batch_size=128, seed=s))
                    jax.block_until_ready(mdl.project(mods[0], te[mods[0]][:2]))
                    t_el = time.perf_counter() - t0
                    ev = _eval_synth(mods, mdl.project, te, seed=s)
                    ev["train_wall_sec"] = float(t_el)
                    runs.append(ev)
                per_seed[key] = runs
                summary[key] = aggregate_seed_dicts(runs)
                sm = summary[key]
                r1_m = sm["mean_R@1"]["mean"]
                if r1_m > best_r1:
                    best_r1 = r1_m
                    best_entry = {
                        "config_key": key,
                        "lr": lr,
                        "steps": steps,
                        "mean_R@1": sm["mean_R@1"],
                        "mean_intra_knn": sm["mean_intra_knn"],
                        "train_wall_sec": sm["train_wall_sec"],
                    }
                print(f"  {key:46s} | R@1={sm['mean_R@1']['mean']:.4f}±{sm['mean_R@1']['std']:.4f} kNN={sm['mean_intra_knn']['mean']:.4f} t={sm['train_wall_sec']['mean']:.2f}s", flush=True)
        best_by_method[mname] = best_entry

    return {
        "setup": {"m_count": m_cnt, "sphere_dim": d, "n_concepts": 24, "n_per_concept": 12, "seeds": list(seeds), "lrs": lrs, "steps_list": step_list},
        "best_by_method": best_by_method,
        "per_seed": per_seed,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Part 2: GRAM Native Gramian Volume Scoring on ModelNet40-Full
# ---------------------------------------------------------------------------

def _gram_4way_volume_zs(
    z_rgb: "np.ndarray",
    z_depth: "np.ndarray",
    z_pc: "np.ndarray",
    z_proto: "np.ndarray",
    labels: "np.ndarray",
) -> Dict[str, float]:
    """Compute exact 4-way Gramian volume V(z_rgb_i, z_depth_i, z_pc_i, p_c) = sqrt(det G)
    for every test object i and candidate class prototype c in {0..39}, predicting argmin_c V.
    """
    import numpy as np

    r = l2_normalize_np(z_rgb)
    d = l2_normalize_np(z_depth)
    p = l2_normalize_np(z_pc)
    t = l2_normalize_np(z_proto)
    n = len(labels)
    c_num = len(t)

    # Precompute sensory-sensory inner products per sample: (N,)
    rd = np.sum(r * d, axis=1)
    rp = np.sum(r * p, axis=1)
    dp = np.sum(d * p, axis=1)

    # Sensory-text inner products: (N, C)
    rt = r @ t.T
    dt = d @ t.T
    pt = p @ t.T

    # Build (N, C, 4, 4) Gram matrices
    g = np.zeros((n, c_num, 4, 4), dtype=np.float64)
    for k in range(4):
        g[:, :, k, k] = 1.0 + 1e-6
    g[:, :, 0, 1] = g[:, :, 1, 0] = rd[:, None]
    g[:, :, 0, 2] = g[:, :, 2, 0] = rp[:, None]
    g[:, :, 1, 2] = g[:, :, 2, 1] = dp[:, None]
    g[:, :, 0, 3] = g[:, :, 3, 0] = rt
    g[:, :, 1, 3] = g[:, :, 3, 1] = dt
    g[:, :, 2, 3] = g[:, :, 3, 2] = pt

    # Exact determinant of each 4x4 Gram matrix -> smaller volume = stronger multimodal alignment
    dets = np.linalg.det(g)  # (N, C)
    order = np.argsort(dets, axis=1)
    top1 = float(np.mean(order[:, 0] == labels))
    top5 = float(np.mean(np.any(order[:, :5] == labels[:, None], axis=1)))
    return {"gram_4way_vol_Top@1": top1, "gram_4way_vol_Top@5": top5}


def _gram_3way_volume_zs(
    z_a: "np.ndarray",
    z_b: "np.ndarray",
    z_proto: "np.ndarray",
    labels: "np.ndarray",
) -> float:
    """Exact 3-way Gramian volume V(z_a_i, z_b_i, p_c) Top@1."""
    import numpy as np

    a = l2_normalize_np(z_a)
    b = l2_normalize_np(z_b)
    t = l2_normalize_np(z_proto)
    ab = np.sum(a * b, axis=1)[:, None]
    at = a @ t.T
    bt = b @ t.T
    # Exact 3x3 determinant: 1 + 2*ab*at*bt - ab^2 - at^2 - bt^2
    det3 = 1.0 + 2.0 * ab * at * bt - ab * ab - at * at - bt * bt
    pred = np.argmin(det3, axis=1)
    return float(np.mean(pred == labels))


def run_gram_modelnet40_audit(cache_path: str, seeds: Sequence[int]) -> Dict[str, Any]:
    import jax
    import numpy as np
    from orthosphere import BaselineConfig, GRAMAligner
    from run_public_benchmarks import _load_suite

    suite = _load_suite(cache_path)
    dims = suite["dims"]
    sensory = ("rgb", "depth", "pointcloud")
    d = 768

    print(f"\n=== Fairness Part 2: GRAM Native Gramian Volume Scoring on ModelNet40-Full (d={d}) ===", flush=True)
    per_seed: Dict[str, List[Dict[str, float]]] = {}
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}

    for steps in (250, 500):
        key = f"GRAM (steps={steps}, lr=1e-2)"
        runs = []
        for s in seeds:
            t0 = time.perf_counter()
            mdl = GRAMAligner(dims, sphere_dim=d, normalize_inputs=False, seed=s)
            mdl.fit(suite["train_c"], cfg=BaselineConfig(steps=steps, lr=1e-2, batch_size=128, weight_decay=1e-4, seed=s))
            jax.block_until_ready(mdl.project("rgb", suite["test_c"]["rgb"][:2]))
            t_el = time.perf_counter() - t0

            z_te = {m: np.asarray(mdl.project(m, suite["test_c"][m]), dtype=np.float32) for m in suite["modalities"]}
            z_proto = np.asarray(mdl.project("text", suite["class_text_proto_c"]), dtype=np.float32)
            y_te = suite["test_labels"]

            # 1) Signed cosine vs 2) Native 2-way Gramian volume (|cos| <-> 1 - det G_2x2)
            row: Dict[str, float] = {"train_wall_sec": float(t_el)}
            for mode_tag, use_abs in [("signed_cos", False), ("gram_2way_abs_cos", True)]:
                zs1s, zs5s, r1s = [], [], []
                for sm in sensory:
                    cr = class_zeroshot_metrics(z_te[sm], y_te, z_proto, ks=(1, 5), use_abs_sim=use_abs)
                    row[f"{mode_tag}_{sm}_to_text_Top@1"] = cr["Top@1"]
                    zs1s.append(cr["Top@1"])
                    zs5s.append(cr["Top@5"])
                for a in sensory:
                    for b in sensory:
                        if a != b:
                            r1s.append(instance_retrieval_metrics(z_te[a], z_te[b], ks=(1,), use_abs_sim=use_abs)["R@1"])
                row[f"{mode_tag}_mean_zs_Top@1"] = float(np.mean(zs1s))
                row[f"{mode_tag}_mean_zs_Top@5"] = float(np.mean(zs5s))
                row[f"{mode_tag}_mean_R@1"] = float(np.mean(r1s))

            # 3) Native multi-way Gramian volume scoring (3-way and 4-way det G)
            row.update(_gram_4way_volume_zs(z_te["rgb"], z_te["depth"], z_te["pointcloud"], z_proto, y_te))
            row["gram_3way_rgb_depth_Top@1"] = _gram_3way_volume_zs(z_te["rgb"], z_te["depth"], z_proto, y_te)
            row["gram_3way_rgb_pc_Top@1"] = _gram_3way_volume_zs(z_te["rgb"], z_te["pointcloud"], z_proto, y_te)
            row["gram_3way_depth_pc_Top@1"] = _gram_3way_volume_zs(z_te["depth"], z_te["pointcloud"], z_proto, y_te)

            knns = [
                intra_modal_geometry_preservation(suite["test_c"][sm], z_te[sm], k=10, max_pairs=600, seed=s)["knn10_recall"]
                for sm in sensory
            ]
            row["mean_intra_knn10"] = float(np.mean(knns))
            runs.append(row)

        per_seed[key] = runs
        summary[key] = aggregate_seed_dicts(runs)
        sm = summary[key]
        print(
            f"  {key:28s} | signed ZS1={sm['signed_cos_mean_zs_Top@1']['mean']:.4f}±{sm['signed_cos_mean_zs_Top@1']['std']:.4f} "
            f"R1={sm['signed_cos_mean_R@1']['mean']:.4f} | "
            f"2way|cos| ZS1={sm['gram_2way_abs_cos_mean_zs_Top@1']['mean']:.4f}±{sm['gram_2way_abs_cos_mean_zs_Top@1']['std']:.4f} "
            f"R1={sm['gram_2way_abs_cos_mean_R@1']['mean']:.4f} | "
            f"4wayVol ZS1={sm['gram_4way_vol_Top@1']['mean']:.4f}±{sm['gram_4way_vol_Top@1']['std']:.4f} | "
            f"kNN={sm['mean_intra_knn10']['mean']:.4f} t={sm['train_wall_sec']['mean']:.2f}s",
            flush=True,
        )

    return {"setup": {"dataset": "modelnet40_full_768", "sphere_dim": d, "seeds": list(seeds)}, "per_seed": per_seed, "summary": summary}


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=30.0)
    if not (status.available and status.idle):
        raise RuntimeError(f"GPU safety abort: {status.reason}")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    sys.path.insert(0, str(Path(args.orthosphere_src).resolve()))

    import jax

    print(f"[fairness] GPU={status.name}, JAX backend={jax.default_backend()}", flush=True)
    t0 = time.perf_counter()

    payload = {
        "hardware": {"gpu_name": status.name, "jax_backend": jax.default_backend()},
        "m32_tuning_audit": run_m32_tuning_audit(args.seeds),
        "gram_native_scoring_modelnet40": run_gram_modelnet40_audit(args.modelnet_cache, args.seeds),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize(payload), indent=2, allow_nan=False))
    print(f"\n[fairness] Saved {out_path} in {payload['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
