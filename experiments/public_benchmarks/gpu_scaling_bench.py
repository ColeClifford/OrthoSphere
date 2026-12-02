#!/usr/bin/env python3
"""RTX A6000 GPU wall-clock & high-d / high-M scaling benchmark for OrthoSphere.

Directly tests high-dimensional foundation-scale regime d in {64, 256, 512, 768, 1024, 2048}
and modality count M in {2, 4, 8, 16, 32} on GPU:
  Part A: Single-step retraction micro-benchmark (1-step NS, 2-step NS, QR, Cayley, SVD)
          for square (d, d) and tall (d, d/2) frames with proper warmup + block_until_ready().
  Part B: End-to-end high-d scaling (d in {64..2048}, M=4, 3 seeds) on GPU.
  Part C: End-to-end high-M scaling (M in {2..32}, d=256, 3 seeds) on GPU.

GPU safety: checks nvidia-smi via gpu_guard.query_gpu_status() before initializing JAX GPU.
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
from metrics import aggregate_seed_dicts, instance_retrieval_metrics, intra_modal_geometry_preservation  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RTX A6000 GPU scaling & latency benchmark")
    p.add_argument("--orthosphere-src", type=str, default="/data/orthosphere/code/src")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/gpu_scaling_bench.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--micro-reps", type=int, default=40)
    return p.parse_args()


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def _make_synth_data(
    m_count: int,
    sphere_dim: int,
    n_concepts: int = 24,
    n_per_concept: int = 16,
    noise: float = 0.08,
    seed: int = 0,
) -> Tuple[Dict[str, int], Dict[str, Any], Dict[str, Any]]:
    """Generate clean multimodal synthetic dataset with heterogeneous dimensions <= d."""
    import numpy as np
    from orthosphere.mub import haar_orthonormal

    rng = np.random.default_rng(seed)
    # Latent concepts on S^{d-1}
    raw_c = rng.standard_normal((n_concepts, sphere_dim)).astype(np.float32)
    raw_c /= np.linalg.norm(raw_c, axis=-1, keepdims=True) + 1e-8

    dims: Dict[str, int] = {}
    train_data: Dict[str, np.ndarray] = {}
    test_data: Dict[str, np.ndarray] = {}

    # Alternate full-dim d and half-dim d//2 across modalities to exercise both square & tall Stiefel
    for m_idx in range(m_count):
        name = f"m{m_idx}"
        dm = sphere_dim if (m_idx % 2 == 0) else max(16, sphere_dim // 2)
        dims[name] = dm
        # Ground-truth isometric embedding Q_m in St(dm, d) -> latent -> modality view x = Q_m^T c
        q_m = haar_orthonormal(rng, sphere_dim, dm).astype(np.float32)  # (d, dm)
        proto_m = raw_c @ q_m  # (C, dm)
        proto_m /= np.linalg.norm(proto_m, axis=-1, keepdims=True) + 1e-8

        tr_list = []
        for c in range(n_concepts):
            eps = noise * rng.standard_normal((n_per_concept, dm)).astype(np.float32)
            v = proto_m[c][None, :] + eps
            v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8
            tr_list.append(v)
        train_data[name] = np.concatenate(tr_list, axis=0)
        # Clean held-out prototypes + noisy test views (1 per concept for fast exact R@1)
        te_eps = noise * rng.standard_normal((n_concepts, dm)).astype(np.float32)
        te = proto_m + te_eps
        te /= np.linalg.norm(te, axis=-1, keepdims=True) + 1e-8
        test_data[name] = te

    return dims, train_data, test_data


def _fit_online_gpu_ns(
    dims: Mapping[str, int],
    train_data: Mapping[str, Any],
    sphere_dim: int,
    epochs: int = 8,
    lr: float = 0.08,
    ortho_lr: float = 0.5,
    delta_floor: float = 0.5,
    seed: int = 0,
) -> Tuple[Dict[str, Any], float]:
    """Exact rank-1 LOO delta + 1-step cubic Newton-Schulz compiled with jax.lax.scan on GPU.

    Implements the identical mathematical rule as SphericalAligner.fit_online_local(rule='delta'),
    vectorized across samples via lax.scan so RTX A6000 runs zero-overhead GPU kernels.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    from orthosphere.loss import EPS
    from orthosphere.mub import haar_orthonormal

    mods = tuple(dims.keys())
    rng = np.random.default_rng(seed)
    init_rots = {m: jnp.asarray(haar_orthonormal(rng, sphere_dim, dims[m]), dtype=jnp.float32) for m in mods}
    x_gpu = {m: jnp.asarray(train_data[m], dtype=jnp.float32) for m in mods}
    n_total = int(x_gpu[mods[0]].shape[0])

    # Pre-build shuffled index schedule across epochs
    idx_all = np.concatenate([rng.permutation(n_total) for _ in range(epochs)]).astype(np.int32)
    idx_gpu = jnp.asarray(idx_all)

    @jax.jit
    def run_scan(rots_init, xs, order):
        def body(rots, idx):
            # Project all active modalities for sample idx
            raw_y = {m: rots[m] @ xs[m][idx] for m in mods}
            zs = {m: raw_y[m] / jnp.sqrt(jnp.dot(raw_y[m], raw_y[m]) + EPS * EPS) for m in mods}
            z_sum = sum(zs.values())

            new_rots = {}
            for m in mods:
                loo = z_sum - zs[m]
                loo_n = jnp.sqrt(jnp.dot(loo, loo) + EPS * EPS)
                target = loo / loo_n
                x_m = xs[m][idx]
                err = target - raw_y[m]
                denom = jnp.dot(x_m, x_m) + delta_floor
                r_m = rots[m] + (lr / denom) * jnp.outer(err, x_m)
                # 1-step cubic Newton-Schulz retraction
                r_m = r_m + ortho_lr * (r_m - r_m @ (r_m.T @ r_m))
                new_rots[m] = r_m
            return new_rots, None

        final_rots, _ = jax.lax.scan(body, rots_init, order)
        return final_rots

    # Warmup compile on 4 steps
    _w = run_scan(init_rots, x_gpu, idx_gpu[:4])
    jax.block_until_ready(_w)

    t0 = time.perf_counter()
    rots_out = run_scan(init_rots, x_gpu, idx_gpu)
    jax.block_until_ready(rots_out)
    elapsed = time.perf_counter() - t0
    return {m: np.asarray(rots_out[m]) for m in mods}, float(elapsed)


def run_part_a_microbench(dims_list: Sequence[int], reps: int) -> Dict[str, Any]:
    """Single-step Stiefel retraction micro-benchmark on RTX A6000."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from orthosphere.loss import cayley_orthogonal, project_orthogonal_qr

    print("\n=== Part A: GPU Single-Step Retraction Micro-Benchmark ===", flush=True)
    results: Dict[str, Any] = {"square": {}, "tall_half": {}}

    for shape_mode in ("square", "tall_half"):
        for d in dims_list:
            dm = d if shape_mode == "square" else max(16, d // 2)
            key = jax.random.PRNGKey(d + (0 if shape_mode == "square" else 10000))
            w_init = project_orthogonal_qr(jax.random.normal(key, (d, dm), dtype=jnp.float32))
            # Perturb slightly like a rank-1 delta step
            u = jax.random.normal(jax.random.PRNGKey(1), (d,), dtype=jnp.float32)
            v = jax.random.normal(jax.random.PRNGKey(2), (dm,), dtype=jnp.float32)
            u = u / jnp.linalg.norm(u)
            v = v / jnp.linalg.norm(v)
            w_pert = w_init + 0.08 * jnp.outer(u, v)
            s_sq = 0.25 * jax.random.normal(jax.random.PRNGKey(3), (d, d), dtype=jnp.float32)
            jax.block_until_ready((w_pert, s_sq))

            @jax.jit
            def ns_1step(w):
                return 1.5 * w - 0.5 * (w @ (w.T @ w))

            @jax.jit
            def ns_2step(w):
                w1 = 1.5 * w - 0.5 * (w @ (w.T @ w))
                return 1.5 * w1 - 0.5 * (w1 @ (w1.T @ w1))

            @jax.jit
            def qr_retract(w):
                return project_orthogonal_qr(w)

            @jax.jit
            def cayley_retract(s):
                return cayley_orthogonal(s, out_cols=dm)

            @jax.jit
            def svd_polar(w):
                uu, _, vt = jnp.linalg.svd(w, full_matrices=False)
                return uu @ vt

            ops = [
                ("ns_1step", ns_1step, w_pert),
                ("ns_2step", ns_2step, w_pert),
                ("qr", qr_retract, w_pert),
                ("cayley", cayley_retract, s_sq),
                ("svd_polar", svd_polar, w_pert),
            ]
            row: Dict[str, Any] = {"d": int(d), "d_m": int(dm)}
            for op_name, fn, arg in ops:
                # Warmup 5 iterations
                for _ in range(5):
                    jax.block_until_ready(fn(arg))
                times_ms = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    out = fn(arg)
                    jax.block_until_ready(out)
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                arr = np.array(times_ms, dtype=np.float64)
                # Compute resulting ortho error once
                res_mat = np.asarray(fn(arg), dtype=np.float64)
                oerr = float(np.sum((res_mat.T @ res_mat - np.eye(dm)) ** 2))
                row[op_name] = {
                    "median_ms": float(np.median(arr)),
                    "mean_ms": float(np.mean(arr)),
                    "std_ms": float(np.std(arr, ddof=1)),
                    "ortho_err": oerr,
                }
            row["speedup_ns1_vs_svd"] = row["svd_polar"]["median_ms"] / max(row["ns_1step"]["median_ms"], 1e-9)
            row["speedup_ns1_vs_qr"] = row["qr"]["median_ms"] / max(row["ns_1step"]["median_ms"], 1e-9)
            results[shape_mode][str(d)] = row
            print(
                f"  [{shape_mode:9s} d={d:4d}x{dm:4d}] NS1={row['ns_1step']['median_ms']:6.3f}ms "
                f"NS2={row['ns_2step']['median_ms']:6.3f}ms QR={row['qr']['median_ms']:6.3f}ms "
                f"Cayley={row['cayley']['median_ms']:6.3f}ms SVD={row['svd_polar']['median_ms']:7.3f}ms "
                f"(NS1 vs SVD: {row['speedup_ns1_vs_svd']:5.1f}x)",
                flush=True,
            )
    return results


def _eval_synth(
    mods: Sequence[str],
    proj_fn,
    test_data: Mapping[str, Any],
    seed: int,
    pairwise_model: Any = None,
    use_abs: bool = False,
) -> Dict[str, float]:
    import numpy as np

    # Sample up to 6 directed pairs if M is large (keep evaluation O(1) at M=32)
    z_te = {m: np.asarray(proj_fn(m, test_data[m]), dtype=np.float32) for m in mods}
    r1s = []
    pair_list = []
    if len(mods) <= 6:
        for i in range(len(mods)):
            for j in range(len(mods)):
                if i != j:
                    pair_list.append((mods[i], mods[j]))
    else:
        for i in range(len(mods)):
            pair_list.append((mods[i], mods[(i + 1) % len(mods)]))
            pair_list.append((mods[i], mods[(i + len(mods) // 2) % len(mods)]))

    for src, dst in pair_list:
        if pairwise_model is not None:
            zq = np.asarray(pairwise_model.project_pair(src, dst, test_data[src]), dtype=np.float32)
            zg = np.asarray(pairwise_model.project_pair(dst, src, test_data[dst]), dtype=np.float32)
        else:
            zq, zg = z_te[src], z_te[dst]
        r1s.append(instance_retrieval_metrics(zq, zg, ks=(1,), use_abs_sim=use_abs)["R@1"])

    knns = [
        intra_modal_geometry_preservation(test_data[m], z_te[m], k=min(10, len(test_data[m]) - 1), seed=seed)[
            f"knn{min(10, len(test_data[m]) - 1)}_recall"
        ]
        for m in mods[:4]
    ]
    return {"mean_R@1": float(np.mean(r1s)), "mean_intra_knn": float(np.mean(knns))}


def run_part_b_high_d(dims_list: Sequence[int], seeds: Sequence[int], steps: int) -> Dict[str, Any]:
    """High-d end-to-end training scaling on RTX A6000 (M=4)."""
    import jax
    import numpy as np
    from orthosphere import (
        BaselineConfig,
        CentroBindAligner,
        GPAAligner,
        GRAMAligner,
        OrthoSphereConfig,
        PairwiseCLIPAligner,
        SphericalAligner,
        SymileAligner,
    )

    print("\n=== Part B: High-d End-to-End Scaling (M=4, RTX A6000) ===", flush=True)
    out: Dict[str, Any] = {}
    methods = [
        "OrthoSphere-QR",
        "OrthoSphere-Cayley",
        "OrthoSphere-Online-GPU",
        "Pairwise-CLIP-Shared",
        "CentroBind",
        "Symile",
        "GRAM",
        "GPA",
    ]
    for d in dims_list:
        out[str(d)] = {"per_seed": {}, "summary": {}}
        for method in methods:
            runs = []
            for s in seeds:
                dims, tr, te = _make_synth_data(m_count=4, sphere_dim=d, n_concepts=24, n_per_concept=16, seed=s + d)
                mods = tuple(dims.keys())
                if method == "OrthoSphere-Online-GPU":
                    rots, t_sec = _fit_online_gpu_ns(dims, tr, sphere_dim=d, epochs=6, lr=0.08, seed=s)
                    ev = _eval_synth(mods, lambda m, x: (x @ rots[m].T), te, seed=s)
                    oerr = float(np.mean([np.sum((rots[m].T @ rots[m] - np.eye(dims[m])) ** 2) for m in mods]))
                    n_params = float(sum(d * dm for dm in dims.values()))
                else:
                    t0 = time.perf_counter()
                    if method == "OrthoSphere-QR":
                        mdl = SphericalAligner(dims, sphere_dim=d, parameterization="qr", init_mode="haar", normalize_inputs=False, seed=s)
                        mdl.fit_offline(tr, cfg=OrthoSphereConfig(steps=steps, lr=2e-2, uniformity_weight=0.2, batch_size=128, num_slices=64, seed=s))
                    elif method == "OrthoSphere-Cayley":
                        mdl = SphericalAligner(dims, sphere_dim=d, parameterization="cayley", init_mode="haar", normalize_inputs=False, seed=s)
                        mdl.fit_offline(tr, cfg=OrthoSphereConfig(steps=steps, lr=2e-2, uniformity_weight=0.2, batch_size=128, num_slices=64, seed=s))
                    elif method == "Pairwise-CLIP-Shared":
                        mdl = PairwiseCLIPAligner(dims, sphere_dim=d, shared_head=True, normalize_inputs=False, seed=s)
                        mdl.fit(tr, cfg=BaselineConfig(steps=steps, lr=1e-2, batch_size=128, seed=s))
                    elif method == "CentroBind":
                        mdl = CentroBindAligner(dims, sphere_dim=d, normalize_inputs=False, seed=s)
                        mdl.fit(tr, cfg=BaselineConfig(steps=steps, lr=1e-2, batch_size=128, seed=s))
                    elif method == "Symile":
                        mdl = SymileAligner(dims, sphere_dim=d, normalize_inputs=False, seed=s)
                        mdl.fit(tr, cfg=BaselineConfig(steps=steps, lr=1e-2, batch_size=128, seed=s))
                    elif method == "GRAM":
                        mdl = GRAMAligner(dims, sphere_dim=d, normalize_inputs=False, seed=s)
                        mdl.fit(tr, cfg=BaselineConfig(steps=steps, lr=1e-2, batch_size=128, seed=s))
                    elif method == "GPA":
                        mdl = GPAAligner(dims, sphere_dim=d, normalize_inputs=False, seed=s)
                        mdl.fit(tr, max_iters=20, tol=1e-4)
                    # Force GPU sync before stopping clock
                    jax.block_until_ready(mdl.project(mods[0], te[mods[0]][:2]))
                    t_sec = time.perf_counter() - t0
                    ev = _eval_synth(mods, mdl.project, te, seed=s, use_abs=(method == "GRAM"))
                    oerr = float(mdl.orthogonality_error()) if hasattr(mdl, "orthogonality_error") else float("nan")
                    n_params = float(mdl.parameter_count())
                ev["train_wall_sec"] = float(t_sec)
                ev["ortho_err"] = oerr
                ev["n_params"] = n_params
                runs.append(ev)
            out[str(d)]["per_seed"][method] = runs
            out[str(d)]["summary"][method] = aggregate_seed_dicts(runs)
            sm = out[str(d)]["summary"][method]
            print(
                f"  [d={d:4d}] {method:24s} | t={sm['train_wall_sec']['mean']:6.2f}s "
                f"R@1={sm['mean_R@1']['mean']:.3f} kNN={sm['mean_intra_knn']['mean']:.4f} "
                f"params={int(sm['n_params']['mean']):,}",
                flush=True,
            )
    return out


def run_part_c_high_m(m_list: Sequence[int], sphere_dim: int, seeds: Sequence[int], steps: int) -> Dict[str, Any]:
    """High-M end-to-end training scaling on RTX A6000 (d=256)."""
    import jax
    import numpy as np
    from orthosphere import (
        BaselineConfig,
        CentroBindAligner,
        GPAAligner,
        GRAMAligner,
        OrthoSphereConfig,
        PairwiseCLIPAligner,
        SphericalAligner,
        SymileAligner,
    )

    print(f"\n=== Part C: High-M End-to-End Scaling (d={sphere_dim}, RTX A6000) ===", flush=True)
    out: Dict[str, Any] = {}
    methods = [
        "OrthoSphere-QR",
        "OrthoSphere-Cayley",
        "OrthoSphere-Online-GPU",
        "Pairwise-CLIP-DualHead",
        "Pairwise-CLIP-Shared",
        "CentroBind",
        "Symile",
        "GRAM",
        "GPA",
    ]
    for m_cnt in m_list:
        out[str(m_cnt)] = {"per_seed": {}, "summary": {}}
        for method in methods:
            runs = []
            for s in seeds:
                dims, tr, te = _make_synth_data(m_count=m_cnt, sphere_dim=sphere_dim, n_concepts=24, n_per_concept=12, seed=s + 100 * m_cnt)
                mods = tuple(dims.keys())
                if method == "OrthoSphere-Online-GPU":
                    rots, t_sec = _fit_online_gpu_ns(dims, tr, sphere_dim=sphere_dim, epochs=6, lr=0.08, seed=s)
                    ev = _eval_synth(mods, lambda m, x: (x @ rots[m].T), te, seed=s)
                    n_params = float(sum(sphere_dim * dm for dm in dims.values()))
                else:
                    t0 = time.perf_counter()
                    is_pw = False
                    if method == "OrthoSphere-QR":
                        mdl = SphericalAligner(dims, sphere_dim=sphere_dim, parameterization="qr", init_mode="haar", normalize_inputs=False, seed=s)
                        mdl.fit_offline(tr, cfg=OrthoSphereConfig(steps=steps, lr=2e-2, uniformity_weight=0.2, batch_size=128, num_slices=64, seed=s))
                    elif method == "OrthoSphere-Cayley":
                        mdl = SphericalAligner(dims, sphere_dim=sphere_dim, parameterization="cayley", init_mode="haar", normalize_inputs=False, seed=s)
                        mdl.fit_offline(tr, cfg=OrthoSphereConfig(steps=steps, lr=2e-2, uniformity_weight=0.2, batch_size=128, num_slices=64, seed=s))
                    elif method == "Pairwise-CLIP-DualHead":
                        is_pw = True
                        mdl = PairwiseCLIPAligner(dims, sphere_dim=sphere_dim, shared_head=False, normalize_inputs=False, seed=s)
                        mdl.fit(tr, cfg=BaselineConfig(steps=steps, lr=1e-2, batch_size=128, seed=s))
                    elif method == "Pairwise-CLIP-Shared":
                        mdl = PairwiseCLIPAligner(dims, sphere_dim=sphere_dim, shared_head=True, normalize_inputs=False, seed=s)
                        mdl.fit(tr, cfg=BaselineConfig(steps=steps, lr=1e-2, batch_size=128, seed=s))
                    elif method == "CentroBind":
                        mdl = CentroBindAligner(dims, sphere_dim=sphere_dim, normalize_inputs=False, seed=s)
                        mdl.fit(tr, cfg=BaselineConfig(steps=steps, lr=1e-2, batch_size=128, seed=s))
                    elif method == "Symile":
                        mdl = SymileAligner(dims, sphere_dim=sphere_dim, normalize_inputs=False, seed=s)
                        mdl.fit(tr, cfg=BaselineConfig(steps=steps, lr=1e-2, batch_size=128, seed=s))
                    elif method == "GRAM":
                        mdl = GRAMAligner(dims, sphere_dim=sphere_dim, normalize_inputs=False, seed=s)
                        mdl.fit(tr, cfg=BaselineConfig(steps=steps, lr=1e-2, batch_size=128, seed=s))
                    elif method == "GPA":
                        mdl = GPAAligner(dims, sphere_dim=sphere_dim, normalize_inputs=False, seed=s)
                        mdl.fit(tr, max_iters=20, tol=1e-4)
                    jax.block_until_ready(mdl.project(mods[0], te[mods[0]][:2]))
                    t_sec = time.perf_counter() - t0
                    ev = _eval_synth(mods, mdl.project, te, seed=s, pairwise_model=(mdl if is_pw else None), use_abs=(method == "GRAM"))
                    n_params = float(mdl.parameter_count())
                ev["train_wall_sec"] = float(t_sec)
                ev["n_params"] = n_params
                runs.append(ev)
            out[str(m_cnt)]["per_seed"][method] = runs
            out[str(m_cnt)]["summary"][method] = aggregate_seed_dicts(runs)
            sm = out[str(m_cnt)]["summary"][method]
            print(
                f"  [M={m_cnt:2d}] {method:24s} | t={sm['train_wall_sec']['mean']:6.2f}s "
                f"R@1={sm['mean_R@1']['mean']:.3f} kNN={sm['mean_intra_knn']['mean']:.4f} "
                f"params={int(sm['n_params']['mean']):,}",
                flush=True,
            )
    return out


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=5.0)
    if not (status.available and status.idle):
        raise RuntimeError(f"GPU safety abort: {status.reason}")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    sys.path.insert(0, str(Path(args.orthosphere_src).resolve()))

    import jax

    print(f"[gpu_scaling] Verified idle GPU: {status.name} ({status.memory_used_mib:.0f}/{status.memory_total_mib:.0f} MiB, {status.utilization_pct:.0f}%)", flush=True)
    print(f"[gpu_scaling] JAX backend={jax.default_backend()} devices={jax.devices()}", flush=True)
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected JAX GPU backend, got {jax.default_backend()}")

    t0 = time.perf_counter()
    dims_list = [64, 256, 512, 768, 1024, 2048]
    m_list = [2, 4, 8, 16, 32]

    payload = {
        "hardware": {
            "gpu_name": status.name,
            "vram_total_mib": status.memory_total_mib,
            "jax_backend": jax.default_backend(),
            "jax_device": str(jax.devices()[0]),
        },
        "config": {
            "seeds": list(args.seeds),
            "steps": int(args.steps),
            "micro_reps": int(args.micro_reps),
            "dims_list": dims_list,
            "m_list": m_list,
            "high_m_sphere_dim": 256,
        },
        "micro_retraction": run_part_a_microbench(dims_list, reps=args.micro_reps),
        "high_d_scaling": run_part_b_high_d(dims_list, seeds=args.seeds, steps=args.steps),
        "high_m_scaling": run_part_c_high_m(m_list, sphere_dim=256, seeds=args.seeds, steps=args.steps),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize(payload), indent=2, allow_nan=False))
    print(f"\n[gpu_scaling] Saved {out_path} in {payload['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
