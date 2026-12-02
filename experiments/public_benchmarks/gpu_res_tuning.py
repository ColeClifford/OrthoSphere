#!/usr/bin/env python3
"""Honest validation-split diagnostic sweep for OrthoSphere-Res on real frozen embeddings.

Sweeps:
  - max_alpha   in {0.1, 0.25, 0.5}
  - res_reg     in {0.0, 0.01, 0.05}
  - lr          in {3e-3, 1e-2, 2e-2}
  - hidden_mult in {0.25, 0.5}

Splits training set into 80% train_sub / 20% val_sub for hyperparameter selection
(zero test leakage!), then evaluates the top validation configs + rigid OrthoSphere-QR
+ Unconstrained-MLP on the held-out test set across 3 seeds.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from gpu_guard import query_gpu_status  # noqa: E402
from metrics import aggregate_seed_dicts  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Honest OrthoSphere-Res hyperparameter diagnostic sweep on GPU")
    p.add_argument("--flickr-cache", type=str, required=True)
    p.add_argument("--modelnet-cache", type=str, required=True)
    p.add_argument("--orthosphere-src", type=str, default="/data/orthosphere/code/src")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/gpu_res_tuning.json")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=128)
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


def _sweep_suite(cache_path: str, args: argparse.Namespace) -> Dict[str, Any]:
    import numpy as np
    from orthosphere import (
        BaselineConfig,
        OrthoSphereConfig,
        OrthoSphereRes,
        OrthoSphereResConfig,
        SphericalAligner,
        UnconstrainedMLPAligner,
    )
    from run_public_benchmarks import _evaluate_projected, _load_suite

    suite = _load_suite(cache_path)
    sname = suite["meta"]["suite"]
    mods = suite["modalities"]
    dims = suite["dims"]
    sphere_dim = max(dims.values())
    n_train = len(suite["train_c"][mods[0]])

    # Deterministic 80/20 train_sub / val_sub split (zero test set touch during sweep!)
    rng = np.random.default_rng(12345)
    perm = rng.permutation(n_train)
    n_val = max(200, int(0.2 * n_train))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    tr_sub = {m: suite["train_c"][m][tr_idx] for m in mods}
    val_sub = {m: suite["train_c"][m][val_idx] for m in mods}
    val_suite = dict(suite)
    val_suite["test_labels"] = suite["train_labels"][val_idx]

    primary_key = "mean_zs_Top@1" if suite["meta"]["task_type"] == "4mod_retrieval_and_classification" else "mean_R@1"
    print(f"\n=== OrthoSphere-Res Sweep on {sname} (d={sphere_dim}, primary={primary_key}) ===", flush=True)

    # Baseline references on val_sub (seed 0)
    qr_ref = SphericalAligner(dims, sphere_dim=sphere_dim, parameterization="qr", init_mode="haar", normalize_inputs=False, seed=0)
    qr_ref.fit_offline(tr_sub, cfg=OrthoSphereConfig(steps=args.steps, lr=2e-2, uniformity_weight=0.15, batch_size=args.batch_size, seed=0))
    qr_val = _evaluate_projected(val_suite, qr_ref, val_sub, mods, seed=0)
    print(
        f"  [val ref] OrthoSphere-QR     | R@1={qr_val['mean_R@1']:.3f} "
        + (f"ZS1={qr_val['mean_zs_Top@1']:.3f} " if "mean_zs_Top@1" in qr_val else "")
        + f"kNN10={qr_val['mean_intra_knn10']:.4f}",
        flush=True,
    )

    grid_rows: List[Dict[str, Any]] = []
    alphas = [0.1, 0.25, 0.5]
    regs = [0.0, 0.01, 0.05]
    lrs = [3e-3, 1e-2, 2e-2]
    hmults = [0.25, 0.5]

    for alpha, reg, lr, hm in itertools.product(alphas, regs, lrs, hmults):
        t0 = time.perf_counter()
        mdl = OrthoSphereRes(dims, sphere_dim=sphere_dim, parameterization="qr", hidden_mult=hm, max_alpha=alpha, normalize_inputs=False, seed=0)
        cfg = OrthoSphereResConfig(
            steps=args.steps,
            lr=lr,
            hidden_mult=hm,
            max_alpha=alpha,
            res_reg=reg,
            uniformity_weight=0.15,
            susreg_dim_scale=True,
            num_slices=64,
            batch_size=args.batch_size,
            seed=0,
        )
        mdl.fit_offline(tr_sub, cfg=cfg)
        t_el = time.perf_counter() - t0
        ev = _evaluate_projected(val_suite, mdl, val_sub, mods, seed=0)
        row = {
            "max_alpha": alpha,
            "res_reg": reg,
            "lr": lr,
            "hidden_mult": hm,
            "val_mean_R@1": ev["mean_R@1"],
            "val_mean_R@5": ev["mean_R@5"],
            "val_mean_zs_Top@1": ev.get("mean_zs_Top@1"),
            "val_mean_intra_knn10": ev["mean_intra_knn10"],
            "val_mean_intra_spearman": ev["mean_intra_spearman"],
            "val_ortho_err": ev["ortho_err"],
            "train_wall_sec": round(t_el, 2),
        }
        grid_rows.append(row)
        print(
            f"  [val] a={alpha:4.2f} reg={reg:4.2f} lr={lr:6.3f} hm={hm:4.2f} | "
            f"R@1={ev['mean_R@1']:.3f} "
            + (f"ZS1={ev['mean_zs_Top@1']:.3f} " if "mean_zs_Top@1" in ev else "")
            + f"kNN10={ev['mean_intra_knn10']:.4f} rho={ev['mean_intra_spearman']:.4f} ({t_el:.1f}s)",
            flush=True,
        )

    # Pick: (1) best overall on primary metric, and (2) best with val_mean_intra_knn10 >= 0.90
    val_key = f"val_{primary_key}"
    best_any = max(grid_rows, key=lambda r: r[val_key])
    knn90 = [r for r in grid_rows if r["val_mean_intra_knn10"] >= 0.90]
    best_knn90 = max(knn90, key=lambda r: r[val_key]) if knn90 else best_any

    # Evaluate on full train -> held-out test across args.seeds
    eval_configs = [
        ("OrthoSphere-QR", None),
        ("OrthoSphere-Res (Best Val Overall)", best_any),
        ("OrthoSphere-Res (Best Val kNN>=0.90)", best_knn90),
        ("Unconstrained-MLP", "mlp"),
    ]
    test_per_seed: Dict[str, List[Dict[str, float]]] = {}
    test_summary: Dict[str, Any] = {}
    for label, spec in eval_configs:
        runs = []
        for s in args.seeds:
            t0 = time.perf_counter()
            if spec is None:
                mdl = SphericalAligner(dims, sphere_dim=sphere_dim, parameterization="qr", init_mode="haar", normalize_inputs=False, seed=s)
                mdl.fit_offline(suite["train_c"], cfg=OrthoSphereConfig(steps=args.steps, lr=2e-2, uniformity_weight=0.15, batch_size=args.batch_size, seed=s))
            elif spec == "mlp":
                mdl = UnconstrainedMLPAligner(dims, sphere_dim=sphere_dim, hidden_mult=0.5, loss_type="infonce", normalize_inputs=False, seed=s)
                mdl.fit(suite["train_c"], cfg=BaselineConfig(steps=args.steps, lr=5e-3, batch_size=args.batch_size, seed=s))
            else:
                mdl = OrthoSphereRes(
                    dims,
                    sphere_dim=sphere_dim,
                    parameterization="qr",
                    hidden_mult=spec["hidden_mult"],
                    max_alpha=spec["max_alpha"],
                    normalize_inputs=False,
                    seed=s,
                )
                mdl.fit_offline(
                    suite["train_c"],
                    cfg=OrthoSphereResConfig(
                        steps=args.steps,
                        lr=spec["lr"],
                        hidden_mult=spec["hidden_mult"],
                        max_alpha=spec["max_alpha"],
                        res_reg=spec["res_reg"],
                        uniformity_weight=0.15,
                        susreg_dim_scale=True,
                        num_slices=64,
                        batch_size=args.batch_size,
                        seed=s,
                    ),
                )
            t_el = time.perf_counter() - t0
            ev = _evaluate_projected(suite, mdl, suite["test_c"], mods, seed=s)
            ev["train_wall_sec"] = float(t_el)
            runs.append(ev)
        test_per_seed[label] = runs
        test_summary[label] = aggregate_seed_dicts(runs)
        sm = test_summary[label]
        zs_s = f" ZS1={sm['mean_zs_Top@1']['mean']:.3f}±{sm['mean_zs_Top@1']['se']:.3f}" if "mean_zs_Top@1" in sm else ""
        print(
            f"  [TEST {sname}] {label:36s} | R@1={sm['mean_R@1']['mean']:.3f}±{sm['mean_R@1']['se']:.3f}"
            f"{zs_s} kNN10={sm['mean_intra_knn10']['mean']:.4f} rho={sm['mean_intra_spearman']['mean']:.4f}",
            flush=True,
        )

    return {
        "suite_metadata": suite["meta"],
        "sphere_dim": int(sphere_dim),
        "primary_metric": primary_key,
        "val_qr_reference": {
            "val_mean_R@1": qr_val["mean_R@1"],
            "val_mean_zs_Top@1": qr_val.get("mean_zs_Top@1"),
            "val_mean_intra_knn10": qr_val["mean_intra_knn10"],
        },
        "validation_grid": grid_rows,
        "selected_best_overall": best_any,
        "selected_best_knn90": best_knn90,
        "test_per_seed": test_per_seed,
        "test_summary": test_summary,
    }


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=30.0)
    if not (status.available and status.idle):
        raise RuntimeError(f"GPU safety abort: {status.reason}")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    sys.path.insert(0, str(Path(args.orthosphere_src).resolve()))

    import jax

    print(f"[gpu_res_tuning] GPU={status.name}, JAX backend={jax.default_backend()}", flush=True)
    t0 = time.perf_counter()
    out = {
        "hardware": {"gpu_name": status.name, "jax_backend": jax.default_backend()},
        "config": {"steps": args.steps, "batch_size": args.batch_size, "seeds": list(args.seeds)},
        "suites": {
            "flickr8k_audio": _sweep_suite(args.flickr_cache, args),
            "modelnet40_4mod": _sweep_suite(args.modelnet_cache, args),
        },
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_sanitize(out), indent=2, allow_nan=False))
    print(f"\n[gpu_res_tuning] Saved {p} in {out['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
