"""Controlled synthetic benchmark suite for OrthoSphere (Experiments 1-5, 5 seeds each).

Generates structured JSON logs in ``results/synthetic_*.json``:
  - Exp 1 (``synthetic_exp1_scaling.json``): M in {2,4,8,16,32} at d=16 and d in {16,64,256,512} at M=4.
  - Exp 2 (``synthetic_exp2_missing_bridge.json``): Dropout p_drop in {0,0.2,0.4,0.6,0.75} + zero-co-occurrence bridge A<->B, B<->C -> A->C.
  - Exp 3 (``synthetic_exp3_warp.json``): Controlled nonlinear warp kappa in {0,0.25,0.5,0.75,1.0} (ID R@1, OOD R@1, k-NN preservation).
  - Exp 4 (``synthetic_exp4_ablations_phase.json``): Orthogonality & uniformity ablation matrices, (eta, beta) NS phase diagram, anchor sensitivity.
  - Exp 5 (``synthetic_exp5_hotplug.json``): Train M=4, hot-plug 5th modality -> exact 0.0 backward drift vs fine-tuned baselines.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
from typing import Any, Mapping

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax.numpy as jnp
import numpy as np

from orthosphere import (
    AnchorCLIPAligner,
    BaselineConfig,
    CentroBindAligner,
    GPAAligner,
    GRAMAligner,
    OnlineLocalConfig,
    OrthoSphereConfig,
    OrthoSphereRes,
    OrthoSphereResConfig,
    PairwiseCLIPAligner,
    SphericalAligner,
    SymileAligner,
    UnconstrainedMLPAligner,
    concept_separation_margin,
    cross_modal_retrieval,
    haar_orthonormal,
    intra_modal_knn_preservation,
    orthogonality_loss,
    uniformity_diagnostics,
)

RESULTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "results"


def _norm_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr / np.sqrt(np.sum(arr * arr, axis=-1, keepdims=True) + eps * eps)


def _well_separated_unit_vectors(rng: np.random.Generator, count: int, dim: int, steps: int = 80) -> np.ndarray:
    if count <= dim:
        return haar_orthonormal(rng, dim, count).T.astype(np.float32)
    pts = _norm_np(rng.normal(size=(count, dim)).astype(np.float32))
    for _ in range(steps):
        sim = pts @ pts.T
        np.fill_diagonal(sim, -1.0)
        w = np.exp(4.0 * sim)
        np.fill_diagonal(w, 0.0)
        pts = _norm_np(pts - 0.15 * (w @ pts) / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-6))
    return pts


def make_synthetic_dataset(
    num_concepts: int = 12,
    sphere_dim: int = 16,
    modality_dims: Mapping[str, int] | None = None,
    samples_per_concept: int = 10,
    test_per_concept: int = 8,
    noise_std: float = 0.06,
    warp_kappa: float = 0.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Generate C concepts observed through per-modality Stiefel maps + optional smooth warp."""
    dims = {"m0": 16, "m1": 16, "m2": 8, "m3": 8} if modality_dims is None else {k: int(v) for k, v in modality_dims.items()}
    rng = np.random.default_rng(seed)
    shared_dim = min(min(dims.values()), int(sphere_dim))
    semantic = _well_separated_unit_vectors(rng, num_concepts, shared_dim)

    train_labels = np.repeat(np.arange(num_concepts, dtype=np.int32), samples_per_concept)
    test_labels = np.repeat(np.arange(num_concepts, dtype=np.int32), test_per_concept)

    protos: dict[str, np.ndarray] = {}
    train_x: dict[str, np.ndarray] = {}
    test_x: dict[str, np.ndarray] = {}

    for m, d_m in dims.items():
        q_m = haar_orthonormal(rng, d_m, shared_dim).astype(np.float32)
        p_lin = _norm_np(semantic @ q_m.T)

        if warp_kappa > 0.0:
            # Smooth modality-specific non-isometric warp on S^{d_m - 1} (odd + even nonlinearity)
            w1 = rng.normal(scale=1.2 / np.sqrt(d_m), size=(d_m, d_m)).astype(np.float32)
            b1 = rng.normal(scale=0.5, size=(d_m,)).astype(np.float32)
            w2 = haar_orthonormal(rng, d_m, d_m).astype(np.float32)

            def _apply_warp(v: np.ndarray) -> np.ndarray:
                h = v @ w1.T
                nl = _norm_np((np.tanh(2.5 * h + b1) + 0.7 * (h * h)) @ w2.T)
                return _norm_np((1.0 - warp_kappa) * v + warp_kappa * nl)

            p = _apply_warp(p_lin)
            tr_clean = _apply_warp(_norm_np(p_lin[train_labels] + noise_std * rng.normal(size=(len(train_labels), d_m)).astype(np.float32)))
            te_clean = _apply_warp(_norm_np(p_lin[test_labels] + noise_std * rng.normal(size=(len(test_labels), d_m)).astype(np.float32)))
            protos[m] = p
            train_x[m] = tr_clean
            test_x[m] = te_clean
        else:
            protos[m] = p_lin
            tr = p_lin[train_labels] + noise_std * rng.normal(size=(len(train_labels), d_m)).astype(np.float32)
            te = p_lin[test_labels] + noise_std * rng.normal(size=(len(test_labels), d_m)).astype(np.float32)
            train_x[m] = _norm_np(tr)
            test_x[m] = _norm_np(te)

    return {
        "dims": dims,
        "sphere_dim": int(sphere_dim),
        "num_concepts": int(num_concepts),
        "protos": protos,
        "train_x": train_x,
        "train_labels": train_labels,
        "test_x": test_x,
        "test_labels": test_labels,
    }


def _agg(rows: list[dict[str, float]]) -> dict[str, Any]:
    keys = [k for k in rows[0].keys() if isinstance(rows[0][k], (int, float, np.floating, np.integer))]
    summary: dict[str, Any] = {"n_seeds": len(rows)}
    for k in keys:
        vals = np.asarray([float(r[k]) for r in rows], dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if len(finite) == 0:
            summary[k] = {"mean": float("nan"), "std": float("nan"), "se": float("nan")}
        else:
            sd = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
            summary[k] = {
                "mean": float(np.mean(finite)),
                "std": sd,
                "se": sd / float(np.sqrt(len(finite))),
            }
    summary["per_seed"] = rows
    return summary


def _eval_model(
    model: Any,
    ds: dict[str, Any],
    modalities: tuple[str, ...] | None = None,
    pairwise_head: bool = False,
    max_eval_pairs: int = 64,
    seed: int = 0,
) -> dict[str, float]:
    mods = tuple(ds["dims"].keys()) if modalities is None else tuple(modalities)
    # Directed cross-modal pairs (subsample deterministically if M is very large e.g. M=32 -> 992 pairs)
    all_pairs = [(a, b) for a in mods for b in mods if a != b]
    if len(all_pairs) > max_eval_pairs:
        rng = np.random.default_rng(seed + 777)
        idx = rng.choice(len(all_pairs), size=max_eval_pairs, replace=False)
        eval_pairs = [all_pairs[int(i)] for i in idx]
    else:
        eval_pairs = all_pairs

    top1_list: list[float] = []
    margin_list: list[float] = []
    if pairwise_head:
        for src, dst in eval_pairs:
            q_z = np.asarray(model.project_pair(src, dst, ds["test_x"][src]), dtype=np.float32)
            g_z = np.asarray(model.project_pair(dst, src, ds["protos"][dst]), dtype=np.float32)
            top1_list.append(cross_modal_retrieval(q_z, ds["test_labels"], g_z, ks=(1,))["R@1"])
            p_src = np.asarray(model.project_pair(src, dst, ds["protos"][src]), dtype=np.float32)
            sim = p_src @ g_z.T
            diag = np.diag(sim)
            off = sim - 2.0 * np.eye(len(diag), dtype=np.float32)
            margin_list.append(float(np.mean(diag - np.max(off, axis=1))))
        # Geometry preservation on representative projections
        knn_vals = []
        rho_vals = []
        dist_vals = []
        for m in mods[:4]:
            z_te = np.asarray(model.project(m, ds["test_x"][m]), dtype=np.float32)
            g = intra_modal_knn_preservation(ds["test_x"][m], z_te, k=5, seed=seed)
            knn_vals.append(g["knn_recall"])
            rho_vals.append(g["spearman_rho"])
            dist_vals.append(g["max_cosine_distortion"])
        ortho_err = float("nan")
        if hasattr(model, "weights"):
            errs = []
            for m in mods[:4]:
                partner = next(p for p in mods if p != m)
                w = np.asarray(model.weights[(m, partner)], dtype=np.float64)
                errs.append(float(np.sum((w.T @ w - np.eye(w.shape[1])) ** 2)))
            ortho_err = float(np.mean(errs))
        return {
            "top1": float(np.mean(top1_list)),
            "margin": float(np.mean(margin_list)),
            "knn_preservation": float(np.mean(knn_vals)),
            "spearman_rho": float(np.mean(rho_vals)),
            "max_cosine_distortion": float(np.mean(dist_vals)),
            "ortho_error": ortho_err,
            "params": float(model.parameter_count()),
        }

    z_te = {m: np.asarray(model.project(m, ds["test_x"][m]), dtype=np.float32) for m in mods}
    z_pr = {m: np.asarray(model.project(m, ds["protos"][m]), dtype=np.float32) for m in mods}
    for src, dst in eval_pairs:
        top1_list.append(cross_modal_retrieval(z_te[src], ds["test_labels"], z_pr[dst], ks=(1,))["R@1"])
        sim = z_pr[src] @ z_pr[dst].T
        diag = np.diag(sim)
        off = sim - 2.0 * np.eye(len(diag), dtype=np.float32)
        margin_list.append(float(np.mean(diag - np.max(off, axis=1))))

    knn_vals = []
    rho_vals = []
    dist_vals = []
    for m in mods[: min(len(mods), 8)]:
        g = intra_modal_knn_preservation(ds["test_x"][m], z_te[m], k=5, seed=seed)
        knn_vals.append(g["knn_recall"])
        rho_vals.append(g["spearman_rho"])
        dist_vals.append(g["max_cosine_distortion"])

    if hasattr(model, "orthogonality_error"):
        ortho_err = float(model.orthogonality_error(mods))
    elif hasattr(model, "weights"):
        errs = []
        for m in mods:
            w = np.asarray(model.weights[m], dtype=np.float64)
            errs.append(float(np.sum((w.T @ w - np.eye(w.shape[1])) ** 2)))
        ortho_err = float(np.mean(errs))
    else:
        ortho_err = float("nan")

    return {
        "top1": float(np.mean(top1_list)),
        "margin": float(np.mean(margin_list)),
        "knn_preservation": float(np.mean(knn_vals)),
        "spearman_rho": float(np.mean(rho_vals)),
        "max_cosine_distortion": float(np.mean(dist_vals)),
        "ortho_error": ortho_err,
        "params": float(model.parameter_count()),
    }


def _gram_2way_vol_top1(
    model: GRAMAligner,
    ds: dict[str, Any],
    modalities: tuple[str, ...] | None = None,
    max_eval_pairs: int = 64,
    seed: int = 0,
) -> float:
    """Native 2-way Gramian area retrieval: argmin_c sqrt(1 - (z_src^T z_dst)^2) = argmax_c |z_src^T z_dst|."""
    mods = tuple(model.modalities) if modalities is None else tuple(modalities)
    all_pairs = [(a, b) for a in mods for b in mods if a != b]
    if len(all_pairs) > max_eval_pairs:
        rng = np.random.default_rng(seed + 777)
        idx = rng.choice(len(all_pairs), size=max_eval_pairs, replace=False)
        eval_pairs = [all_pairs[int(i)] for i in idx]
    else:
        eval_pairs = all_pairs
    z_te = {m: np.asarray(model.project(m, ds["test_x"][m]), dtype=np.float32) for m in mods}
    z_pr = {m: np.asarray(model.project(m, ds["protos"][m]), dtype=np.float32) for m in mods}
    scores = []
    for src, dst in eval_pairs:
        sims_abs = np.abs(z_te[src] @ z_pr[dst].T)
        scores.append(float(np.mean(np.argmax(sims_abs, axis=1) == ds["test_labels"])))
    return float(np.mean(scores))


def _gram_mway_vol_top1(model: GRAMAligner, ds: dict[str, Any]) -> float:
    """Native M-way Gramian volume retrieval: argmin_c Vol(z_{test,0}, z_{proto,1..M-1}[c])."""
    mods = model.modalities
    z0_te = np.asarray(model.project(mods[0], ds["test_x"][mods[0]]), dtype=np.float64)
    z_rest = [np.asarray(model.project(m, ds["protos"][m]), dtype=np.float64) for m in mods[1:]]
    n_q = len(z0_te)
    c_num = len(z_rest[0])
    m_num = len(mods)
    eye_m = 1e-4 * np.eye(m_num)
    # Precompute rest stack: (C, M-1, d)
    rest_stack = np.stack(z_rest, axis=1)
    vols = np.zeros((n_q, c_num), dtype=np.float64)
    for c in range(c_num):
        # Gram among rest[c]: (M-1, M-1)
        rc = rest_stack[c]  # (M-1, d)
        g_rr = rc @ rc.T
        c0 = z0_te @ rc.T   # (N_q, M-1)
        g = np.broadcast_to(np.eye(m_num), (n_q, m_num, m_num)).copy()
        g[:, 0, 1:] = c0
        g[:, 1:, 0] = c0
        g[:, 1:, 1:] = g_rr[None, :, :]
        _, logdet = np.linalg.slogdet(g + eye_m[None, :, :])
        vols[:, c] = np.exp(0.5 * np.clip(logdet, -30.0, 30.0))
    return float(np.mean(np.argmin(vols, axis=1) == ds["test_labels"]))


# =============================================================================
# Experiment 1: Scaling in M and d
# =============================================================================

def run_exp1_scaling(seeds: list[int]) -> dict[str, Any]:
    print("[Exp 1] Running modality scaling M in {2,4,8,16,32} and dim scaling d in {16,64,256,512}...")
    out: dict[str, Any] = {"modality_scaling": {}, "dim_scaling": {}}

    # 1A: M in {2, 4, 8, 16, 32} at d = 16
    for m_cnt in (2, 4, 8, 16, 32):
        dims = {f"m{i}": 16 for i in range(m_cnt)}
        per_method: dict[str, list[dict[str, float]]] = {
            "OrthoSphere-QR": [],
            "OrthoSphere-Online": [],
            "Pairwise-CLIP-PW": [],
            "Pairwise-CLIP-Shared": [],
            "Anchor-CLIP": [],
            "CentroBind": [],
            "Symile": [],
            "GRAM": [],
            "GPA": [],
        }
        b_size = 48 if m_cnt >= 16 else 64
        steps = 250
        for s in seeds:
            ds = make_synthetic_dataset(num_concepts=12, sphere_dim=16, modality_dims=dims, samples_per_concept=10, seed=s)

            # 1) OrthoSphere-QR
            t0 = time.perf_counter()
            m_qr = SphericalAligner(dims, sphere_dim=16, parameterization="qr", init_mode="mub", seed=s)
            m_qr.fit_offline(ds["train_x"], cfg=OrthoSphereConfig(steps=steps, lr=0.04, uniformity_weight=0.35, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_qr, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["OrthoSphere-QR"].append(ev)

            # 2) OrthoSphere-Online (1-step NS)
            t0 = time.perf_counter()
            m_on = SphericalAligner(dims, sphere_dim=16, parameterization="soft", init_mode="mub", seed=s)
            m_on.fit_online_local(
                ds["train_x"],
                cfg=OnlineLocalConfig(epochs=25, lr=0.14, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, record_every=0, seed=s),
            )
            dt = time.perf_counter() - t0
            ev = _eval_model(m_on, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["OrthoSphere-Online"].append(ev)

            # 3) Pairwise CLIP (pairwise-head O(M^2))
            t0 = time.perf_counter()
            m_pw = PairwiseCLIPAligner(dims, sphere_dim=16, shared_head=False, seed=s)
            m_pw.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_pw, ds, pairwise_head=True, seed=s)
            ev["wall_time_s"] = dt
            per_method["Pairwise-CLIP-PW"].append(ev)

            # 4) Pairwise CLIP (shared-head, O(M^2) loss)
            t0 = time.perf_counter()
            m_sh = PairwiseCLIPAligner(dims, sphere_dim=16, shared_head=True, seed=s)
            m_sh.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_sh, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["Pairwise-CLIP-Shared"].append(ev)

            # 5) Anchor CLIP
            t0 = time.perf_counter()
            m_an = AnchorCLIPAligner(dims, sphere_dim=16, anchor_modality="m0", seed=s)
            m_an.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_an, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["Anchor-CLIP"].append(ev)

            # 6) CentroBind
            t0 = time.perf_counter()
            m_cb = CentroBindAligner(dims, sphere_dim=16, seed=s)
            m_cb.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_cb, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["CentroBind"].append(ev)

            # 7) Symile
            t0 = time.perf_counter()
            m_sy = SymileAligner(dims, sphere_dim=16, missing_drop_prob=0.35, seed=s)
            m_sy.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_sy, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["Symile"].append(ev)

            # 8) GRAM
            t0 = time.perf_counter()
            m_gr = GRAMAligner(dims, sphere_dim=16, seed=s)
            gram_bs = 32 if m_cnt >= 16 else b_size
            m_gr.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=gram_bs, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_gr, ds, seed=s)
            ev["gram_2way_vol_top1"] = _gram_2way_vol_top1(m_gr, ds, seed=s)
            ev["gram_mway_vol_top1"] = _gram_mway_vol_top1(m_gr, ds)
            ev["wall_time_s"] = dt
            per_method["GRAM"].append(ev)

            # 9) GPA
            t0 = time.perf_counter()
            m_gp = GPAAligner(dims, sphere_dim=16, seed=s)
            m_gp.fit(ds["train_x"], max_iters=30)
            dt = time.perf_counter() - t0
            ev = _eval_model(m_gp, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["GPA"].append(ev)

        out["modality_scaling"][str(m_cnt)] = {k: _agg(v) for k, v in per_method.items()}
        print(
            f"  M={m_cnt:2d} | Ortho-QR R@1={out['modality_scaling'][str(m_cnt)]['OrthoSphere-QR']['top1']['mean']:.3f} "
            f"({out['modality_scaling'][str(m_cnt)]['OrthoSphere-QR']['wall_time_s']['mean']:.2f}s) | "
            f"Online R@1={out['modality_scaling'][str(m_cnt)]['OrthoSphere-Online']['top1']['mean']:.3f} "
            f"({out['modality_scaling'][str(m_cnt)]['OrthoSphere-Online']['wall_time_s']['mean']:.2f}s) | "
            f"CLIP-PW ({out['modality_scaling'][str(m_cnt)]['Pairwise-CLIP-PW']['wall_time_s']['mean']:.2f}s) | "
            f"GRAM ({out['modality_scaling'][str(m_cnt)]['GRAM']['wall_time_s']['mean']:.2f}s)"
        )

    # 1B: d in {16, 64, 256, 512} at M = 4
    for d in (16, 64, 256, 512):
        dims = {f"m{i}": d for i in range(4)}
        per_method = {
            "OrthoSphere-QR": [],
            "OrthoSphere-Cayley": [],
            "OrthoSphere-Online": [],
            "Pairwise-CLIP-PW": [],
            "Pairwise-CLIP-Shared": [],
            "Anchor-CLIP": [],
            "CentroBind": [],
            "Symile": [],
            "GRAM": [],
            "GPA": [],
        }
        steps = 200 if d <= 64 else 160
        on_epochs = 25 if d <= 64 else (16 if d == 256 else 10)
        b_size = 64
        for s in seeds:
            ds = make_synthetic_dataset(num_concepts=16, sphere_dim=d, modality_dims=dims, samples_per_concept=8, seed=s)

            # OrthoSphere-QR
            t0 = time.perf_counter()
            m_qr = SphericalAligner(dims, sphere_dim=d, parameterization="qr", init_mode="mub", seed=s)
            m_qr.fit_offline(ds["train_x"], cfg=OrthoSphereConfig(steps=steps, lr=0.04, uniformity_weight=0.35, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_qr, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["OrthoSphere-QR"].append(ev)

            # OrthoSphere-Cayley
            t0 = time.perf_counter()
            m_ca = SphericalAligner(dims, sphere_dim=d, parameterization="cayley", seed=s)
            m_ca.fit_offline(ds["train_x"], cfg=OrthoSphereConfig(steps=steps, lr=0.04, uniformity_weight=0.35, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_ca, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["OrthoSphere-Cayley"].append(ev)

            # OrthoSphere-Online
            t0 = time.perf_counter()
            m_on = SphericalAligner(dims, sphere_dim=d, parameterization="soft", init_mode="mub", seed=s)
            m_on.fit_online_local(
                ds["train_x"],
                cfg=OnlineLocalConfig(epochs=on_epochs, lr=0.14, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, record_every=0, seed=s),
            )
            dt = time.perf_counter() - t0
            ev = _eval_model(m_on, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["OrthoSphere-Online"].append(ev)

            # Pairwise CLIP PW & Shared
            t0 = time.perf_counter()
            m_pw = PairwiseCLIPAligner(dims, sphere_dim=d, shared_head=False, seed=s)
            m_pw.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_pw, ds, pairwise_head=True, seed=s)
            ev["wall_time_s"] = dt
            per_method["Pairwise-CLIP-PW"].append(ev)

            t0 = time.perf_counter()
            m_sh = PairwiseCLIPAligner(dims, sphere_dim=d, shared_head=True, seed=s)
            m_sh.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_sh, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["Pairwise-CLIP-Shared"].append(ev)

            # Anchor CLIP
            t0 = time.perf_counter()
            m_an = AnchorCLIPAligner(dims, sphere_dim=d, anchor_modality="m0", seed=s)
            m_an.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_an, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["Anchor-CLIP"].append(ev)

            # CentroBind
            t0 = time.perf_counter()
            m_cb = CentroBindAligner(dims, sphere_dim=d, seed=s)
            m_cb.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_cb, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["CentroBind"].append(ev)

            # Symile
            t0 = time.perf_counter()
            m_sy = SymileAligner(dims, sphere_dim=d, missing_drop_prob=0.35, seed=s)
            m_sy.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_sy, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["Symile"].append(ev)

            # GRAM
            t0 = time.perf_counter()
            m_gr = GRAMAligner(dims, sphere_dim=d, seed=s)
            m_gr.fit(ds["train_x"], cfg=BaselineConfig(steps=steps, lr=0.03, batch_size=b_size, seed=s))
            dt = time.perf_counter() - t0
            ev = _eval_model(m_gr, ds, seed=s)
            ev["gram_2way_vol_top1"] = _gram_2way_vol_top1(m_gr, ds, seed=s)
            ev["gram_mway_vol_top1"] = _gram_mway_vol_top1(m_gr, ds)
            ev["wall_time_s"] = dt
            per_method["GRAM"].append(ev)

            # GPA
            t0 = time.perf_counter()
            m_gp = GPAAligner(dims, sphere_dim=d, seed=s)
            m_gp.fit(ds["train_x"], max_iters=25)
            dt = time.perf_counter() - t0
            ev = _eval_model(m_gp, ds, seed=s)
            ev["wall_time_s"] = dt
            per_method["GPA"].append(ev)

        out["dim_scaling"][str(d)] = {k: _agg(v) for k, v in per_method.items()}
        print(
            f"  d={d:3d} | Ortho-QR R@1={out['dim_scaling'][str(d)]['OrthoSphere-QR']['top1']['mean']:.3f} "
            f"({out['dim_scaling'][str(d)]['OrthoSphere-QR']['wall_time_s']['mean']:.2f}s) | "
            f"Online R@1={out['dim_scaling'][str(d)]['OrthoSphere-Online']['top1']['mean']:.3f} "
            f"({out['dim_scaling'][str(d)]['OrthoSphere-Online']['wall_time_s']['mean']:.2f}s)"
        )

    return out


# =============================================================================
# Experiment 2: Missing Modalities & Zero-Co-Occurrence Bridge
# =============================================================================

def run_exp2_missing_bridge(seeds: list[int]) -> dict[str, Any]:
    print("[Exp 2] Running missing-modality dropout & zero-co-occurrence bridge...")
    out: dict[str, Any] = {"dropout": {}, "bridge": {}}
    dims = {"m0": 16, "m1": 16, "m2": 8, "m3": 8}

    # 2A: Independent modality dropout p_drop in {0.0, 0.2, 0.4, 0.6, 0.75}
    for p_drop in (0.0, 0.2, 0.4, 0.6, 0.75):
        per_method: dict[str, list[dict[str, float]]] = {
            "OrthoSphere-QR": [],
            "OrthoSphere-Online": [],
            "Pairwise-CLIP-Shared": [],
            "Anchor-CLIP": [],
            "CentroBind": [],
            "Symile": [],
            "GRAM": [],
            "GPA": [],
        }
        for s in seeds:
            ds = make_synthetic_dataset(num_concepts=12, sphere_dim=16, modality_dims=dims, samples_per_concept=32, seed=s)
            n = len(ds["train_labels"])
            rng = np.random.default_rng(s * 100 + int(p_drop * 100))
            mask = {m: (rng.uniform(size=n) >= p_drop).astype(np.float32) for m in dims}
            bcfg = BaselineConfig(steps=300, lr=0.03, batch_size=96, seed=s)

            m_qr = SphericalAligner(dims, sphere_dim=16, parameterization="qr", init_mode="mub", seed=s)
            m_qr.fit_offline(ds["train_x"], active_mask=mask, cfg=OrthoSphereConfig(steps=300, lr=0.04, uniformity_weight=0.35, batch_size=96, seed=s))
            per_method["OrthoSphere-QR"].append(_eval_model(m_qr, ds, seed=s))

            m_on = SphericalAligner(dims, sphere_dim=16, parameterization="soft", init_mode="mub", seed=s)
            m_on.fit_online_local(ds["train_x"], active_mask=mask, cfg=OnlineLocalConfig(epochs=30, lr=0.14, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, record_every=0, seed=s))
            per_method["OrthoSphere-Online"].append(_eval_model(m_on, ds, seed=s))

            m_sh = PairwiseCLIPAligner(dims, sphere_dim=16, shared_head=True, seed=s)
            m_sh.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
            per_method["Pairwise-CLIP-Shared"].append(_eval_model(m_sh, ds, seed=s))

            m_an = AnchorCLIPAligner(dims, sphere_dim=16, anchor_modality="m0", seed=s)
            m_an.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
            per_method["Anchor-CLIP"].append(_eval_model(m_an, ds, seed=s))

            m_cb = CentroBindAligner(dims, sphere_dim=16, seed=s)
            m_cb.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
            per_method["CentroBind"].append(_eval_model(m_cb, ds, seed=s))

            m_sy = SymileAligner(dims, sphere_dim=16, missing_drop_prob=0.2, seed=s)
            m_sy.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
            per_method["Symile"].append(_eval_model(m_sy, ds, seed=s))

            m_gr = GRAMAligner(dims, sphere_dim=16, seed=s)
            m_gr.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
            ev_gr = _eval_model(m_gr, ds, seed=s)
            ev_gr["gram_2way_vol_top1"] = _gram_2way_vol_top1(m_gr, ds, seed=s)
            ev_gr["gram_mway_vol_top1"] = _gram_mway_vol_top1(m_gr, ds)
            per_method["GRAM"].append(ev_gr)

            m_gp = GPAAligner(dims, sphere_dim=16, seed=s)
            m_gp.fit(ds["train_x"], active_mask=mask, max_iters=35)
            per_method["GPA"].append(_eval_model(m_gp, ds, seed=s))

        out["dropout"][f"{p_drop:.2f}"] = {k: _agg(v) for k, v in per_method.items()}
        print(
            f"  p_drop={p_drop:.2f} | Ortho-QR={out['dropout'][f'{p_drop:.2f}']['OrthoSphere-QR']['top1']['mean']:.3f} "
            f"| Online={out['dropout'][f'{p_drop:.2f}']['OrthoSphere-Online']['top1']['mean']:.3f} "
            f"| Anchor-CLIP={out['dropout'][f'{p_drop:.2f}']['Anchor-CLIP']['top1']['mean']:.3f} "
            f"| GPA={out['dropout'][f'{p_drop:.2f}']['GPA']['top1']['mean']:.3f}"
        )

    # 2B: Zero-co-occurrence bridge: A<->B and B<->C ONLY, eval zero-shot A->C and C->A
    b_dims = {"A": 16, "B": 16, "C": 16}
    bridge_methods: dict[str, list[dict[str, float]]] = {
        "OrthoSphere-QR": [],
        "OrthoSphere-Online": [],
        "Pairwise-CLIP-PW": [],
        "Pairwise-CLIP-Shared": [],
        "Anchor-CLIP (anchor=A)": [],
        "Anchor-CLIP (anchor=B)": [],
        "CentroBind": [],
        "Symile": [],
        "GRAM (anchor=A)": [],
        "GRAM (anchor=B)": [],
        "GPA": [],
    }

    def _eval_bridge(model: Any, ds: dict[str, Any], pw: bool = False, vol_metric: bool = False) -> dict[str, float]:
        def _r1(src: str, dst: str, use_abs: bool = False) -> float:
            if pw:
                qz = np.asarray(model.project_pair(src, dst, ds["test_x"][src]), dtype=np.float32)
                gz = np.asarray(model.project_pair(dst, src, ds["protos"][dst]), dtype=np.float32)
            else:
                qz = np.asarray(model.project(src, ds["test_x"][src]), dtype=np.float32)
                gz = np.asarray(model.project(dst, ds["protos"][dst]), dtype=np.float32)
            if use_abs:
                return float(np.mean(np.argmax(np.abs(qz @ gz.T), axis=1) == ds["test_labels"]))
            return cross_modal_retrieval(qz, ds["test_labels"], gz, ks=(1,))["R@1"]

        direct = float(np.mean([_r1("A", "B"), _r1("B", "A"), _r1("B", "C"), _r1("C", "B")]))
        ac = _r1("A", "C")
        ca = _r1("C", "A")
        res = {
            "direct_top1": direct,
            "indirect_A_to_C": ac,
            "indirect_C_to_A": ca,
            "indirect_mean": 0.5 * (ac + ca),
        }
        if vol_metric:
            res["direct_vol_top1"] = float(np.mean([_r1("A", "B", True), _r1("B", "A", True), _r1("B", "C", True), _r1("C", "B", True)]))
            res["indirect_vol_mean"] = 0.5 * (_r1("A", "C", True) + _r1("C", "A", True))
        return res

    for s in seeds:
        ds = make_synthetic_dataset(num_concepts=12, sphere_dim=16, modality_dims=b_dims, samples_per_concept=24, seed=s)
        n = len(ds["train_labels"])
        # Alternating samples per concept: even indices observe (A, B), odd observe (B, C). Zero A<->C co-occurrence!
        is_ab = (np.arange(n) % 2) == 0
        mask = {
            "A": is_ab.astype(np.float32),
            "B": np.ones(n, dtype=np.float32),
            "C": (~is_ab).astype(np.float32),
        }
        assert float(np.sum(mask["A"] * mask["C"])) == 0.0
        bcfg = BaselineConfig(steps=320, lr=0.03, batch_size=96, seed=s)

        m_qr = SphericalAligner(b_dims, sphere_dim=16, parameterization="qr", init_mode="mub", seed=s)
        m_qr.fit_offline(ds["train_x"], active_mask=mask, cfg=OrthoSphereConfig(steps=320, lr=0.04, uniformity_weight=0.35, batch_size=96, seed=s))
        bridge_methods["OrthoSphere-QR"].append(_eval_bridge(m_qr, ds))

        m_on = SphericalAligner(b_dims, sphere_dim=16, parameterization="soft", init_mode="mub", seed=s)
        m_on.fit_online_local(ds["train_x"], active_mask=mask, cfg=OnlineLocalConfig(epochs=35, lr=0.14, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, record_every=0, seed=s))
        bridge_methods["OrthoSphere-Online"].append(_eval_bridge(m_on, ds))

        m_pw = PairwiseCLIPAligner(b_dims, sphere_dim=16, shared_head=False, seed=s)
        m_pw.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
        bridge_methods["Pairwise-CLIP-PW"].append(_eval_bridge(m_pw, ds, pw=True))

        m_sh = PairwiseCLIPAligner(b_dims, sphere_dim=16, shared_head=True, seed=s)
        m_sh.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
        bridge_methods["Pairwise-CLIP-Shared"].append(_eval_bridge(m_sh, ds))

        m_ana = AnchorCLIPAligner(b_dims, sphere_dim=16, anchor_modality="A", seed=s)
        m_ana.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
        bridge_methods["Anchor-CLIP (anchor=A)"].append(_eval_bridge(m_ana, ds))

        m_anb = AnchorCLIPAligner(b_dims, sphere_dim=16, anchor_modality="B", seed=s)
        m_anb.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
        bridge_methods["Anchor-CLIP (anchor=B)"].append(_eval_bridge(m_anb, ds))

        m_cb = CentroBindAligner(b_dims, sphere_dim=16, seed=s)
        m_cb.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
        bridge_methods["CentroBind"].append(_eval_bridge(m_cb, ds))

        m_sy = SymileAligner(b_dims, sphere_dim=16, missing_drop_prob=0.0, seed=s)
        m_sy.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
        bridge_methods["Symile"].append(_eval_bridge(m_sy, ds))

        m_gr_a = GRAMAligner(b_dims, sphere_dim=16, seed=s)
        m_gr_a.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
        bridge_methods["GRAM (anchor=A)"].append(_eval_bridge(m_gr_a, ds, vol_metric=True))

        # Modality B first in dims makes B the GRAM anchor
        b_dims_b_anchor = {"B": 16, "A": 16, "C": 16}
        m_gr_b = GRAMAligner(b_dims_b_anchor, sphere_dim=16, seed=s)
        m_gr_b.fit(ds["train_x"], active_mask=mask, cfg=bcfg)
        bridge_methods["GRAM (anchor=B)"].append(_eval_bridge(m_gr_b, ds, vol_metric=True))

        m_gp = GPAAligner(b_dims, sphere_dim=16, seed=s)
        m_gp.fit(ds["train_x"], active_mask=mask, max_iters=40)
        bridge_methods["GPA"].append(_eval_bridge(m_gp, ds))

    out["bridge"] = {k: _agg(v) for k, v in bridge_methods.items()}
    print(
        f"  Bridge A->C | Ortho-QR={out['bridge']['OrthoSphere-QR']['indirect_mean']['mean']:.3f} "
        f"| Online={out['bridge']['OrthoSphere-Online']['indirect_mean']['mean']:.3f} "
        f"| CLIP-PW={out['bridge']['Pairwise-CLIP-PW']['indirect_mean']['mean']:.3f} "
        f"| Anchor-A={out['bridge']['Anchor-CLIP (anchor=A)']['indirect_mean']['mean']:.3f}"
    )
    return out


# =============================================================================
# Experiment 3: Non-Isomorphic Warp Stress Test
# =============================================================================

def run_exp3_warp(seeds: list[int]) -> dict[str, Any]:
    print("[Exp 3] Running non-isomorphic warp stress test kappa in {0.0, 0.25, 0.5, 0.75, 1.0}...")
    out: dict[str, Any] = {}
    dims = {"m0": 16, "m1": 16, "m2": 16, "m3": 16}

    for kappa in (0.0, 0.25, 0.5, 0.75, 1.0):
        per_method: dict[str, list[dict[str, float]]] = {
            "OrthoSphere-QR": [],
            "OrthoSphere-Res": [],
            "Unconstrained-MLP (InfoNCE)": [],
            "Unconstrained-MLP (Centroid+SUSReg)": [],
            "CentroBind": [],
        }
        for s in seeds:
            # 32 concepts total: 0..23 in-distribution (24 concepts span full R^16!), 24..31 OOD (8 unseen concepts!)
            n_id = 24
            n_tot = 32
            ds = make_synthetic_dataset(
                num_concepts=n_tot,
                sphere_dim=16,
                modality_dims=dims,
                samples_per_concept=12,
                test_per_concept=8,
                noise_std=0.05,
                warp_kappa=kappa,
                seed=s,
            )
            id_tr_mask = ds["train_labels"] < n_id
            id_te_mask = ds["test_labels"] < n_id
            ood_te_mask = ds["test_labels"] >= n_id
            train_id = {m: ds["train_x"][m][id_tr_mask] for m in dims}

            def _eval_warp(model: Any) -> dict[str, float]:
                id_scores = []
                ood_scores = []
                knn_list = []
                rho_list = []
                dist_list = []
                mods = tuple(dims.keys())
                z_te = {m: np.asarray(model.project(m, ds["test_x"][m]), dtype=np.float32) for m in mods}
                z_pr = {m: np.asarray(model.project(m, ds["protos"][m]), dtype=np.float32) for m in mods}
                for a in mods:
                    g = intra_modal_knn_preservation(ds["test_x"][a], z_te[a], k=5, seed=s)
                    knn_list.append(g["knn_recall"])
                    rho_list.append(g["spearman_rho"])
                    dist_list.append(g["max_cosine_distortion"])
                    for b in mods:
                        if a == b:
                            continue
                        id_scores.append(
                            cross_modal_retrieval(
                                z_te[a][id_te_mask], ds["test_labels"][id_te_mask], z_pr[b][:n_id], np.arange(n_id), ks=(1,)
                            )["R@1"]
                        )
                        ood_scores.append(
                            cross_modal_retrieval(
                                z_te[a][ood_te_mask], ds["test_labels"][ood_te_mask], z_pr[b][n_id:], np.arange(n_id, n_tot), ks=(1,)
                            )["R@1"]
                        )
                return {
                    "id_top1": float(np.mean(id_scores)),
                    "ood_top1": float(np.mean(ood_scores)),
                    "knn_preservation": float(np.mean(knn_list)),
                    "spearman_rho": float(np.mean(rho_list)),
                    "max_cosine_distortion": float(np.mean(dist_list)),
                }

            # 1) Rigid OrthoSphere-QR
            m_qr = SphericalAligner(dims, sphere_dim=16, parameterization="qr", init_mode="mub", seed=s)
            m_qr.fit_offline(train_id, cfg=OrthoSphereConfig(steps=350, lr=0.04, uniformity_weight=0.35, batch_size=64, seed=s))
            per_method["OrthoSphere-QR"].append(_eval_warp(m_qr))

            # 2) OrthoSphere-Res (Lipschitz residual adapter + Stiefel)
            m_res = OrthoSphereRes(dims, sphere_dim=16, max_alpha=0.85, hidden_mult=2.0, seed=s)
            m_res.fit_offline(train_id, cfg=OrthoSphereResConfig(steps=450, lr=0.025, res_reg=0.015, uniformity_weight=0.30, batch_size=64, seed=s))
            per_method["OrthoSphere-Res"].append(_eval_warp(m_res))

            # 3) Unconstrained MLP (InfoNCE)
            m_mlp_c = UnconstrainedMLPAligner(dims, sphere_dim=16, hidden_mult=2.0, loss_type="infonce", seed=s)
            m_mlp_c.fit(train_id, cfg=BaselineConfig(steps=400, lr=0.02, batch_size=64, seed=s))
            per_method["Unconstrained-MLP (InfoNCE)"].append(_eval_warp(m_mlp_c))

            # 4) Unconstrained MLP (Centroid+SUSReg)
            m_mlp_s = UnconstrainedMLPAligner(dims, sphere_dim=16, hidden_mult=2.0, loss_type="centroid_susreg", seed=s)
            m_mlp_s.fit(train_id, cfg=BaselineConfig(steps=400, lr=0.02, batch_size=64, seed=s))
            per_method["Unconstrained-MLP (Centroid+SUSReg)"].append(_eval_warp(m_mlp_s))

            # 5) CentroBind (unconstrained linear InfoNCE)
            m_cb = CentroBindAligner(dims, sphere_dim=16, seed=s)
            m_cb.fit(train_id, cfg=BaselineConfig(steps=350, lr=0.03, batch_size=64, seed=s))
            per_method["CentroBind"].append(_eval_warp(m_cb))

        out[f"{kappa:.2f}"] = {k: _agg(v) for k, v in per_method.items()}
        print(
            f"  kappa={kappa:.2f} | Rigid ID/OOD/kNN={out[f'{kappa:.2f}']['OrthoSphere-QR']['id_top1']['mean']:.3f}/"
            f"{out[f'{kappa:.2f}']['OrthoSphere-QR']['ood_top1']['mean']:.3f}/{out[f'{kappa:.2f}']['OrthoSphere-QR']['knn_preservation']['mean']:.3f} | "
            f"Res ID/OOD/kNN={out[f'{kappa:.2f}']['OrthoSphere-Res']['id_top1']['mean']:.3f}/"
            f"{out[f'{kappa:.2f}']['OrthoSphere-Res']['ood_top1']['mean']:.3f}/{out[f'{kappa:.2f}']['OrthoSphere-Res']['knn_preservation']['mean']:.3f} | "
            f"MLP ID/OOD/kNN={out[f'{kappa:.2f}']['Unconstrained-MLP (InfoNCE)']['id_top1']['mean']:.3f}/"
            f"{out[f'{kappa:.2f}']['Unconstrained-MLP (InfoNCE)']['ood_top1']['mean']:.3f}/{out[f'{kappa:.2f}']['Unconstrained-MLP (InfoNCE)']['knn_preservation']['mean']:.3f}"
        )
    return out


# =============================================================================
# Experiment 4: Ablation Matrices, NS Stability Phase Diagram & Anchor Sensitivity
# =============================================================================

def run_exp4_ablations_phase(seeds: list[int]) -> dict[str, Any]:
    print("[Exp 4] Running orthogonality & uniformity ablations, (eta, beta) NS phase diagram, and anchor sensitivity...")
    dims = {"m0": 16, "m1": 16, "m2": 8, "m3": 8}
    out: dict[str, Any] = {
        "orthogonality_ablation": {},
        "uniformity_ablation": {},
        "ns_phase_diagram": {},
        "anchor_sensitivity": {},
    }

    def _full_diag(model: SphericalAligner, ds: dict[str, Any], seed: int) -> dict[str, float]:
        ev = _eval_model(model, ds, seed=seed)
        mods = tuple(dims.keys())
        z_pr = {m: np.asarray(model.project(m, ds["protos"][m]), dtype=np.float32) for m in mods}
        centroids = _norm_np(np.sum(np.stack(list(z_pr.values()), axis=0), axis=0))
        u = uniformity_diagnostics(centroids, seed=seed, num_slices=128)
        ev["susreg_w2"] = u["susreg_w2"]
        ev["wang_isola_unif"] = u["wang_isola_unif"]
        ev["mean_pairwise_cosine"] = u["mean_pairwise_cosine"]
        ev["effective_rank"] = u["effective_rank"]
        return ev

    # 4A: Orthogonality Ablation (fixed SUSReg uniformity for offline; MUB-only for online)
    ortho_specs = [
        ("Unconstrained (no unif)", "unreg"),
        ("Unconstrained + SUSReg", "soft_0"),
        ("Row-Norm + SUSReg", "row_norm"),
        ("Soft-Ortho (gamma=0.05)", "soft_005"),
        ("Soft-Ortho (gamma=0.50)", "soft_050"),
        ("Exact QR + SUSReg", "qr"),
        ("Exact Cayley + SUSReg", "cayley"),
        ("Online 1-Step NS (beta=0.5)", "ns1"),
        ("Online 2-Step NS (beta=0.5)", "ns2"),
        ("Streaming Procrustes (SVD)", "proc"),
    ]
    ortho_rows: dict[str, list[dict[str, float]]] = {label: [] for label, _ in ortho_specs}
    for s in seeds:
        ds = make_synthetic_dataset(num_concepts=12, sphere_dim=16, modality_dims=dims, samples_per_concept=12, seed=s)
        rng_u = np.random.default_rng(s + 500)
        for label, code in ortho_specs:
            if code == "unreg":
                m = SphericalAligner(dims, sphere_dim=16, parameterization="soft", use_bias=True, seed=s)
                for k, dm in dims.items():
                    m.raw_params[k] = jnp.asarray(0.05 * rng_u.normal(size=(16, dm)), dtype=jnp.float32)
                    m.biases[k] = jnp.asarray(0.5 * rng_u.normal(size=(16,)), dtype=jnp.float32)
                m.fit_offline(ds["train_x"], cfg=OrthoSphereConfig(steps=350, lr=0.05, uniformity_type="none", uniformity_weight=0.0, ortho_weight=0.0, use_bias=True, seed=s))
            elif code == "soft_0":
                m = SphericalAligner(dims, sphere_dim=16, parameterization="soft", seed=s)
                m.fit_offline(ds["train_x"], cfg=OrthoSphereConfig(steps=350, lr=0.04, uniformity_type="susreg", uniformity_weight=0.45, ortho_weight=0.0, seed=s))
            elif code == "row_norm":
                m = SphericalAligner(dims, sphere_dim=16, parameterization="row_norm", seed=s)
                m.fit_offline(ds["train_x"], cfg=OrthoSphereConfig(steps=350, lr=0.04, uniformity_type="susreg", uniformity_weight=0.45, ortho_weight=0.0, seed=s))
            elif code == "soft_005":
                m = SphericalAligner(dims, sphere_dim=16, parameterization="soft", seed=s)
                m.fit_offline(ds["train_x"], cfg=OrthoSphereConfig(steps=350, lr=0.04, uniformity_type="susreg", uniformity_weight=0.45, ortho_weight=0.05, seed=s))
            elif code == "soft_050":
                m = SphericalAligner(dims, sphere_dim=16, parameterization="soft", seed=s)
                m.fit_offline(ds["train_x"], cfg=OrthoSphereConfig(steps=350, lr=0.04, uniformity_type="susreg", uniformity_weight=0.45, ortho_weight=0.50, seed=s))
            elif code == "qr":
                m = SphericalAligner(dims, sphere_dim=16, parameterization="qr", seed=s)
                m.fit_offline(ds["train_x"], cfg=OrthoSphereConfig(steps=350, lr=0.04, uniformity_type="susreg", uniformity_weight=0.45, seed=s))
            elif code == "cayley":
                m = SphericalAligner(dims, sphere_dim=16, parameterization="cayley", seed=s)
                m.fit_offline(ds["train_x"], cfg=OrthoSphereConfig(steps=350, lr=0.04, uniformity_type="susreg", uniformity_weight=0.45, seed=s))
            elif code == "ns1":
                m = SphericalAligner(dims, sphere_dim=16, parameterization="soft", init_mode="mub", seed=s)
                m.fit_online_local(ds["train_x"], cfg=OnlineLocalConfig(epochs=35, lr=0.12, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, record_every=0, seed=s))
            elif code == "ns2":
                m = SphericalAligner(dims, sphere_dim=16, parameterization="soft", init_mode="mub", seed=s)
                m.fit_online_local(ds["train_x"], cfg=OnlineLocalConfig(epochs=35, lr=0.12, ortho_lr=0.5, ortho_steps=2, delta_floor=0.5, record_every=0, seed=s))
            elif code == "proc":
                m = SphericalAligner(dims, sphere_dim=16, parameterization="soft", init_mode="mub", seed=s)
                m.fit_online_local(ds["train_x"], cfg=OnlineLocalConfig(epochs=35, rule="procrustes", procrustes_ema=0.15, record_every=0, seed=s))
            ortho_rows[label].append(_full_diag(m, ds, s))

    out["orthogonality_ablation"] = {k: _agg(v) for k, v in ortho_rows.items()}

    # 4B: Uniformity Ablation (collapse-prone biased soft init so uniformity regularizers are genuinely stressed!)
    unif_specs = [
        ("None (collapse)", "none", 0.0),
        ("Wang-Isola (O(N^2))", "wang_isola", 0.20),
        ("SIGReg (Gaussian CF)", "sigreg", 0.35),
        ("SUSReg (Exact Beta W2)", "susreg", 0.45),
        ("Online MUB-only (0 unif)", "online_mub", 0.0),
    ]
    unif_rows: dict[str, list[dict[str, float]]] = {label: [] for label, _, _ in unif_specs}
    for s in seeds:
        ds = make_synthetic_dataset(num_concepts=12, sphere_dim=16, modality_dims=dims, samples_per_concept=12, seed=s)
        rng_b = np.random.default_rng(s + 900)
        init_raw = {k: jnp.asarray(0.08 * rng_b.normal(size=(16, dm)), dtype=jnp.float32) for k, dm in dims.items()}
        init_bias = {k: jnp.asarray(0.6 * np.ones((16,)) + 0.05 * rng_b.normal(size=(16,)), dtype=jnp.float32) for k in dims}

        for label, utype, lam in unif_specs:
            if utype == "online_mub":
                m = SphericalAligner(dims, sphere_dim=16, parameterization="soft", init_mode="mub", seed=s)
                m.fit_online_local(ds["train_x"], cfg=OnlineLocalConfig(epochs=35, lr=0.12, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, record_every=0, seed=s))
            else:
                m = SphericalAligner(dims, sphere_dim=16, parameterization="soft", use_bias=True, seed=s)
                for k in dims:
                    m.raw_params[k] = init_raw[k]
                    m.biases[k] = init_bias[k]
                m.fit_offline(
                    ds["train_x"],
                    cfg=OrthoSphereConfig(
                        steps=400,
                        lr=0.04,
                        uniformity_type=utype,
                        uniformity_weight=lam,
                        ortho_weight=0.0,
                        use_bias=True,
                        seed=s,
                    ),
                )
            unif_rows[label].append(_full_diag(m, ds, s))

    out["uniformity_ablation"] = {k: _agg(v) for k, v in unif_rows.items()}
    print("  Uniformity ablation (biased init) margins:", {k: round(v["margin"]["mean"], 3) for k, v in out["uniformity_ablation"].items()})

    # 4C: Empirical (eta, beta) Newton-Schulz Stability Phase Diagram (verifying Theorem 1 & (0, sqrt(3)) basin)
    eta_grid = [0.02, 0.05, 0.10, 0.16, 0.25, 0.35, 0.50, 0.65, 0.85, 1.10, 1.40]
    beta_grid = [0.0, 0.05, 0.15, 0.30, 0.50, 0.70, 0.90]
    phi = 0.5
    phase_cells: list[dict[str, Any]] = []
    for eta in eta_grid:
        for beta in beta_grid:
            ortho_errs = []
            max_sigmas = []
            top1s = []
            stable_flags = []
            for s in seeds:
                ds = make_synthetic_dataset(num_concepts=12, sphere_dim=16, modality_dims=dims, samples_per_concept=10, seed=s)
                m = SphericalAligner(dims, sphere_dim=16, parameterization="soft", init_mode="mub", seed=s)
                # Run custom tracked loop so we catch exact blow-up without NaN crash
                rots = {k: np.asarray(m.rotation_matrix(k), dtype=np.float64).copy() for k in dims}
                rng = np.random.default_rng(s)
                n_tr = len(ds["train_labels"])
                exploded = False
                peak_sig = 1.0
                for _ep in range(15):
                    for idx in rng.permutation(n_tr):
                        ys = {k: rots[k] @ ds["train_x"][k][idx] for k in dims}
                        zs = {k: ys[k] / max(float(np.linalg.norm(ys[k])), 1e-8) for k in dims}
                        z_sum = sum(zs.values())
                        for k in dims:
                            loo = z_sum - zs[k]
                            ln = float(np.linalg.norm(loo))
                            if ln < 1e-6:
                                continue
                            tgt = loo / ln
                            xk = ds["train_x"][k][idx]
                            denom = float(np.dot(xk, xk)) + phi
                            r_new = rots[k] + (eta / denom) * np.outer(tgt - ys[k], xk)
                            if beta > 0.0:
                                r_new = r_new + beta * (r_new - r_new @ (r_new.T @ r_new))
                            if not np.all(np.isfinite(r_new)) or float(np.max(np.abs(r_new))) > 1e4:
                                exploded = True
                                break
                            rots[k] = r_new
                        if exploded:
                            break
                    if exploded:
                        break
                    for k in dims:
                        sv = float(np.linalg.svd(rots[k], compute_uv=False)[0])
                        if sv > peak_sig:
                            peak_sig = sv

                if exploded:
                    ortho_errs.append(float("inf"))
                    max_sigmas.append(float("inf"))
                    top1s.append(0.0)
                    stable_flags.append(0.0)
                else:
                    oe = float(np.mean([np.sum((rots[k].T @ rots[k] - np.eye(dims[k])) ** 2) for k in dims]))
                    for k in dims:
                        m.raw_params[k] = jnp.asarray(rots[k], dtype=jnp.float32)
                    ev = _eval_model(m, ds, seed=s)
                    ortho_errs.append(oe)
                    max_sigmas.append(peak_sig)
                    top1s.append(ev["top1"])
                    stable_flags.append(1.0 if oe < 0.05 else 0.0)

            finite_oe = [x for x in ortho_errs if np.isfinite(x)]
            finite_sig = [x for x in max_sigmas if np.isfinite(x)]
            phase_cells.append({
                "eta": eta,
                "beta": beta,
                "phi": phi,
                "a_ratio": eta / (1.0 + phi),
                "theoretical_single_step_sigma_max": 1.0 + eta / (1.0 + phi),
                "stable_rate": float(np.mean(stable_flags)),
                "mean_ortho_error": float(np.mean(finite_oe)) if finite_oe else float("inf"),
                "mean_peak_sigma": float(np.mean(finite_sig)) if finite_sig else float("inf"),
                "mean_top1": float(np.mean(top1s)),
            })

    out["ns_phase_diagram"] = {
        "eta_grid": eta_grid,
        "beta_grid": beta_grid,
        "phi": phi,
        "theorem1_worst_case_eta_max": (1.0 + phi) / 9.0,
        "single_step_sigma_min_pos_eta_max": (1.0 + phi) / 2.0,
        "single_step_sqrt3_eta_max": (float(np.sqrt(3.0)) - 1.0) * (1.0 + phi),
        "cells": phase_cells,
    }

    # 4D: Anchor-Choice Sensitivity (symmetric vs slow anchor on 16D m0 vs slow anchor on narrow 8D m2)
    anchor_specs = [
        ("Symmetric (no anchor, w=1)", None, None),
        ("Soft Anchor m0 (16D, lr=0.02)", "m0", {"m0": 4.0, "m1": 1.0, "m2": 1.0, "m3": 1.0}),
        ("Soft Anchor m2 (8D narrow, lr=0.02)", "m2", {"m0": 1.0, "m1": 1.0, "m2": 4.0, "m3": 1.0}),
    ]
    anchor_rows: dict[str, list[dict[str, float]]] = {label: [] for label, _, _ in anchor_specs}
    for s in seeds:
        ds = make_synthetic_dataset(num_concepts=12, sphere_dim=16, modality_dims=dims, samples_per_concept=12, seed=s)
        for label, amod, mw in anchor_specs:
            m = SphericalAligner(dims, sphere_dim=16, parameterization="soft", init_mode="mub", seed=s)
            m.fit_online_local(
                ds["train_x"],
                cfg=OnlineLocalConfig(
                    epochs=35,
                    lr=0.14,
                    ortho_lr=0.5,
                    ortho_steps=1,
                    delta_floor=0.5,
                    anchor_modality=amod,
                    anchor_lr=0.02 if amod is not None else None,
                    modality_weights=mw,
                    record_every=0,
                    seed=s,
                ),
            )
            anchor_rows[label].append(_full_diag(m, ds, s))
    out["anchor_sensitivity"] = {k: _agg(v) for k, v in anchor_rows.items()}
    print("  Anchor sensitivity R@1:", {k: round(v["top1"]["mean"], 3) for k, v in out["anchor_sensitivity"].items()})
    return out


# =============================================================================
# Experiment 5: Zero-Drift (M+1)-th Modality Hot-Plugging
# =============================================================================

def run_exp5_hotplug(seeds: list[int]) -> dict[str, Any]:
    print("[Exp 5] Running M=4 -> M=5 hot-plugging backward-drift experiment...")
    base_dims = {"m0": 16, "m1": 16, "m2": 8, "m3": 8}
    all_dims = {**base_dims, "m4": 8}
    base_mods = tuple(base_dims.keys())

    methods = [
        "OrthoSphere-QR (Frozen 1..4)",
        "OrthoSphere-Res (Frozen 1..4)",
        "OrthoSphere-Online (Frozen 1..4)",
        "Pairwise-CLIP-Shared (Fine-tuned)",
        "Pairwise-CLIP-Shared (Frozen 1..4)",
        "CentroBind (Fine-tuned)",
        "CentroBind (Frozen 1..4)",
        "Symile (Fine-tuned)",
        "GRAM (Fine-tuned)",
        "GPA (Refit all 5)",
        "GPA (Frozen 1..4)",
    ]
    rows: dict[str, list[dict[str, float]]] = {m: [] for m in methods}

    for s in seeds:
        ds = make_synthetic_dataset(num_concepts=12, sphere_dim=16, modality_dims=all_dims, samples_per_concept=16, seed=s)
        base_train = {m: ds["train_x"][m] for m in base_mods}

        # Realistic hot-plug adaptation set: 5th modality arrives paired with a subset of 8 of the 12 concepts
        # (with slightly higher noise). Fine-tuning joint models drifts representations on the 4 omitted concepts!
        rng = np.random.default_rng(s + 1234)
        hp_mask_idx = ds["train_labels"] < 8
        hp_train = {}
        for m, dm in all_dims.items():
            x_sub = ds["train_x"][m][hp_mask_idx]
            if m != "m4":
                # Slight domain shift noise on new adaptation batch
                x_sub = _norm_np(x_sub + 0.08 * rng.normal(size=x_sub.shape).astype(np.float32))
            hp_train[m] = x_sub

        def _measure_hotplug(model: Any, before_z: dict[str, np.ndarray], before_base_r1: float) -> dict[str, float]:
            after_z = {m: np.asarray(model.project(m, ds["test_x"][m]), dtype=np.float32) for m in base_mods}
            embed_max_drift = max(float(np.max(np.abs(after_z[m] - before_z[m]))) for m in base_mods)
            embed_cos_drift = float(
                np.mean([1.0 - float(np.mean(np.sum(after_z[m] * before_z[m], axis=1))) for m in base_mods])
            )
            after_base_r1 = _eval_model(model, ds, modalities=base_mods, seed=s)["top1"]

            # Evaluate 5th modality retrieval on all 12 concepts & on the 8 seen concepts
            z4_te = np.asarray(model.project("m4", ds["test_x"]["m4"]), dtype=np.float32)
            r1_all_list = []
            r1_seen_list = []
            seen_te = ds["test_labels"] < 8
            for bm in base_mods:
                g_all = np.asarray(model.project(bm, ds["protos"][bm]), dtype=np.float32)
                r1_all_list.append(cross_modal_retrieval(z4_te, ds["test_labels"], g_all, ks=(1,))["R@1"])
                r1_seen_list.append(
                    cross_modal_retrieval(z4_te[seen_te], ds["test_labels"][seen_te], g_all[:8], np.arange(8), ks=(1,))["R@1"]
                )
            return {
                "base_r1_before": before_base_r1,
                "base_r1_after": after_base_r1,
                "backward_r1_delta": after_base_r1 - before_base_r1,
                "embed_max_drift": embed_max_drift,
                "embed_cos_drift": embed_cos_drift,
                "new_mod_r1_all12": float(np.mean(r1_all_list)),
                "new_mod_r1_seen8": float(np.mean(r1_seen_list)),
            }

        # 1) OrthoSphere-QR (Frozen 1..4)
        m_qr = SphericalAligner(base_dims, sphere_dim=16, parameterization="qr", init_mode="mub", seed=s)
        m_qr.fit_offline(base_train, cfg=OrthoSphereConfig(steps=300, lr=0.04, uniformity_weight=0.35, seed=s))
        bz = {m: np.asarray(m_qr.project(m, ds["test_x"][m]), dtype=np.float32) for m in base_mods}
        br = _eval_model(m_qr, ds, modalities=base_mods, seed=s)["top1"]
        m_qr.add_modality("m4", 8)
        m_qr.fit_offline(hp_train, frozen_modalities=base_mods, cfg=OrthoSphereConfig(steps=250, lr=0.04, uniformity_weight=0.20, seed=s + 10))
        rows["OrthoSphere-QR (Frozen 1..4)"].append(_measure_hotplug(m_qr, bz, br))

        # 2) OrthoSphere-Res (Frozen 1..4)
        m_res = OrthoSphereRes(base_dims, sphere_dim=16, max_alpha=0.5, seed=s)
        m_res.fit_offline(base_train, cfg=OrthoSphereResConfig(steps=300, lr=0.03, res_reg=0.05, seed=s))
        bz = {m: np.asarray(m_res.project(m, ds["test_x"][m]), dtype=np.float32) for m in base_mods}
        br = _eval_model(m_res, ds, modalities=base_mods, seed=s)["top1"]
        m_res.add_modality("m4", 8)
        m_res.fit_offline(hp_train, frozen_modalities=base_mods, cfg=OrthoSphereResConfig(steps=250, lr=0.03, res_reg=0.05, seed=s + 10))
        rows["OrthoSphere-Res (Frozen 1..4)"].append(_measure_hotplug(m_res, bz, br))

        # 3) OrthoSphere-Online (Frozen 1..4)
        m_on = SphericalAligner(base_dims, sphere_dim=16, parameterization="soft", init_mode="mub", seed=s)
        m_on.fit_online_local(base_train, cfg=OnlineLocalConfig(epochs=30, lr=0.14, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, record_every=0, seed=s))
        bz = {m: np.asarray(m_on.project(m, ds["test_x"][m]), dtype=np.float32) for m in base_mods}
        br = _eval_model(m_on, ds, modalities=base_mods, seed=s)["top1"]
        m_on.add_modality("m4", 8)
        m_on.fit_online_local(hp_train, frozen_modalities=base_mods, cfg=OnlineLocalConfig(epochs=30, lr=0.14, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, record_every=0, seed=s + 10))
        rows["OrthoSphere-Online (Frozen 1..4)"].append(_measure_hotplug(m_on, bz, br))

        # 4 & 5) Pairwise-CLIP-Shared (Fine-tuned vs Frozen 1..4)
        bcfg_init = BaselineConfig(steps=280, lr=0.03, batch_size=64, seed=s)
        bcfg_hp = BaselineConfig(steps=220, lr=0.02, batch_size=64, seed=s + 10)
        for ft_label, frz in (("Pairwise-CLIP-Shared (Fine-tuned)", ()), ("Pairwise-CLIP-Shared (Frozen 1..4)", base_mods)):
            m_cl = PairwiseCLIPAligner(base_dims, sphere_dim=16, shared_head=True, seed=s)
            m_cl.fit(base_train, cfg=bcfg_init)
            bz = {m: np.asarray(m_cl.project(m, ds["test_x"][m]), dtype=np.float32) for m in base_mods}
            br = _eval_model(m_cl, ds, modalities=base_mods, seed=s)["top1"]
            m_cl.add_modality("m4", 8)
            m_cl.fit(hp_train, frozen_modalities=frz, cfg=bcfg_hp)
            rows[ft_label].append(_measure_hotplug(m_cl, bz, br))

        # 6 & 7) CentroBind (Fine-tuned vs Frozen 1..4)
        for ft_label, frz in (("CentroBind (Fine-tuned)", ()), ("CentroBind (Frozen 1..4)", base_mods)):
            m_cb = CentroBindAligner(base_dims, sphere_dim=16, seed=s)
            m_cb.fit(base_train, cfg=bcfg_init)
            bz = {m: np.asarray(m_cb.project(m, ds["test_x"][m]), dtype=np.float32) for m in base_mods}
            br = _eval_model(m_cb, ds, modalities=base_mods, seed=s)["top1"]
            m_cb.add_modality("m4", 8)
            m_cb.fit(hp_train, frozen_modalities=frz, cfg=bcfg_hp)
            rows[ft_label].append(_measure_hotplug(m_cb, bz, br))

        # 8) Symile (Fine-tuned)
        m_sy = SymileAligner(base_dims, sphere_dim=16, missing_drop_prob=0.35, seed=s)
        m_sy.fit(base_train, cfg=bcfg_init)
        bz = {m: np.asarray(m_sy.project(m, ds["test_x"][m]), dtype=np.float32) for m in base_mods}
        br = _eval_model(m_sy, ds, modalities=base_mods, seed=s)["top1"]
        m_sy.add_modality("m4", 8)
        m_sy.fit(hp_train, cfg=bcfg_hp)
        rows["Symile (Fine-tuned)"].append(_measure_hotplug(m_sy, bz, br))

        # 9) GRAM (Fine-tuned)
        m_gr = GRAMAligner(base_dims, sphere_dim=16, seed=s)
        m_gr.fit(base_train, cfg=bcfg_init)
        bz = {m: np.asarray(m_gr.project(m, ds["test_x"][m]), dtype=np.float32) for m in base_mods}
        br = _eval_model(m_gr, ds, modalities=base_mods, seed=s)["top1"]
        m_gr.add_modality("m4", 8)
        m_gr.fit(hp_train, cfg=bcfg_hp)
        rows["GRAM (Fine-tuned)"].append(_measure_hotplug(m_gr, bz, br))

        # 10 & 11) GPA (Refit all 5 vs Frozen 1..4)
        for ft_label, frz in (("GPA (Refit all 5)", ()), ("GPA (Frozen 1..4)", base_mods)):
            m_gp = GPAAligner(base_dims, sphere_dim=16, seed=s)
            m_gp.fit(base_train, max_iters=30)
            bz = {m: np.asarray(m_gp.project(m, ds["test_x"][m]), dtype=np.float32) for m in base_mods}
            br = _eval_model(m_gp, ds, modalities=base_mods, seed=s)["top1"]
            m_gp.add_modality("m4", 8)
            m_gp.fit(hp_train, frozen_modalities=frz, max_iters=30)
            rows[ft_label].append(_measure_hotplug(m_gp, bz, br))

    summary = {k: _agg(v) for k, v in rows.items()}
    for k, v in summary.items():
        print(
            f"  {k:36s} | drift={v['embed_max_drift']['mean']:.2e} "
            f"| dR@1={v['backward_r1_delta']['mean']:+.3f} "
            f"| m4->1..4 (all12/seen8)={v['new_mod_r1_all12']['mean']:.3f}/{v['new_mod_r1_seen8']['mean']:.3f}"
        )
    return summary


def _save_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  -> Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OrthoSphere controlled synthetic benchmark suite.")
    parser.add_argument("--exps", nargs="+", type=int, default=[1, 2, 3, 4, 5], help="Experiment numbers to run (1..5)")
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds per config")
    args = parser.parse_args()

    seeds = list(range(int(args.seeds)))
    t_start = time.perf_counter()

    if 1 in args.exps:
        _save_json(RESULTS_DIR / "synthetic_exp1_scaling.json", run_exp1_scaling(seeds))
    if 2 in args.exps:
        _save_json(RESULTS_DIR / "synthetic_exp2_missing_bridge.json", run_exp2_missing_bridge(seeds))
    if 3 in args.exps:
        _save_json(RESULTS_DIR / "synthetic_exp3_warp.json", run_exp3_warp(seeds))
    if 4 in args.exps:
        _save_json(RESULTS_DIR / "synthetic_exp4_ablations_phase.json", run_exp4_ablations_phase(seeds))
    if 5 in args.exps:
        _save_json(RESULTS_DIR / "synthetic_exp5_hotplug.json", run_exp5_hotplug(seeds))

    print(f"[Done] Completed synthetic experiments {args.exps} in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
