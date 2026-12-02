"""Standardized evaluation metrics for public multimodal benchmarks.

All metrics operate purely on NumPy arrays of raw and aligned embeddings
so every method (OrthoSphere family, Pairwise CLIP, Anchor-CLIP, Symile,
GRAM, GPA, Unconstrained MLP) is scored identically.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy.special import betaincinv
from scipy.stats import spearmanr


def l2_normalize_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    norms = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps * eps)
    return x / norms


def instance_retrieval_metrics(
    z_query: np.ndarray,
    z_gallery: np.ndarray,
    ks: Sequence[int] = (1, 5, 10),
    use_abs_sim: bool = False,
) -> Dict[str, float]:
    """Compute instance-level Recall@K, Median Rank, and MRR for 1-to-1 aligned pairs."""
    q = l2_normalize_np(z_query)
    g = l2_normalize_np(z_gallery)
    sim = q @ g.T
    if use_abs_sim:
        sim = np.abs(sim)
    diag = np.diag(sim)[:, None]
    greater = np.sum(sim > diag + 1e-12, axis=1)
    ranks = greater + 1
    out: Dict[str, float] = {}
    for k in ks:
        out[f"R@{k}"] = float(np.mean(ranks <= k))
    out["MedR"] = float(np.median(ranks))
    out["MRR"] = float(np.mean(1.0 / ranks))
    return out


def class_zeroshot_metrics(
    z_query: np.ndarray,
    query_labels: np.ndarray,
    z_class_prototypes: np.ndarray,
    ks: Sequence[int] = (1, 5),
    use_abs_sim: bool = False,
) -> Dict[str, float]:
    """Zero-shot classification Top-K accuracy against per-class prototypes."""
    q = l2_normalize_np(z_query)
    p = l2_normalize_np(z_class_prototypes)
    labels = np.asarray(query_labels, dtype=np.int64)
    sim = q @ p.T
    if use_abs_sim:
        sim = np.abs(sim)
    order = np.argsort(-sim, axis=1)
    out: Dict[str, float] = {}
    for k in ks:
        topk = order[:, :k]
        hits = np.any(topk == labels[:, None], axis=1)
        out[f"Top@{k}"] = float(np.mean(hits))
    return out


def class_retrieval_metrics(
    z_query: np.ndarray,
    query_labels: np.ndarray,
    z_gallery: np.ndarray,
    gallery_labels: np.ndarray,
    ks: Sequence[int] = (1, 5, 10),
) -> Dict[str, float]:
    """Cross-modal class-match Recall@K (any top-K retrieved gallery item shares label)."""
    q = l2_normalize_np(z_query)
    g = l2_normalize_np(z_gallery)
    ql = np.asarray(query_labels, dtype=np.int64)
    gl = np.asarray(gallery_labels, dtype=np.int64)
    sim = q @ g.T
    max_k = max(ks)
    topk_idx = np.argpartition(-sim, kth=min(max_k, g.shape[0] - 1), axis=1)[:, :max_k]
    rows = np.arange(q.shape[0])[:, None]
    topk_sims = sim[rows, topk_idx]
    local_order = np.argsort(-topk_sims, axis=1)
    sorted_idx = topk_idx[rows, local_order]
    sorted_labels = gl[sorted_idx]
    out: Dict[str, float] = {}
    for k in ks:
        hits = np.any(sorted_labels[:, :k] == ql[:, None], axis=1)
        out[f"R@{k}"] = float(np.mean(hits))
    return out


def intra_modal_geometry_preservation(
    x_raw: np.ndarray,
    z_proj: np.ndarray,
    k: int = 10,
    max_pairs: int = 1000,
    seed: int = 0,
) -> Dict[str, float]:
    """Measure intra-modal k-NN recall and pairwise-cosine Spearman rank correlation."""
    xr = l2_normalize_np(x_raw)
    zp = l2_normalize_np(z_proj)
    n = xr.shape[0]
    if n > max_pairs:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_pairs, replace=False)
        xr = xr[idx]
        zp = zp[idx]
        n = max_pairs

    sim_raw = xr @ xr.T
    sim_proj = zp @ zp.T

    k_eff = min(k, n - 1)
    sr = sim_raw.copy()
    sp = sim_proj.copy()
    np.fill_diagonal(sr, -np.inf)
    np.fill_diagonal(sp, -np.inf)
    nn_raw = np.argsort(-sr, axis=1)[:, :k_eff]
    nn_proj = np.argsort(-sp, axis=1)[:, :k_eff]
    recalls = [
        len(set(nn_raw[i].tolist()) & set(nn_proj[i].tolist())) / float(k_eff)
        for i in range(n)
    ]

    tri = np.triu_indices(n, k=1)
    v_raw = sim_raw[tri]
    v_proj = sim_proj[tri]
    rho = float(spearmanr(v_raw, v_proj).statistic)
    if np.isnan(rho):
        rho = 0.0
    max_cos_err = float(np.max(np.abs(v_raw - v_proj)))
    mae_cos_err = float(np.mean(np.abs(v_raw - v_proj)))

    return {
        f"knn{k}_recall": float(np.mean(recalls)),
        "spearman_rho": rho,
        "max_cos_distortion": max_cos_err,
        "mae_cos_distortion": mae_cos_err,
    }


def uniformity_and_rank_diagnostics(
    z: np.ndarray,
    n_slices: int = 128,
    seed: int = 0,
) -> Dict[str, float]:
    """Compute exact Beta-quantile SUSReg W2^2, Wang-Isola uniformity, and effective rank."""
    z = l2_normalize_np(z)
    n, d = z.shape
    rng = np.random.default_rng(seed)

    q = (np.arange(1, n + 1, dtype=np.float64) - 0.5) / float(n)
    alpha = 0.5 * (d - 1)
    v_star = 2.0 * betaincinv(alpha, alpha, q) - 1.0
    dirs = rng.standard_normal((d, n_slices))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12
    proj = np.sort(z @ dirs, axis=0)
    susreg_w2 = float(np.mean((proj - v_star[:, None]) ** 2))

    sub = z[: min(n, 1000)]
    sim = sub @ sub.T
    sq_dist = np.maximum(0.0, 2.0 - 2.0 * sim)
    tri = np.triu_indices(sub.shape[0], k=1)
    wi_unif = float(np.log(np.mean(np.exp(-2.0 * sq_dist[tri])) + 1e-12))

    centered = z - np.mean(z, axis=0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    s = s[s > 1e-12]
    p = s / np.sum(s)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-15))))

    mean_cos = float(np.mean(sim[tri]))

    return {
        "susreg_w2": susreg_w2,
        "wang_isola_unif": wi_unif,
        "effective_rank": eff_rank,
        "mean_pairwise_cos": mean_cos,
    }


def orthogonality_error(weight: np.ndarray) -> float:
    """Compute ||W^T W - I||_F^2 (for tall/square W in R^{d x d_m})."""
    w = np.asarray(weight, dtype=np.float64)
    if w.shape[0] >= w.shape[1]:
        gram = w.T @ w
        eye = np.eye(w.shape[1], dtype=np.float64)
    else:
        gram = w @ w.T
        eye = np.eye(w.shape[0], dtype=np.float64)
    diff = gram - eye
    return float(np.sum(diff * diff))


def aggregate_seed_dicts(runs: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Compute mean, std, se across multi-seed scalar metric dicts."""
    if not runs:
        return {}
    keys = sorted(set().union(*(r.keys() for r in runs)))
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([r[k] for r in runs if k in r], dtype=np.float64)
        n = len(vals)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        se = float(std / np.sqrt(n)) if n > 1 else 0.0
        out[k] = {"mean": mean, "std": std, "se": se, "n": int(n)}
    return out
