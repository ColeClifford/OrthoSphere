"""Shared evaluation metrics for multimodal spherical alignment benchmarks."""
from __future__ import annotations

from typing import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import spearmanr

from orthosphere.loss import (
    EPS,
    effective_rank,
    mean_pairwise_cosine,
    susreg_loss,
    wang_isola_uniformity_loss,
)


def _norm_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr / np.sqrt(np.sum(arr * arr, axis=-1, keepdims=True) + EPS * EPS)


def cross_modal_retrieval(
    query_z: np.ndarray,
    query_labels: np.ndarray,
    gallery_z: np.ndarray,
    gallery_labels: np.ndarray | None = None,
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """Compute cross-modal retrieval Recall@K using cosine similarity on S^{d-1}.

    Supports both concept-prototype galleries (where ``gallery_labels`` defaults to
    ``arange(len(gallery_z))``) and multi-instance galleries (any match in top-K counts).
    """
    q = _norm_np(query_z)
    g = _norm_np(gallery_z)
    q_lab = np.asarray(query_labels)
    g_lab = np.arange(len(g)) if gallery_labels is None else np.asarray(gallery_labels)

    sims = q @ g.T  # (N_q, N_g)
    order = np.argsort(-sims, axis=1)
    sorted_labels = g_lab[order]

    out: dict[str, float] = {}
    max_g = len(g)
    for k in ks:
        kk = min(int(k), max_g)
        hits = np.any(sorted_labels[:, :kk] == q_lab[:, None], axis=1)
        out[f"R@{k}"] = float(np.mean(hits))
    return out


def intra_modal_knn_preservation(
    x_raw: np.ndarray,
    z_aligned: np.ndarray,
    k: int = 5,
    max_points: int = 512,
    seed: int = 0,
) -> dict[str, float]:
    """Measure intra-modal geometric preservation before vs. after alignment.

    Returns:
      - ``knn_recall``: mean fraction of top-k cosine neighbors preserved (1.0 for exact isometry).
      - ``spearman_rho``: Spearman rank correlation of off-diagonal pairwise cosines.
      - ``max_cosine_distortion``: max |<z_i, z_j> - <x_i, x_j>| across off-diagonal pairs.
      - ``mean_cosine_distortion``: mean |<z_i, z_j> - <x_i, x_j>| across off-diagonal pairs.
    """
    x = _norm_np(x_raw)
    z = _norm_np(z_aligned)
    n = len(x)
    if n > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_points, replace=False)
        x = x[idx]
        z = z[idx]
        n = max_points

    sim_x = x @ x.T
    sim_z = z @ z.T

    kk = min(int(k), max(n - 1, 1))
    # Mask self-similarity for k-NN lookup
    sim_x_nd = sim_x.copy()
    sim_z_nd = sim_z.copy()
    np.fill_diagonal(sim_x_nd, -np.inf)
    np.fill_diagonal(sim_z_nd, -np.inf)

    nn_x = np.argsort(-sim_x_nd, axis=1)[:, :kk]
    nn_z = np.argsort(-sim_z_nd, axis=1)[:, :kk]
    recalls = [
        len(set(nn_x[i].tolist()) & set(nn_z[i].tolist())) / float(kk)
        for i in range(n)
    ]

    tri = np.triu_indices(n, k=1)
    vx = sim_x[tri]
    vz = sim_z[tri]
    diff = np.abs(vz - vx)

    if np.std(vx) < 1e-12 or np.std(vz) < 1e-12:
        rho = 0.0
    else:
        res = spearmanr(vx, vz)
        rho = float(res.statistic) if np.isfinite(res.statistic) else 0.0

    return {
        "knn_recall": float(np.mean(recalls)),
        "spearman_rho": rho,
        "max_cosine_distortion": float(np.max(diff)) if len(diff) else 0.0,
        "mean_cosine_distortion": float(np.mean(diff)) if len(diff) else 0.0,
    }


def concept_separation_margin(
    proto_z_by_mod: Mapping[str, np.ndarray],
) -> dict[str, float]:
    """Mean same-concept cross-modal cosine and separation margin vs. hardest impostor."""
    mods = tuple(proto_z_by_mod.keys())
    zs = [_norm_np(proto_z_by_mod[m]) for m in mods]
    same_cos: list[float] = []
    margins: list[float] = []
    for i in range(len(mods)):
        for j in range(len(mods)):
            if i == j:
                continue
            sim = zs[i] @ zs[j].T
            diag = np.diag(sim)
            off = sim - 2.0 * np.eye(len(diag), dtype=np.float32)
            max_other = np.max(off, axis=1)
            same_cos.append(float(np.mean(diag)))
            margins.append(float(np.mean(diag - max_other)))
    return {
        "mean_same_concept_cosine": float(np.mean(same_cos)) if same_cos else 1.0,
        "separation_margin": float(np.mean(margins)) if margins else 0.0,
    }


def uniformity_diagnostics(
    z: np.ndarray | jax.Array,
    seed: int = 0,
    num_slices: int = 128,
) -> dict[str, float]:
    """Compute hyperspherical uniformity diagnostics (SUSReg, Wang-Isola, MPC, EffRank)."""
    z_arr = jnp.asarray(z, dtype=jnp.float32)
    key = jax.random.PRNGKey(seed)
    return {
        "susreg_w2": float(susreg_loss(z_arr, key, num_slices=num_slices)),
        "wang_isola_unif": float(wang_isola_uniformity_loss(z_arr)),
        "mean_pairwise_cosine": float(mean_pairwise_cosine(z_arr)),
        "effective_rank": float(effective_rank(z_arr)),
    }
