#!/usr/bin/env python3
"""v7 Converged Offline Multimodal Benchmarks (n=5 seeds, validation-selected single (d*, lam*)).

Produces `results/gpu_v7_offline_converged.json` (strict RFC JSON, allow_nan=False, n=5 seeds, mean + std):
  - Runs on GPU if `gpu_guard` reports idle; otherwise cleanly runs CPU-only (`CUDA_VISIBLE_DEVICES=""`)
    with zero GPU interference and logs exact hardware transparently.
  - Strictly splits 10% validation from train (zero test-set peeking!) to:
      (i) Select per-method learning rate lr in {1e-3, 3e-3, 1e-2, 3e-2} on 10% val,
     (ii) Select ONE single fixed (d*, lam*) configuration per benchmark for Wide Stiefel
          (zero cross-dimension stitching!).
  - Trains all learned methods with cosine LR decay for 1,500 steps with best-val checkpointing.
  - Fixes ModelNet40 duplicate class-text false negatives via deduplicated 40-class prototype
    cross-entropy / multi-positive contrastive objectives for ALL contrastive baselines
    (CLIP-Shared, CentroBind, Symile, GRAM, Soft-Ortho+InfoNCE, Wide-InfoNCE).
  - Evaluates ALL 12 methods across BOTH Flickr8k-Large & ModelNet40-Full with ZERO '--' blanks:
      OrthoSphere-QR (Full), OrthoSphere-Wide-QR (d*), OrthoSphere-Wide-InfoNCE (d*),
      Soft-Ortho + InfoNCE (d*), GPA (Full), Wide GPA (d*), MAXVAR-GCCA (Full), MAXVAR-GCCA (d*),
      CLIP-Shared (d*), CentroBind (d*), Symile (d*), GRAM (d*, native |cos| & 4-way volume).
  - Evaluates Full Alignment, Unseen Indirect Bridge, Hot-Plug (both Frozen and Fine-Tuned for
    unconstrained baselines), Intra-Modal k-NN@10, Downstream Sem@5 / Ridge Linear Probe, and
    paired t-tests vs. column-best across n=5 seeds.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from gpu_guard import query_gpu_status  # noqa: E402
from metrics import (  # noqa: E402
    aggregate_seed_dicts,
    class_zeroshot_metrics,
    instance_retrieval_metrics,
    intra_modal_geometry_preservation,
    l2_normalize_np,
    orthogonality_error,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v7 Converged Offline Benchmarks (n=5 seeds, val-selected)")
    p.add_argument("--flickr-cache", type=str, default="/data/orthosphere/cache/flickr8k_large.npz")
    p.add_argument("--modelnet-cache", type=str, default="/data/orthosphere/cache/modelnet40_full_768.npz")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/gpu_v7_offline_converged.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--val-tune-steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--force-cpu", action="store_true")
    p.add_argument("--cpu-threads", type=int, default=12)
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
# Data Loading & Train/Val Split (Strictly Train-Only Centering, Zero Test Peek)
# ---------------------------------------------------------------------------

def _load_dataset(cache_path: str) -> Dict[str, Any]:
    import numpy as np

    d = np.load(cache_path, allow_pickle=True)
    meta = json.loads(str(d["metadata_json"]))
    is_mn40 = meta.get("task_type") == "4mod_retrieval_and_classification"
    mods = ("rgb", "depth", "pointcloud", "text") if is_mn40 else ("image", "audio", "text")

    tr_raw = {m: np.asarray(d[f"train_{m}"], dtype=np.float32) for m in mods}
    te_raw = {m: np.asarray(d[f"test_{m}"], dtype=np.float32) for m in mods}
    dims = {m: int(tr_raw[m].shape[1]) for m in mods}

    # Train-only mean centering + unit normalization
    means = {m: tr_raw[m].mean(axis=0, keepdims=True) for m in mods}
    tr_c = {m: l2_normalize_np(tr_raw[m] - means[m]).astype(np.float32) for m in mods}
    te_c = {m: l2_normalize_np(te_raw[m] - means[m]).astype(np.float32) for m in mods}

    y_tr = np.asarray(d["train_labels"], dtype=np.int64) if is_mn40 else None
    y_te = np.asarray(d["test_labels"], dtype=np.int64) if is_mn40 else None
    proto_c = (
        l2_normalize_np(np.asarray(d["class_text_prototypes"], dtype=np.float32) - means["text"]).astype(np.float32)
        if is_mn40
        else None
    )

    # Fixed deterministic 90/10 train/val split (never touches test!)
    rng = np.random.default_rng(42)
    n = len(tr_c[mods[0]])
    if is_mn40:
        tr_idx_l, va_idx_l = [], []
        for c in range(40):
            ci = np.where(y_tr == c)[0]
            rng.shuffle(ci)
            nv = max(2, int(round(0.10 * len(ci))))
            va_idx_l.append(ci[:nv])
            tr_idx_l.append(ci[nv:])
        tr_idx = np.sort(np.concatenate(tr_idx_l))
        va_idx = np.sort(np.concatenate(va_idx_l))
    else:
        perm = rng.permutation(n)
        nv = int(round(0.10 * n))
        va_idx = np.sort(perm[:nv])
        tr_idx = np.sort(perm[nv:])

    return {
        "meta": meta,
        "is_mn40": is_mn40,
        "modalities": mods,
        "dims": dims,
        "train_c": tr_c,
        "test_c": te_c,
        "train_labels": y_tr,
        "test_labels": y_te,
        "class_text_proto_c": proto_c,
        "fit_idx": tr_idx,
        "val_idx": va_idx,
    }


# ---------------------------------------------------------------------------
# Closed-Form Baselines: Alternating Wide/Full GPA & Exact MAXVAR-GCCA (SRM)
# ---------------------------------------------------------------------------

def _init_stiefel_np(rng: "np.random.Generator", d: int, dm: int) -> "np.ndarray":
    import numpy as np

    r, c = (d, dm) if d >= dm else (dm, d)
    q, rr = np.linalg.qr(rng.standard_normal((r, c)))
    s = np.where(np.diag(rr) >= 0.0, 1.0, -1.0)
    mat = (q * s[None, :]).astype(np.float32)
    return mat if d >= dm else mat.T


def _svd_safe(mat: "np.ndarray"):
    import numpy as np
    from scipy.linalg import svd as scipy_svd

    try:
        return np.linalg.svd(mat, full_matrices=False)
    except np.linalg.LinAlgError:
        return scipy_svd(mat, full_matrices=False, lapack_driver="gesvd")


def _fit_gpa_np(
    dims: Mapping[str, int],
    train_data: Mapping[str, "np.ndarray"],
    sphere_dim: int,
    active_mask: Optional[Mapping[str, "np.ndarray"]] = None,
    frozen_rots: Optional[Mapping[str, "np.ndarray"]] = None,
    max_iters: int = 30,
    tol: float = 1e-4,
    seed: int = 0,
) -> Tuple[Dict[str, "np.ndarray"], float]:
    """Exact alternating Gauss-Seidel Orthogonal Procrustes (tall R^T R = I_{d_m} or wide R R^T = I_d).

    Each step updates R_m <- U V^T where U Sigma V^T = SVD(sum_{k != m} (w_m w_k Z_k)^T X_m),
    strictly maximizing Tr(R_m^T C_m) over the Stiefel manifold (tall or wide).
    """
    import numpy as np

    t0 = time.perf_counter()
    present = tuple(m for m in dims if m in train_data)
    frozen = set(frozen_rots.keys()) if frozen_rots else set()
    trainable = tuple(m for m in present if m not in frozen)
    x_np = {m: np.asarray(train_data[m], dtype=np.float64) for m in present}
    n_total = len(x_np[present[0]])
    m_np = {
        m: np.asarray(active_mask[m], dtype=np.float64) if (active_mask and m in active_mask) else np.ones(n_total)
        for m in present
    }
    valid = (sum(m_np.values()) >= 2.0).astype(np.float64)

    rng = np.random.default_rng(seed)
    rots = {
        m: (np.asarray(frozen_rots[m], dtype=np.float64).copy() if m in frozen else _init_stiefel_np(rng, sphere_dim, dims[m]).astype(np.float64))
        for m in present
    }

    for _ in range(max_iters):
        max_delta = 0.0
        for m in trainable:
            loo = np.zeros((n_total, sphere_dim), dtype=np.float64)
            for other in present:
                if other != m:
                    loo += (m_np[other] * valid)[:, None] * (x_np[other] @ rots[other].T)
            cross = ((m_np[m] * valid)[:, None] * loo).T @ x_np[m]
            u, _, vt = _svd_safe(cross)
            new_r = u @ vt
            delta = float(np.linalg.norm(new_r - rots[m], ord="fro"))
            max_delta = max(max_delta, delta)
            rots[m] = new_r
        if max_delta < tol:
            break

    return {m: rots[m].astype(np.float32) for m in present}, float(time.perf_counter() - t0)


def _fit_maxvar_gcca_np(
    dims: Mapping[str, int],
    train_data: Mapping[str, "np.ndarray"],
    sphere_dim: int,
    active_mask: Optional[Mapping[str, "np.ndarray"]] = None,
    frozen_rots: Optional[Mapping[str, "np.ndarray"]] = None,
    reg: float = 1e-2,
) -> Tuple[Dict[str, "np.ndarray"], float]:
    """Exact closed-form MAXVAR-GCCA (Carroll 1968; Kettenring 1971; regularized SRM).

    Computes regularized whitening C_m^{-1/2} = (X_m^T X_m / n_m + reg I)^{-1/2},
    extracts the top-d shared latent eigenvectors G of sum_m X_m_tilde X_m_tilde^T via
    dual block covariance H^T H (size sum d_m x sum d_m), and solves closed-form
    ridge projection W_m = G^T X_m (X_m^T X_m + reg * n_m * I)^{-1}.
    When `frozen_rots` is provided (hot-plugging), freezes existing W_m and solves exact
    ridge regression of the new modality onto the frozen consensus.
    """
    import numpy as np

    t0 = time.perf_counter()
    present = tuple(m for m in dims if m in train_data)
    frozen = set(frozen_rots.keys()) if frozen_rots else set()
    trainable = tuple(m for m in present if m not in frozen)
    x_np = {m: np.asarray(train_data[m], dtype=np.float64) for m in present}
    n_total = len(x_np[present[0]])
    m_np = {
        m: np.asarray(active_mask[m], dtype=np.float64) if (active_mask and m in active_mask) else np.ones(n_total)
        for m in present
    }
    valid = (sum(m_np.values()) >= 2.0).astype(np.float64)

    if frozen:
        # Zero-drift hot-plug: regress trainable modality onto normalized frozen consensus
        rots = {m: np.asarray(frozen_rots[m], dtype=np.float32).copy() for m in frozen if m in present}
        g_sum = np.zeros((n_total, sphere_dim), dtype=np.float64)
        for fm in frozen:
            if fm in present:
                zf = l2_normalize_np(x_np[fm] @ np.asarray(frozen_rots[fm], dtype=np.float64).T)
                g_sum += (m_np[fm] * valid)[:, None] * zf
        g_target = l2_normalize_np(g_sum)
        for m in trainable:
            wm_mask = (m_np[m] * valid) > 0.5
            xm = x_np[m][wm_mask]
            gm = g_target[wm_mask]
            nm = max(len(xm), 1)
            gram = xm.T @ xm + (reg * nm) * np.eye(dims[m], dtype=np.float64)
            w_t = np.linalg.solve(gram, xm.T @ gm)  # (d_m, d)
            rots[m] = w_t.T.astype(np.float32)
        return rots, float(time.perf_counter() - t0)

    # Full or masked MAXVAR-GCCA
    h_blocks = []
    reg_inv_cache = {}
    for m in present:
        w = (m_np[m] * valid)[:, None]
        xm_w = w * x_np[m]
        nm = max(float(np.sum(w)), 1.0)
        cov = (xm_w.T @ xm_w) / nm + reg * np.eye(dims[m], dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-8)
        inv_sqrt = (eigvecs / np.sqrt(eigvals)[None, :]) @ eigvecs.T
        inv_cov = (eigvecs / eigvals[None, :]) @ eigvecs.T
        reg_inv_cache[m] = (xm_w, nm, inv_cov)
        h_blocks.append((xm_w @ inv_sqrt) / np.sqrt(nm))

    h_mat = np.concatenate(h_blocks, axis=1)  # (N, sum d_m)
    # Solve top-d singular vectors via D x D Gram matrix H^T H
    gram_h = h_mat.T @ h_mat
    evals, evecs = np.linalg.eigh(gram_h)
    idx = np.argsort(-evals)
    k_eff = min(sphere_dim, len(idx))
    top_vals = np.maximum(evals[idx[:k_eff]], 1e-10)
    top_vecs = evecs[:, idx[:k_eff]]
    g_mat = (h_mat @ top_vecs) / np.sqrt(top_vals)[None, :]  # (N, k_eff)
    if k_eff < sphere_dim:
        pad = np.zeros((n_total, sphere_dim - k_eff), dtype=np.float64)
        g_mat = np.concatenate([g_mat, pad], axis=1)

    rots_out: Dict[str, np.ndarray] = {}
    for m in present:
        xm_w, nm, inv_cov = reg_inv_cache[m]
        # W_m = G^T X_m (X_m^T X_m + reg * n_m * I)^{-1} = (G^T X_m / n_m) @ inv_cov
        w_m = ((g_mat.T @ xm_w) / nm) @ inv_cov
        rots_out[m] = w_m.astype(np.float32)
    return rots_out, float(time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Converged PyTorch Aligners (Cosine LR, Best-Val Checkpointing, 40-Class Dedup!)
# ---------------------------------------------------------------------------

def _stiefel_qr_torch(raw: "torch.Tensor") -> "torch.Tensor":
    import torch

    d, dm = raw.shape
    if d >= dm:
        q, r = torch.linalg.qr(raw, mode="reduced")
        signs = torch.where(torch.diagonal(r) >= 0.0, 1.0, -1.0)
        return q * signs[None, :]
    q, r = torch.linalg.qr(raw.T, mode="reduced")
    signs = torch.where(torch.diagonal(r) >= 0.0, 1.0, -1.0)
    return (q * signs[None, :]).T


def _l2_norm_torch(x: "torch.Tensor", eps: float = 1e-8) -> "torch.Tensor":
    import torch

    return x / torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps * eps)


def _uniform_quantiles_np(n: int, d: int) -> "np.ndarray":
    import numpy as np
    from scipy.special import betaincinv

    q = (np.arange(1, n + 1, dtype=np.float64) - 0.5) / float(n)
    a = 0.5 * (d - 1)
    return (2.0 * betaincinv(a, a, q) - 1.0).astype(np.float32)


def _masked_infonce_torch(zi: "torch.Tensor", zj: "torch.Tensor", w: "torch.Tensor", scale: "torch.Tensor") -> "torch.Tensor":
    import torch

    valid = w > 0.5
    cnt = valid.float().sum()
    if cnt < 2.0:
        return zi.new_tensor(0.0)
    logits = scale * (zi @ zj.T)
    mask_col = valid[None, :]
    l_ij = logits.masked_fill(~mask_col, -1e9)
    l_ji = logits.T.masked_fill(~mask_col, -1e9)
    lp_ij = torch.log_softmax(l_ij, dim=-1)
    lp_ji = torch.log_softmax(l_ji, dim=-1)
    wf = valid.float()
    return -0.5 * (torch.sum(wf * torch.diagonal(lp_ij)) + torch.sum(wf * torch.diagonal(lp_ji))) / cnt


def _class_dedup_infonce_torch(
    z_s: "torch.Tensor",
    y_b: "torch.Tensor",
    z_proto: "torch.Tensor",
    w_s: "torch.Tensor",
    scale: "torch.Tensor",
) -> "torch.Tensor":
    """Deduplicated 40-class prototype contrastive loss (eliminates in-batch duplicate text false negatives!).

    Computes exact symmetric loss:
      - s -> text : cross-entropy over the 40 unique class prototypes
      - text -> s : multi-positive supervised InfoNCE over batch samples belonging to each present class
    """
    import torch
    import torch.nn.functional as F

    valid = w_s > 0.5
    if valid.float().sum() < 2.0:
        return z_s.new_tensor(0.0)
    zv = z_s[valid]
    yv = y_b[valid]
    logits = scale * (zv @ z_proto.T)  # (Bv, C)
    loss_s2t = F.cross_entropy(logits, yv)
    # Multi-positive class-to-sensory over classes present in batch
    log_p_t2s = torch.log_softmax(logits.T, dim=-1)  # (C, Bv)
    pos_mask = (yv[None, :] == torch.arange(z_proto.shape[0], device=z_s.device)[:, None]).float()  # (C, Bv)
    cls_counts = pos_mask.sum(dim=1)
    has_cls = cls_counts > 0.5
    if has_cls.any():
        per_cls = -(pos_mask * log_p_t2s).sum(dim=1) / torch.clamp(cls_counts, min=1.0)
        loss_t2s = per_cls[has_cls].mean()
    else:
        loss_t2s = loss_s2t
    return 0.5 * (loss_s2t + loss_t2s)


def _gram_4way_volume_loss_torch(
    z_list: List["torch.Tensor"],
    m_list: List["torch.Tensor"],
    scale: "torch.Tensor",
    y_b: Optional["torch.Tensor"] = None,
    z_proto: Optional["torch.Tensor"] = None,
    text_idx: Optional[int] = None,
) -> "torch.Tensor":
    """Exact Gramian parallelotope volume InfoNCE (deduplicated against 40 unique text prototypes on ModelNet40!)."""
    import torch
    import torch.nn.functional as F

    b = z_list[0].shape[0]
    device = z_list[0].device

    if y_b is not None and z_proto is not None and text_idx is not None:
        # ModelNet40 deduplicated GRAM:
        # 1) Sensory-only volume alignment (all active sensory modalities)
        sens_idx = [i for i in range(len(z_list)) if i != text_idx]
        loss_parts = []
        if len(sens_idx) >= 2:
            zs = torch.stack([z_list[i] for i in sens_idx], dim=1)  # (B, Ms, d)
            ms = torch.stack([m_list[i] for i in sens_idx], dim=1)  # (B, Ms)
            m_s = len(sens_idx)
            eye_s = torch.eye(m_s, device=device)
            z0, zr = zs[:, 0, :], zs[:, 1:, :]
            a0, ar = ms[:, 0], ms[:, 1:]
            c0 = torch.einsum("id,jkd->ijk", z0, zr) * (a0[:, None, None] * ar[None, :, :])
            gr = torch.einsum("jkd,jld->jkl", zr, zr) * (ar[:, :, None] * ar[:, None, :])
            eye_r = torch.eye(m_s - 1, device=device)
            gr = gr * (1.0 - eye_r[None]) + eye_r[None]
            g_mat = eye_s.expand(b, b, m_s, m_s).clone()
            g_mat[:, :, 0, 1:] = c0
            g_mat[:, :, 1:, 0] = c0
            g_mat[:, :, 1:, 1:] = gr[None].expand(b, b, m_s - 1, m_s - 1)
            _, ld = torch.linalg.slogdet(g_mat + 1e-4 * eye_s)
            vol = torch.exp(0.5 * torch.clamp(ld, -20.0, 20.0))
            valid = (a0 > 0.5) & (ar.sum(dim=1) >= 1.0)
            if valid.float().sum() >= 2.0:
                logits = -scale * vol
                l_ij = logits.masked_fill(~valid[None, :], -1e9)
                l_ji = logits.T.masked_fill(~valid[None, :], -1e9)
                wf = valid.float()
                loss_parts.append(-0.5 * (torch.sum(wf * torch.diagonal(torch.log_softmax(l_ij, -1))) + torch.sum(wf * torch.diagonal(torch.log_softmax(l_ji, -1)))) / wf.sum())
        # 2) Deduplicated sensory-tuple vs 40 unique class text prototypes via exact Gramian volume!
        mt = m_list[text_idx]
        if mt.sum() >= 2.0 and len(sens_idx) >= 1:
            zs = torch.stack([z_list[i] for i in sens_idx], dim=1)  # (B, Ms, d)
            ms = torch.stack([m_list[i] for i in sens_idx], dim=1)  # (B, Ms)
            valid = (mt > 0.5) & (ms.sum(dim=1) >= 1.0)
            if valid.float().sum() >= 2.0:
                zv, mv, yv = zs[valid], ms[valid], y_b[valid]
                bv, ms_n = zv.shape[0], zv.shape[1]
                c_num = z_proto.shape[0]
                m_all = ms_n + 1
                eye_a = torch.eye(m_all, device=device)
                gs = torch.einsum("ikd,ild->ikl", zv, zv) * (mv[:, :, None] * mv[:, None, :])
                eye_ms = torch.eye(ms_n, device=device)
                gs = gs * (1.0 - eye_ms[None]) + eye_ms[None]
                ct = torch.einsum("ikd,cd->ick", zv, z_proto) * mv[:, None, :]  # (Bv, C, Ms)
                g_t = eye_a.expand(bv, c_num, m_all, m_all).clone()
                g_t[:, :, :ms_n, :ms_n] = gs[:, None].expand(bv, c_num, ms_n, ms_n)
                g_t[:, :, :ms_n, ms_n] = ct
                g_t[:, :, ms_n, :ms_n] = ct
                _, ld = torch.linalg.slogdet(g_t + 1e-4 * eye_a)
                vol_c = torch.exp(0.5 * torch.clamp(ld, -20.0, 20.0))  # (Bv, C)
                loss_parts.append(F.cross_entropy(-scale * vol_c, yv))
        return sum(loss_parts) / float(max(len(loss_parts), 1)) if loss_parts else z_list[0].new_tensor(0.0)

    # Standard instance-level GRAM (Flickr8k)
    m_num = len(z_list)
    eye_m = torch.eye(m_num, device=device)
    z_all = torch.stack(z_list, dim=1)
    a_all = torch.stack(m_list, dim=1)
    z0, zr = z_all[:, 0, :], z_all[:, 1:, :]
    a0, ar = a_all[:, 0], a_all[:, 1:]
    c0 = torch.einsum("id,jkd->ijk", z0, zr) * (a0[:, None, None] * ar[None, :, :])
    gr = torch.einsum("jkd,jld->jkl", zr, zr) * (ar[:, :, None] * ar[:, None, :])
    eye_r = torch.eye(m_num - 1, device=device)
    gr = gr * (1.0 - eye_r[None]) + eye_r[None]
    g_mat = eye_m.expand(b, b, m_num, m_num).clone()
    g_mat[:, :, 0, 1:] = c0
    g_mat[:, :, 1:, 0] = c0
    g_mat[:, :, 1:, 1:] = gr[None].expand(b, b, m_num - 1, m_num - 1)
    _, ld = torch.linalg.slogdet(g_mat + 1e-4 * eye_m)
    vol = torch.exp(0.5 * torch.clamp(ld, -20.0, 20.0))
    valid = (a0 > 0.5) & (ar.sum(dim=1) >= 1.0)
    if valid.float().sum() < 2.0:
        return z0.new_tensor(0.0)
    logits = -scale * vol
    l_ij = logits.masked_fill(~valid[None, :], -1e9)
    l_ji = logits.T.masked_fill(~valid[None, :], -1e9)
    wf = valid.float()
    return -0.5 * (torch.sum(wf * torch.diagonal(torch.log_softmax(l_ij, -1))) + torch.sum(wf * torch.diagonal(torch.log_softmax(l_ji, -1)))) / wf.sum()


def _quick_val_score(
    rots: Mapping[str, "np.ndarray"],
    val_x: Mapping[str, "np.ndarray"],
    is_mn40: bool,
    val_y: Optional["np.ndarray"],
    proto_c: Optional["np.ndarray"],
    use_abs: bool = False,
) -> float:
    import numpy as np

    mods = list(rots.keys())
    zv = {m: l2_normalize_np(val_x[m] @ rots[m].T).astype(np.float32) for m in mods if m in val_x}
    if is_mn40 and "text" in rots and proto_c is not None and val_y is not None:
        zp = l2_normalize_np(proto_c @ rots["text"].T).astype(np.float32)
        sens = [m for m in mods if m != "text" and m in zv]
        if sens:
            return float(np.mean([class_zeroshot_metrics(zv[m], val_y, zp, ks=(1,), use_abs_sim=use_abs)["Top@1"] for m in sens]))
    inst = [m for m in mods if m in zv]
    r1s = [instance_retrieval_metrics(zv[a], zv[b], ks=(1,), use_abs_sim=use_abs)["R@1"] for a in inst for b in inst if a != b]
    return float(np.mean(r1s)) if r1s else 0.0


def _fit_learned_torch(
    method: str,
    dims: Mapping[str, int],
    fit_x: Mapping[str, "np.ndarray"],
    val_x: Optional[Mapping[str, "np.ndarray"]],
    sphere_dim: int,
    device: "torch.device",
    is_mn40: bool,
    fit_y: Optional["np.ndarray"] = None,
    val_y: Optional["np.ndarray"] = None,
    proto_c: Optional["np.ndarray"] = None,
    active_mask: Optional[Mapping[str, "np.ndarray"]] = None,
    frozen_rots: Optional[Mapping[str, "np.ndarray"]] = None,
    init_rots: Optional[Mapping[str, "np.ndarray"]] = None,
    lam: float = 0.0,
    soft_ortho_w: float = 0.5,
    steps: int = 1500,
    lr: float = 1e-2,
    batch_size: int = 128,
    seed: int = 0,
) -> Tuple[Dict[str, "np.ndarray"], float, float]:
    """Unified converged PyTorch trainer with cosine LR decay, best-val checkpointing,
    and deduplicated 40-class prototype contrastive loss on ModelNet40.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    present = tuple(m for m in dims if m in fit_x)
    frozen = set(frozen_rots.keys()) if frozen_rots else set()
    trainable = tuple(m for m in present if m not in frozen)
    n_total = len(fit_x[present[0]])
    bs = min(int(batch_size), n_total)

    x_t = {m: torch.as_tensor(fit_x[m], dtype=torch.float32, device=device) for m in present}
    m_t = {
        m: torch.as_tensor(active_mask[m], dtype=torch.float32, device=device)
        if (active_mask and m in active_mask)
        else torch.ones(n_total, dtype=torch.float32, device=device)
        for m in present
    }
    y_t = torch.as_tensor(fit_y, dtype=torch.long, device=device) if (is_mn40 and fit_y is not None) else None
    p_t = torch.as_tensor(proto_c, dtype=torch.float32, device=device) if (is_mn40 and proto_c is not None) else None

    use_qr = method in ("OrthoSphere-QR", "OrthoSphere-Wide-QR", "OrthoSphere-Wide-InfoNCE")
    use_wd = 0.0 if use_qr else 1e-4

    params: Dict[str, torch.nn.Parameter] = {}
    for m in trainable:
        if init_rots is not None and m in init_rots:
            w0 = np.asarray(init_rots[m], dtype=np.float32)
        else:
            w0 = _init_stiefel_np(rng, sphere_dim, dims[m])
        params[m] = torch.nn.Parameter(torch.as_tensor(w0, dtype=torch.float32, device=device))
    f_t = {m: torch.as_tensor(frozen_rots[m], dtype=torch.float32, device=device) for m in present if m in frozen}

    needs_scale = method in ("OrthoSphere-Wide-InfoNCE", "Soft-Ortho+InfoNCE", "CLIP-Shared", "CentroBind", "Symile", "GRAM")
    log_scale = torch.nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32, device=device)) if needs_scale else None

    opt_params = list(params.values()) + ([log_scale] if log_scale is not None else [])
    opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=use_wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    q_target = torch.as_tensor(_uniform_quantiles_np(bs, sphere_dim), dtype=torch.float32, device=device) if lam > 0.0 else None
    pairs = [(present[i], present[j]) for i in range(len(present)) for j in range(i + 1, len(present))]
    max_ls = math.log(100.0)
    use_dedup_text = bool(is_mn40 and ("text" in present) and (y_t is not None) and (p_t is not None))
    text_idx = present.index("text") if "text" in present else None

    def _current_rots_np() -> Dict[str, np.ndarray]:
        out = {}
        with torch.no_grad():
            for m in present:
                rm = _stiefel_qr_torch(params[m]) if (m in trainable and use_qr) else (params[m] if m in trainable else f_t[m])
                out[m] = rm.detach().cpu().numpy().astype(np.float32)
        return out

    best_val = -1.0
    best_rots: Optional[Dict[str, np.ndarray]] = None
    eval_every = max(150, steps // 10)

    for step in range(1, steps + 1):
        idx = torch.randint(0, n_total, (bs,), device=device)
        opt.zero_grad(set_to_none=True)

        rots_cur = {}
        zs = {}
        bm = {m: m_t[m][idx] for m in present}
        for m in present:
            rm = _stiefel_qr_torch(params[m]) if (m in trainable and use_qr) else (params[m] if m in trainable else f_t[m])
            rots_cur[m] = rm
            zs[m] = _l2_norm_torch(x_t[m][idx] @ rm.T)

        z_proto = _l2_norm_torch(p_t @ rots_cur["text"].T) if use_dedup_text else None
        yb = y_t[idx] if use_dedup_text else None
        scale = torch.exp(torch.clamp(log_scale, -2.0, max_ls)) if log_scale is not None else None

        if method in ("OrthoSphere-QR", "OrthoSphere-Wide-QR"):
            # O(M) centroid invariance + optional SUSReg
            z_sum = sum(bm[m][:, None] * zs[m] for m in present)
            a_sum = sum(bm[m] for m in present)
            valid = (a_sum >= 2.0).float()
            cent = _l2_norm_torch(z_sum)
            l_inv = 0.0
            cnt_terms = 0.0
            for m in present:
                w = bm[m] * valid
                l_inv = l_inv + torch.sum(w * (1.0 - torch.sum(zs[m] * cent, dim=-1)))
                cnt_terms = cnt_terms + torch.sum(w)
            l_inv = l_inv / torch.clamp(cnt_terms, min=1.0)
            if lam > 0.0 and q_target is not None:
                dirs = _l2_norm_torch(torch.randn(sphere_dim, 64, device=device).T).T
                if not frozen:
                    proj, _ = torch.sort(cent @ dirs, dim=0)
                    l_unif = float(sphere_dim) * torch.mean((proj - q_target[:, None]) ** 2)
                else:
                    lu = 0.0
                    for m in trainable:
                        proj, _ = torch.sort(zs[m] @ dirs, dim=0)
                        lu = lu + float(sphere_dim) * torch.mean((proj - q_target[:, None]) ** 2)
                    l_unif = lu / float(max(len(trainable), 1))
                loss = (1.0 - lam) * l_inv + lam * l_unif
            else:
                loss = l_inv

        elif method in ("OrthoSphere-Wide-InfoNCE", "Soft-Ortho+InfoNCE", "CLIP-Shared"):
            loss_p = zs[present[0]].new_tensor(0.0)
            for mi, mj in pairs:
                if use_dedup_text and (mi == "text" or mj == "text"):
                    sm = mj if mi == "text" else mi
                    loss_p = loss_p + _class_dedup_infonce_torch(zs[sm], yb, z_proto, bm[sm] * bm["text"], scale)
                else:
                    loss_p = loss_p + _masked_infonce_torch(zs[mi], zs[mj], bm[mi] * bm[mj], scale)
            loss = loss_p / float(max(len(pairs), 1))
            if method == "Soft-Ortho+InfoNCE":
                reg_o = zs[present[0]].new_tensor(0.0)
                for m in trainable:
                    rm = rots_cur[m]
                    if rm.shape[0] >= rm.shape[1]:
                        g = rm.T @ rm - torch.eye(rm.shape[1], device=device)
                    else:
                        g = rm @ rm.T - torch.eye(rm.shape[0], device=device)
                    reg_o = reg_o + torch.mean(g * g)
                loss = loss + soft_ortho_w * (reg_o / float(max(len(trainable), 1)))

        elif method == "CentroBind":
            z_sum = sum(bm[m][:, None] * zs[m] for m in present)
            a_sum = sum(bm[m] for m in present)
            loss_c = zs[present[0]].new_tensor(0.0)
            for m in present:
                if use_dedup_text and m == "text":
                    # Sensory-only LOO centroid vs 40 unique class prototypes (deduplicated!)
                    sens_sum = z_sum - bm["text"][:, None] * zs["text"]
                    sens_cnt = a_sum - bm["text"]
                    w_ok = (bm["text"] > 0.5) & (sens_cnt >= 1.0)
                    loss_c = loss_c + _class_dedup_infonce_torch(_l2_norm_torch(sens_sum), yb, z_proto, w_ok.float(), scale)
                else:
                    loo = _l2_norm_torch(z_sum - bm[m][:, None] * zs[m])
                    valid = ((bm[m] > 0.5) & ((a_sum - bm[m]) >= 1.0)).float()
                    loss_c = loss_c + _masked_infonce_torch(zs[m], loo, valid, scale)
            loss = loss_c / float(len(present))

        elif method == "Symile":
            # Multi-way MIP loss (with 40-class deduplication on ModelNet40 text)
            sens = [m for m in present if m != "text"] if use_dedup_text else list(present)
            loss_s = zs[present[0]].new_tensor(0.0)
            cnt_s = 0
            # Sensory-only MIP
            if len(sens) >= 2:
                for i_a, anchor in enumerate(sens):
                    others = [m for m in sens if m != anchor]
                    prod = torch.ones_like(zs[anchor])
                    a_ok = bm[anchor] > 0.5
                    for o in others:
                        prod = prod * torch.where(bm[o][:, None] > 0.5, zs[o], torch.ones_like(zs[o]))
                    has_o = sum((bm[o] > 0.5).float() for o in others) >= 1.0
                    valid = a_ok & has_o
                    if valid.float().sum() >= 2.0:
                        logits = scale * (zs[anchor] @ prod.T) / math.sqrt(float(sphere_dim))
                        l_ij = logits.masked_fill(~valid[None, :], -1e9)
                        wf = valid.float()
                        loss_s = loss_s + (-torch.sum(wf * torch.diagonal(torch.log_softmax(l_ij, -1))) / wf.sum())
                        cnt_s += 1
            if use_dedup_text:
                # Sensory product vs 40 unique class prototypes
                prod = torch.ones_like(zs["text"])
                for o in sens:
                    prod = prod * torch.where(bm[o][:, None] > 0.5, zs[o], torch.ones_like(zs[o]))
                valid = (bm["text"] > 0.5) & (sum((bm[o] > 0.5).float() for o in sens) >= 1.0)
                if valid.float().sum() >= 2.0:
                    logits = scale * (prod[valid] @ z_proto.T) / math.sqrt(float(sphere_dim))
                    loss_s = loss_s + F.cross_entropy(logits, yb[valid])
                    cnt_s += 1
            loss = loss_s / float(max(cnt_s, 1))

        elif method == "GRAM":
            loss = _gram_4way_volume_loss_torch(
                [zs[m] for m in present],
                [bm[m] for m in present],
                scale,
                y_b=yb if use_dedup_text else None,
                z_proto=z_proto if use_dedup_text else None,
                text_idx=text_idx if use_dedup_text else None,
            )
        else:
            raise ValueError(f"Unknown method {method!r}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, 5.0)
        opt.step()
        sched.step()

        if val_x is not None and (step % eval_every == 0 or step == steps):
            cur = _current_rots_np()
            vsc = _quick_val_score(cur, val_x, is_mn40, val_y, proto_c, use_abs=(method == "GRAM"))
            if vsc >= best_val:
                best_val = vsc
                best_rots = cur

    final_rots = best_rots if best_rots is not None else _current_rots_np()
    return final_rots, float(time.perf_counter() - t0), float(best_val)


# ---------------------------------------------------------------------------
# Evaluation & Paired Statistical Significance Helpers
# ---------------------------------------------------------------------------

def _within_sense_downstream_mn40(z_tr, y_tr, z_te, y_te):
    import numpy as np

    n_cls = 40
    y_oh = np.zeros((len(y_tr), n_cls), dtype=np.float64)
    y_oh[np.arange(len(y_tr)), y_tr] = 1.0
    out = {}
    nn1s, lps = [], []
    for m in ("rgb", "depth", "pointcloud"):
        tr = l2_normalize_np(z_tr[m])
        te = l2_normalize_np(z_te[m])
        acc_1nn = float(np.mean(y_tr[np.argmax(te @ tr.T, axis=1)] == y_te))
        d = tr.shape[1]
        w = np.linalg.solve(tr.T @ tr + 1.0 * np.eye(d), tr.T @ y_oh)
        acc_lp = float(np.mean(np.argmax(te @ w, axis=1) == y_te))
        out[f"ws_{m}_1nn"] = acc_1nn
        out[f"ws_{m}_linprobe"] = acc_lp
        nn1s.append(acc_1nn)
        lps.append(acc_lp)
    out["ws_mean_1nn"] = float(np.mean(nn1s))
    out["ws_mean_linprobe"] = float(np.mean(lps))
    return out


def _within_sense_sem5_flickr(raw_text_te, z_te, k: int = 5):
    import numpy as np

    txt = l2_normalize_np(raw_text_te)
    st = txt @ txt.T
    np.fill_diagonal(st, -np.inf)
    oracle = np.argsort(-st, axis=1)[:, :k]
    out = {}
    vals = []
    for m in ("image", "audio"):
        zm = l2_normalize_np(z_te[m])
        sm = zm @ zm.T
        np.fill_diagonal(sm, -np.inf)
        pred = np.argsort(-sm, axis=1)[:, :k]
        rec = float(np.mean([len(set(oracle[i].tolist()) & set(pred[i].tolist())) / float(k) for i in range(len(zm))]))
        out[f"ws_{m}_sem_knn{k}"] = rec
        vals.append(rec)
    out[f"ws_mean_sem_knn{k}"] = float(np.mean(vals))
    return out


def _gram_4way_zs_np(z_te, z_proto, y_te):
    import numpy as np

    r, d, p, t = l2_normalize_np(z_te["rgb"]), l2_normalize_np(z_te["depth"]), l2_normalize_np(z_te["pointcloud"]), l2_normalize_np(z_proto)
    n, c = len(y_te), len(t)
    g = np.zeros((n, c, 4, 4), dtype=np.float64)
    for k in range(4):
        g[:, :, k, k] = 1.0 + 1e-6
    g[:, :, 0, 1] = g[:, :, 1, 0] = np.sum(r * d, axis=1)[:, None]
    g[:, :, 0, 2] = g[:, :, 2, 0] = np.sum(r * p, axis=1)[:, None]
    g[:, :, 1, 2] = g[:, :, 2, 1] = np.sum(d * p, axis=1)[:, None]
    g[:, :, 0, 3] = g[:, :, 3, 0] = r @ t.T
    g[:, :, 1, 3] = g[:, :, 3, 1] = d @ t.T
    g[:, :, 2, 3] = g[:, :, 3, 2] = p @ t.T
    dets = np.linalg.det(g)
    return float(np.mean(np.argmin(dets, axis=1) == y_te))


def _eval_full(ds: Dict[str, Any], rots: Mapping[str, "np.ndarray"], seed: int, use_abs: bool = False, do_downstream: bool = True) -> Dict[str, float]:
    import numpy as np

    mods = list(rots.keys())
    z_te = {m: l2_normalize_np(ds["test_c"][m] @ rots[m].T).astype(np.float32) for m in mods}
    inst = [m for m in mods if not (ds["is_mn40"] and m == "text")]
    out: Dict[str, float] = {}
    r1s, r5s = [], []
    for a in inst:
        for b in inst:
            if a == b:
                continue
            mr = instance_retrieval_metrics(z_te[a], z_te[b], ks=(1, 5), use_abs_sim=use_abs)
            out[f"{a}->{b}_R@1"] = mr["R@1"]
            out[f"{a}->{b}_R@5"] = mr["R@5"]
            r1s.append(mr["R@1"])
            r5s.append(mr["R@5"])
    out["mean_R@1"] = float(np.mean(r1s))
    out["mean_R@5"] = float(np.mean(r5s))

    if ds["is_mn40"] and "text" in rots:
        zp = l2_normalize_np(ds["class_text_proto_c"] @ rots["text"].T).astype(np.float32)
        t1s = []
        for a in inst:
            cr = class_zeroshot_metrics(z_te[a], ds["test_labels"], zp, ks=(1, 5), use_abs_sim=use_abs)
            out[f"{a}->text_Top@1"] = cr["Top@1"]
            out[f"{a}->text_Top@5"] = cr["Top@5"]
            t1s.append(cr["Top@1"])
        out["mean_zs_Top@1"] = float(np.mean(t1s))
        if use_abs and all(m in z_te for m in ("rgb", "depth", "pointcloud")):
            out["gram_4way_vol_Top@1"] = _gram_4way_zs_np(z_te, zp, ds["test_labels"])

    knns = [intra_modal_geometry_preservation(ds["test_c"][m], z_te[m], k=10, max_pairs=600, seed=seed)["knn10_recall"] for m in inst]
    out["mean_intra_knn10"] = float(np.mean(knns))
    out["ortho_err"] = float(np.mean([orthogonality_error(rots[m]) for m in mods]))

    if do_downstream:
        if ds["is_mn40"]:
            z_tr = {m: l2_normalize_np(ds["train_c"][m] @ rots[m].T).astype(np.float32) for m in inst}
            out.update(_within_sense_downstream_mn40(z_tr, ds["train_labels"], z_te, ds["test_labels"]))
        else:
            out.update(_within_sense_sem5_flickr(ds["test_c"]["text"], z_te, k=5))
    return out


def _compute_paired_ties(per_seed_dict: Mapping[str, List[Dict[str, float]]], key: str) -> Dict[str, Dict[str, Any]]:
    """Paired two-sided t-test of every method against the highest-mean method for metric `key`."""
    import numpy as np
    from scipy.stats import ttest_rel

    means = {m: float(np.mean([r[key] for r in runs if key in r])) for m, runs in per_seed_dict.items() if any(key in r for r in runs)}
    if not means:
        return {}
    best_m = max(means, key=means.get)
    best_vals = np.array([r[key] for r in per_seed_dict[best_m]], dtype=np.float64)
    out = {}
    for m, runs in per_seed_dict.items():
        if not any(key in r for r in runs):
            continue
        vals = np.array([r[key] for r in runs], dtype=np.float64)
        if m == best_m or np.allclose(vals, best_vals):
            out[m] = {"best_method": best_m, "diff_vs_best": 0.0, "p_value": 1.0, "statistically_tied_p05": True}
        else:
            res = ttest_rel(best_vals, vals)
            pval = float(res.pvalue) if not math.isnan(float(res.pvalue)) else 1.0
            out[m] = {
                "best_method": best_m,
                "diff_vs_best": float(np.mean(vals - best_vals)),
                "p_value": pval,
                "statistically_tied_p05": bool(pval >= 0.05),
            }
    return out


# ---------------------------------------------------------------------------
# Full Benchmark Runner for One Dataset (Val Selection + 5-Seed Converged Eval)
# ---------------------------------------------------------------------------

def run_v7_dataset(ds: Dict[str, Any], device: "torch.device", args: argparse.Namespace) -> Dict[str, Any]:
    import numpy as np

    sname = "modelnet40_full" if ds["is_mn40"] else "flickr8k_large"
    dims = ds["dims"]
    mods = ds["modalities"]
    full_d = max(dims.values())
    fit_idx, val_idx = ds["fit_idx"], ds["val_idx"]
    fit_x = {m: ds["train_c"][m][fit_idx] for m in mods}
    val_x = {m: ds["train_c"][m][val_idx] for m in mods}
    fit_y = ds["train_labels"][fit_idx] if ds["is_mn40"] else None
    val_y = ds["train_labels"][val_idx] if ds["is_mn40"] else None

    # Raw frozen downstream baseline
    if ds["is_mn40"]:
        raw_ds = _within_sense_downstream_mn40(ds["train_c"], ds["train_labels"], ds["test_c"], ds["test_labels"])
    else:
        raw_ds = _within_sense_sem5_flickr(ds["test_c"]["text"], ds["test_c"], k=5)

    print(f"\n================ v7 Converged Suite: {sname} (full_d={full_d}, n_fit={len(fit_idx)}, n_val={len(val_idx)}) ================", flush=True)

    # 1) Validation-only selection of SINGLE fixed (d*, lam*) for Wide Stiefel (zero test-set peeking!)
    cand_ds = [128, 256, 384] if ds["is_mn40"] else [128, 256, 384, 512]
    val_wide_grid = {}
    best_d_qr, best_lam_qr, best_v_qr = 256, 0.0, -1.0
    for dc in cand_ds:
        for lam_c in (0.0, 0.35):
            _, _, vsc = _fit_learned_torch(
                "OrthoSphere-Wide-QR", dims, fit_x, val_x, dc, device, ds["is_mn40"],
                fit_y=fit_y, val_y=val_y, proto_c=ds["class_text_proto_c"],
                lam=lam_c, steps=args.val_tune_steps, lr=2e-2, batch_size=args.batch_size, seed=0,
            )
            val_wide_grid[f"WideQR_d{dc}_lam{lam_c}"] = vsc
            if vsc > best_v_qr:
                best_v_qr, best_d_qr, best_lam_qr = vsc, dc, lam_c

    # Also check Wide-InfoNCE on val across cand_ds to verify d*
    best_d_nce, best_v_nce = best_d_qr, -1.0
    for dc in cand_ds:
        _, _, vsc = _fit_learned_torch(
            "OrthoSphere-Wide-InfoNCE", dims, fit_x, val_x, dc, device, ds["is_mn40"],
            fit_y=fit_y, val_y=val_y, proto_c=ds["class_text_proto_c"],
            steps=args.val_tune_steps, lr=2e-2, batch_size=args.batch_size, seed=0,
        )
        val_wide_grid[f"WideInfoNCE_d{dc}"] = vsc
        if vsc > best_v_nce:
            best_v_nce, best_d_nce = vsc, dc

    # Pick ONE single shared d* per benchmark (using validation-selected Wide-QR d* on Flickr8k,
    # or Wide-InfoNCE / Wide-QR consensus on ModelNet40 — strictly from val!)
    d_star = best_d_qr if not ds["is_mn40"] else best_d_nce
    lam_star = best_lam_qr
    print(f"  [VAL-SELECTED SINGLE CONFIG] d*={d_star}, lam*={lam_star} (grid={ {k: round(v, 4) for k, v in val_wide_grid.items()} })", flush=True)

    # 2) Validation-only LR sweep lr in {1e-3, 3e-3, 1e-2, 3e-2} for EVERY learned method!
    lrs = [1e-3, 3e-3, 1e-2, 3e-2]
    learned_specs = [
        ("OrthoSphere-QR (Full)", "OrthoSphere-QR", full_d, 0.0),
        (f"OrthoSphere-Wide-QR (d={d_star})", "OrthoSphere-Wide-QR", d_star, lam_star),
        (f"OrthoSphere-Wide-InfoNCE (d={d_star})", "OrthoSphere-Wide-InfoNCE", d_star, 0.0),
        (f"Soft-Ortho+InfoNCE (d={d_star})", "Soft-Ortho+InfoNCE", d_star, 0.0),
        (f"CLIP-Shared (d={d_star})", "CLIP-Shared", d_star, 0.0),
        (f"CentroBind (d={d_star})", "CentroBind", d_star, 0.0),
        (f"Symile (d={d_star})", "Symile", d_star, 0.0),
        (f"GRAM (d={d_star})", "GRAM", d_star, 0.0),
    ]
    selected_lrs: Dict[str, Dict[str, Any]] = {}
    for label, mtype, dm_use, lm_use in learned_specs:
        best_lr, best_v = 1e-2, -1.0
        lr_scores = {}
        for lr_c in lrs:
            _, _, vsc = _fit_learned_torch(
                mtype, dims, fit_x, val_x, dm_use, device, ds["is_mn40"],
                fit_y=fit_y, val_y=val_y, proto_c=ds["class_text_proto_c"],
                lam=lm_use, steps=args.val_tune_steps, lr=lr_c, batch_size=args.batch_size, seed=0,
            )
            lr_scores[str(lr_c)] = vsc
            if vsc > best_v:
                best_v, best_lr = vsc, lr_c
        selected_lrs[label] = {"best_lr": best_lr, "best_val_score": best_v, "grid": lr_scores}
        print(f"  [VAL-LR] {label:38s} -> lr={best_lr:.0e} (val={best_v:.4f})", flush=True)

    # Indirect bridge & hot-plug definitions on fit_x (train-fit 90%)
    n_fit = len(fit_idx)
    half = n_fit // 2
    if not ds["is_mn40"]:
        bridge_mask = {
            "image": np.concatenate([np.ones(half), np.zeros(n_fit - half)]).astype(np.float32),
            "audio": np.concatenate([np.zeros(half), np.ones(n_fit - half)]).astype(np.float32),
            "text": np.ones(n_fit, dtype=np.float32),
        }
        base_mods, new_mod, s2_keys = ["image", "text"], "audio", ["audio", "text"]
        exist_pairs, new_pairs = [("image", "text"), ("text", "image")], [("audio", "text"), ("audio", "image"), ("image", "audio")]
    else:
        bridge_mask = {
            "rgb": np.concatenate([np.ones(half), np.zeros(n_fit - half)]).astype(np.float32),
            "depth": np.ones(n_fit, dtype=np.float32),
            "pointcloud": np.concatenate([np.zeros(half), np.ones(n_fit - half)]).astype(np.float32),
            "text": np.concatenate([np.ones(half), np.zeros(n_fit - half)]).astype(np.float32),
        }
        base_mods, new_mod, s2_keys = ["rgb", "depth", "text"], "pointcloud", ["rgb", "depth", "pointcloud"]
        exist_pairs, new_pairs = [("rgb", "depth"), ("depth", "rgb")], [("pointcloud", "rgb"), ("pointcloud", "depth")]

    all_methods: List[Tuple[str, str, int, float]] = [
        ("OrthoSphere-QR (Full)", "OrthoSphere-QR", full_d, 0.0),
        (f"OrthoSphere-Wide-QR (d={d_star})", "OrthoSphere-Wide-QR", d_star, lam_star),
        (f"OrthoSphere-Wide-InfoNCE (d={d_star})", "OrthoSphere-Wide-InfoNCE", d_star, 0.0),
        (f"Soft-Ortho+InfoNCE (d={d_star})", "Soft-Ortho+InfoNCE", d_star, 0.0),
        ("GPA (Full)", "GPA", full_d, 0.0),
        (f"Wide GPA (d={d_star})", "GPA", d_star, 0.0),
        ("MAXVAR-GCCA (Full)", "MAXVAR-GCCA", full_d, 0.0),
        (f"MAXVAR-GCCA (d={d_star})", "MAXVAR-GCCA", d_star, 0.0),
        (f"CLIP-Shared (d={d_star})", "CLIP-Shared", d_star, 0.0),
        (f"CentroBind (d={d_star})", "CentroBind", d_star, 0.0),
        (f"Symile (d={d_star})", "Symile", d_star, 0.0),
        (f"GRAM (d={d_star})", "GRAM", d_star, 0.0),
    ]

    full_ps, br_ps, hp_frz_ps, hp_ft_ps = {}, {}, {}, {}

    def _run_fit(label, mtype, dm_use, lm_use, sub_dims, sub_x, sub_val, sub_mask, frz_rots, init_r, stp, s_id):
        if mtype == "GPA":
            r, t = _fit_gpa_np(sub_dims, sub_x, dm_use, active_mask=sub_mask, frozen_rots=frz_rots, seed=s_id)
            return r, t
        if mtype == "MAXVAR-GCCA":
            r, t = _fit_maxvar_gcca_np(sub_dims, sub_x, dm_use, active_mask=sub_mask, frozen_rots=frz_rots, reg=1e-2)
            return r, t
        lr_u = selected_lrs[label]["best_lr"]
        r, t, _ = _fit_learned_torch(
            mtype, sub_dims, sub_x, sub_val, dm_use, device, ds["is_mn40"],
            fit_y=fit_y, val_y=val_y, proto_c=ds["class_text_proto_c"],
            active_mask=sub_mask, frozen_rots=frz_rots, init_rots=init_r,
            lam=lm_use, steps=stp, lr=lr_u, batch_size=args.batch_size, seed=s_id,
        )
        return r, t

    for label, mtype, dm_use, lm_use in all_methods:
        use_abs = (mtype == "GRAM")
        f_runs, b_runs, h_frz_runs, h_ft_runs = [], [], [], []
        for s in args.seeds:
            # A) Full alignment (1,500 steps converged!)
            rf, tf = _run_fit(label, mtype, dm_use, lm_use, dims, fit_x, val_x, None, None, None, args.steps, s)
            ef = _eval_full(ds, rf, seed=s, use_abs=use_abs, do_downstream=True)
            ef["train_wall_sec"] = tf
            f_runs.append(ef)

            # B) Indirect bridge
            rb, tb = _run_fit(label, mtype, dm_use, lm_use, dims, fit_x, val_x, bridge_mask, None, None, args.steps, s)
            eb = _eval_full(ds, rb, seed=s, use_abs=use_abs, do_downstream=False)
            eb["train_wall_sec"] = tb
            b_runs.append(eb)

            # C) Stage 1 -> Stage 2 Frozen Hot-Plug (ZERO drift on base_mods)
            b_dims = {m: dims[m] for m in base_mods}
            b_x = {m: fit_x[m] for m in base_mods}
            b_vx = {m: val_x[m] for m in base_mods}
            rs1, _ = _run_fit(label, mtype, dm_use, lm_use, b_dims, b_x, b_vx, None, None, None, args.steps, s)
            zb = {m: l2_normalize_np(ds["test_c"][m] @ rs1[m].T).astype(np.float32) for m in base_mods}
            bef_r1 = float(np.mean([instance_retrieval_metrics(zb[a], zb[b], ks=(1,), use_abs_sim=use_abs)["R@1"] for a, b in exist_pairs]))

            s2_dims = {m: dims[m] for m in s2_keys}
            s2_x = {m: fit_x[m] for m in s2_keys}
            s2_vx = {m: val_x[m] for m in s2_keys}
            frz_s2 = {m: rs1[m] for m in s2_keys if m in rs1}
            rs2_p, t2 = _run_fit(label, mtype, dm_use, lm_use, s2_dims, s2_x, s2_vx, None, frz_s2, None, args.steps // 2, s + 100)
            rhp = {**rs1, new_mod: rs2_p[new_mod]}
            za = {m: l2_normalize_np(ds["test_c"][m] @ rhp[m].T).astype(np.float32) for m in mods}
            aft_r1 = float(np.mean([instance_retrieval_metrics(za[a], za[b], ks=(1,), use_abs_sim=use_abs)["R@1"] for a, b in exist_pairs]))
            new_r1 = float(np.mean([instance_retrieval_metrics(za[a], za[b], ks=(1,), use_abs_sim=use_abs)["R@1"] for a, b in new_pairs]))
            hrow = {
                "existing_R@1_before": bef_r1,
                "existing_R@1_after": aft_r1,
                "delta_existing_R@1": aft_r1 - bef_r1,
                "max_embed_drift": float(max(np.max(np.abs(za[m] - zb[m])) for m in base_mods)),
                "new_mod_R@1": new_r1,
                "hotplug_wall_sec": t2,
            }
            if ds["is_mn40"]:
                zp = l2_normalize_np(ds["class_text_proto_c"] @ rhp["text"].T).astype(np.float32)
                hrow["new_mod_zs_Top@1"] = class_zeroshot_metrics(za[new_mod], ds["test_labels"], zp, ks=(1,), use_abs_sim=use_abs)["Top@1"]
                hrow["existing_zs_before"] = float(np.mean([class_zeroshot_metrics(zb[m], ds["test_labels"], zp, ks=(1,), use_abs_sim=use_abs)["Top@1"] for m in ("rgb", "depth")]))
                hrow["existing_zs_after"] = float(np.mean([class_zeroshot_metrics(za[m], ds["test_labels"], zp, ks=(1,), use_abs_sim=use_abs)["Top@1"] for m in ("rgb", "depth")]))
                hrow["delta_existing_zs"] = hrow["existing_zs_after"] - hrow["existing_zs_before"]
            h_frz_runs.append(hrow)

            # D) Stage 2 Fine-Tuned Hot-Plug (unfrozen base_mods) for CLIP-Shared & CentroBind
            if mtype in ("CLIP-Shared", "CentroBind"):
                rs2_ft, t2_ft = _run_fit(label, mtype, dm_use, lm_use, s2_dims, s2_x, s2_vx, None, None, frz_s2, args.steps // 2, s + 200)
                rft = {**rs1, **rs2_ft}
                za_ft = {m: l2_normalize_np(ds["test_c"][m] @ rft[m].T).astype(np.float32) for m in mods}
                aft_ft_r1 = float(np.mean([instance_retrieval_metrics(za_ft[a], za_ft[b], ks=(1,))["R@1"] for a, b in exist_pairs]))
                new_ft_r1 = float(np.mean([instance_retrieval_metrics(za_ft[a], za_ft[b], ks=(1,))["R@1"] for a, b in new_pairs]))
                ft_row = {
                    "existing_R@1_before": bef_r1,
                    "existing_R@1_after": aft_ft_r1,
                    "delta_existing_R@1": aft_ft_r1 - bef_r1,
                    "max_embed_drift": float(max(np.max(np.abs(za_ft[m] - zb[m])) for m in base_mods)),
                    "new_mod_R@1": new_ft_r1,
                    "hotplug_wall_sec": t2_ft,
                }
                if ds["is_mn40"]:
                    zp_b = l2_normalize_np(ds["class_text_proto_c"] @ rs1["text"].T).astype(np.float32)
                    zp_a = l2_normalize_np(ds["class_text_proto_c"] @ rft["text"].T).astype(np.float32)
                    ft_row["new_mod_zs_Top@1"] = class_zeroshot_metrics(za_ft[new_mod], ds["test_labels"], zp_a, ks=(1,))["Top@1"]
                    eb_z = float(np.mean([class_zeroshot_metrics(zb[m], ds["test_labels"], zp_b, ks=(1,))["Top@1"] for m in ("rgb", "depth")]))
                    ea_z = float(np.mean([class_zeroshot_metrics(za_ft[m], ds["test_labels"], zp_a, ks=(1,))["Top@1"] for m in ("rgb", "depth")]))
                    ft_row["existing_zs_before"] = eb_z
                    ft_row["existing_zs_after"] = ea_z
                    ft_row["delta_existing_zs"] = ea_z - eb_z
                h_ft_runs.append(ft_row)

        full_ps[label] = f_runs
        br_ps[label] = b_runs
        hp_frz_ps[label] = h_frz_runs
        if h_ft_runs:
            hp_ft_ps[f"{label} (FT)"] = h_ft_runs

        sf = aggregate_seed_dicts(f_runs)
        sb = aggregate_seed_dicts(b_runs)
        sh = aggregate_seed_dicts(h_frz_runs)
        if ds["is_mn40"]:
            print(
                f"  {label:38s} | ZS={sf['mean_zs_Top@1']['mean']:.3f}±{sf['mean_zs_Top@1']['std']:.3f} "
                f"R1={sf['mean_R@1']['mean']:.3f}±{sf['mean_R@1']['std']:.3f} kNN={sf['mean_intra_knn10']['mean']:.3f} "
                f"LP={sf['ws_mean_linprobe']['mean']:.3f}±{sf['ws_mean_linprobe']['std']:.3f} | "
                f"br3D={sb['pointcloud->text_Top@1']['mean']:.3f}±{sb['pointcloud->text_Top@1']['std']:.3f} | "
                f"hp3D={sh['new_mod_zs_Top@1']['mean']:.3f}±{sh['new_mod_zs_Top@1']['std']:.3f}",
                flush=True,
            )
        else:
            print(
                f"  {label:38s} | R1={sf['mean_R@1']['mean']:.3f}±{sf['mean_R@1']['std']:.3f} "
                f"kNN={sf['mean_intra_knn10']['mean']:.3f} Sem5={sf['ws_mean_sem_knn5']['mean']:.3f}±{sf['ws_mean_sem_knn5']['std']:.3f} | "
                f"brA2I={sb['audio->image_R@1']['mean']:.3f}/{sb['image->audio_R@1']['mean']:.3f} | "
                f"hpR1={sh['new_mod_R@1']['mean']:.3f}±{sh['new_mod_R@1']['std']:.3f}",
                flush=True,
            )

    # Paired t-tests vs column best across n=5 seeds
    ties = {}
    if ds["is_mn40"]:
        ties["full_zs_Top@1"] = _compute_paired_ties(full_ps, "mean_zs_Top@1")
        ties["full_R@1"] = _compute_paired_ties(full_ps, "mean_R@1")
        ties["full_linprobe"] = _compute_paired_ties(full_ps, "ws_mean_linprobe")
        ties["bridge_pc_to_text"] = _compute_paired_ties(br_ps, "pointcloud->text_Top@1")
        ties["hotplug_pc_to_text"] = _compute_paired_ties(hp_frz_ps, "new_mod_zs_Top@1")
    else:
        ties["full_R@1"] = _compute_paired_ties(full_ps, "mean_R@1")
        ties["full_sem5"] = _compute_paired_ties(full_ps, "ws_mean_sem_knn5")
        ties["bridge_audio_to_image"] = _compute_paired_ties(br_ps, "audio->image_R@1")
        ties["bridge_image_to_audio"] = _compute_paired_ties(br_ps, "image->audio_R@1")
        ties["hotplug_new_R@1"] = _compute_paired_ties(hp_frz_ps, "new_mod_R@1")

    return {
        "suite_metadata": ds["meta"],
        "validation_selection": {
            "d_star": d_star,
            "lam_star": lam_star,
            "val_wide_grid": val_wide_grid,
            "selected_lrs": selected_lrs,
        },
        "raw_frozen_downstream": raw_ds,
        "full_alignment": {"per_seed": full_ps, "summary": {k: aggregate_seed_dicts(v) for k, v in full_ps.items()}},
        "indirect_bridge": {"per_seed": br_ps, "summary": {k: aggregate_seed_dicts(v) for k, v in br_ps.items()}},
        "hot_plug_frozen": {"per_seed": hp_frz_ps, "summary": {k: aggregate_seed_dicts(v) for k, v in hp_frz_ps.items()}},
        "hot_plug_finetuned": {"per_seed": hp_ft_ps, "summary": {k: aggregate_seed_dicts(v) for k, v in hp_ft_ps.items()}},
        "paired_t_vs_best": ties,
    }


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=30.0)
    use_gpu = (not args.force_cpu) and status.available and status.idle
    if not use_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    if not use_gpu:
        torch.set_num_threads(int(args.cpu_threads))
        device = torch.device("cpu")
        hw = {"device": "cpu", "cpu_threads": int(args.cpu_threads), "gpu_status": status.reason}
    else:
        device = torch.device("cuda")
        hw = {"device": "cuda", "gpu_name": status.name, "gpu_status": status.reason}

    print(f"[v7_offline] Hardware={hw}", flush=True)
    t0 = time.perf_counter()

    flickr = _load_dataset(args.flickr_cache)
    mn40 = _load_dataset(args.modelnet_cache)

    payload = {
        "hardware": hw,
        "protocol": {
            "seeds": list(args.seeds),
            "steps": int(args.steps),
            "val_tune_steps": int(args.val_tune_steps),
            "batch_size": int(args.batch_size),
            "val_split_frac": 0.10,
            "lr_grid": [1e-3, 3e-3, 1e-2, 3e-2],
            "lr_schedule": "CosineAnnealingLR(eta_min=0.05*lr) with best-val checkpointing",
            "modelnet40_dedup_text_loss": "Deduplicated 40-class unique prototype cross-entropy + multi-positive class-to-sensory InfoNCE for ALL contrastive baselines (eliminating in-batch duplicate class-text false negatives)",
            "wide_gpa_definition": "Exact alternating Gauss-Seidel wide orthogonal Procrustes R_m <- U_d V_d^T maximizing Tr(R_m^T C_m) s.t. R_m R_m^T = I_d",
            "maxvar_gcca_definition": "Exact closed-form Carroll (1968) / Kettenring (1971) regularized MAXVAR-GCCA (reg=1e-2) via dual block Gram eigendecomposition",
            "sem5_definition": "Top-5 within-sense cosine neighbor overlap against ground-truth BGE-Large text-caption top-5 semantic neighbors on test set, averaged across image & audio",
            "linprobe_definition": "Exact closed-form L2 Ridge linear probe (alpha=1.0) trained on aligned train_c embeddings and scored on aligned test_c, averaged across rgb, depth, and pointcloud",
            "pair_averaging": "Unweighted mean across all ordered modality pairs (6 pairs on Flickr8k; 6 sensory pairs for R@1 and 3 sensory->text pairs for ZS Top@1 on ModelNet40)",
            "hotplug_splits": "Flickr8k: Stage1={image,text}, Stage2=+audio via {audio,text}; ModelNet40: Stage1={rgb,depth,text}, Stage2=+pointcloud unlabeled via {rgb,depth,pointcloud}",
        },
        "flickr8k_large": run_v7_dataset(flickr, device, args),
        "modelnet40_full": run_v7_dataset(mn40, device, args),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize(payload), indent=2, allow_nan=False))
    print(f"\n[v7_offline] Saved {out_path} in {payload['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
