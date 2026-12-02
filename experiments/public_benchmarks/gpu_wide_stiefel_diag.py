#!/usr/bin/env python3
"""Suite A: Wide Stiefel Subspace Projection Sweep + 3 Sharp Reviewer Diagnostics (RTX A6000).

Produces `results/gpu_wide_stiefel_diag.json` (strict RFC JSON, n=3 seeds, mean + std):
  Part 1A: Flickr8k-Large (6,000/1,000, 1024/768/1024) Wide Stiefel sweep d in {128,256,384,512,768,1024}
           across Full Alignment, Unseen Audio<->Image Bridge, and M=2->3 Audio Hot-Plugging.
           Methods: OrthoSphere-Wide-QR (lam=0), OrthoSphere-Wide-QR (lam=0.35),
                    OrthoSphere-Wide-InfoNCE (strict row/col Stiefel + InfoNCE),
                    OrthoSphere-Wide-Online (zero-backprop local LOO + wide/tall 1-step NS),
                    CLIP-Shared, CentroBind, GPA (wide/tall orthogonal Procrustes).
  Part 1B: ModelNet40-Full (9,840/2,468, 768/768/384/768) Wide Stiefel sweep d in {128,256,384,768}
           across Full Alignment, Unseen 3D->Text Bridge, Unlabeled M=3->4 Hot-Plugging,
           PLUS real downstream within-sense 1-NN & Ridge Linear-Probe accuracy on aligned embeddings!
  Part 2 (Diagnostics):
           Diag 1: lambda in {0.0, 0.1, 0.35, 0.45} on tall/square OrthoSphere-QR vs GPA.
           Diag 2: Topological connectedness d=d_m vs d=d_m+1 (1024 vs 1025, 768 vs 769) for Cayley & Online.
           Diag 3: Real MUB vs Haar-QR initialization (5 seeds, d=256, M=3, synthetic + real PCA-256).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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
    p = argparse.ArgumentParser(description="Suite A: Wide Stiefel Subspace Sweep + 3 Diagnostics on RTX A6000")
    p.add_argument("--flickr-cache", type=str, default="/data/orthosphere/cache/flickr8k_large.npz")
    p.add_argument("--modelnet-cache", type=str, default="/data/orthosphere/cache/modelnet40_full_768.npz")
    p.add_argument("--orthosphere-src", type=str, default="/data/orthosphere/code/src")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/gpu_wide_stiefel_diag.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--online-epochs", type=int, default=4)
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
# Unified Tall / Square / Wide Stiefel Primitives (GPU JAX)
# ---------------------------------------------------------------------------

def _stiefel_qr_any(raw: "jax.Array") -> "jax.Array":
    """Exact Stiefel retraction for any shape (d, d_m):
    - d >= d_m (tall/square): column-orthonormal R^T R = I_{d_m}
    - d <  d_m (wide)       : row-orthonormal    R R^T = I_d
    """
    from orthosphere.loss import project_orthogonal_qr

    d, dm = raw.shape
    if d >= dm:
        return project_orthogonal_qr(raw)
    return project_orthogonal_qr(raw.T).T


def _init_stiefel_any(rng: "np.random.Generator", d: int, dm: int) -> "np.ndarray":
    import numpy as np
    from orthosphere.mub import haar_orthonormal

    if d >= dm:
        return haar_orthonormal(rng, d, dm).astype(np.float32)
    return haar_orthonormal(rng, dm, d).T.astype(np.float32)


def _fit_wide_qr_centroid(
    dims: Mapping[str, int],
    train_data: Mapping[str, Any],
    sphere_dim: int,
    active_mask: Optional[Mapping[str, Any]] = None,
    frozen_rots: Optional[Mapping[str, Any]] = None,
    lam: float = 0.0,
    steps: int = 250,
    lr: float = 2e-2,
    batch_size: int = 128,
    seed: int = 0,
) -> Tuple[Dict[str, "np.ndarray"], float]:
    """Train tall/square/wide exact-QR Stiefel rotations with O(M) centroid invariance + optional SUSReg."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from orthosphere.loss import l2_normalize, multimodal_invariance_loss, susreg_loss, uniform_sphere_quantiles

    t0 = time.perf_counter()
    present = tuple(m for m in dims if m in train_data)
    frozen = set(frozen_rots.keys()) if frozen_rots else set()
    trainable = tuple(m for m in present if m not in frozen)
    x_data = {m: jnp.asarray(train_data[m], dtype=jnp.float32) for m in present}
    n_total = int(x_data[present[0]].shape[0])
    if active_mask is None:
        m_data = {m: jnp.ones((n_total,), dtype=jnp.float32) for m in present}
    else:
        m_data = {
            m: jnp.asarray(active_mask[m], dtype=jnp.float32) if m in active_mask else jnp.ones((n_total,), dtype=jnp.float32)
            for m in present
        }

    rng = np.random.default_rng(seed)
    train_params = {m: jnp.asarray(_init_stiefel_any(rng, sphere_dim, dims[m]), dtype=jnp.float32) for m in trainable}
    f_params = {m: jnp.asarray(frozen_rots[m], dtype=jnp.float32) for m in present if m in frozen}

    bs = min(int(batch_size), n_total)
    quantiles = uniform_sphere_quantiles(bs, sphere_dim, dtype=jnp.float32) if lam > 0.0 else None

    def loss_fn(tp, bx, bm, skey):
        zs = {}
        for m in present:
            rm = _stiefel_qr_any(tp[m]) if m in trainable else f_params[m]
            zs[m] = l2_normalize(bx[m] @ rm.T, axis=-1)
        l_inv = multimodal_invariance_loss(zs, active_mask=bm)
        if lam > 0.0:
            if not frozen:
                csum = sum(bm[m][:, None] * zs[m] for m in present)
                cent = l2_normalize(csum, axis=-1)
                l_unif = float(sphere_dim) * susreg_loss(cent, skey, num_slices=64, target_quantiles=quantiles)
            else:
                keys = jax.random.split(skey, len(trainable))
                l_unif = sum(
                    float(sphere_dim) * susreg_loss(zs[m], keys[i], num_slices=64, target_quantiles=quantiles)
                    for i, m in enumerate(trainable)
                ) / float(len(trainable))
            return (1.0 - lam) * l_inv + lam * l_unif
        return l_inv

    grad_fn = jax.jit(jax.value_and_grad(loss_fn))
    ms = jax.tree.map(jnp.zeros_like, train_params)
    vs = jax.tree.map(jnp.zeros_like, train_params)

    @jax.jit
    def adam_step(p, m_s, v_s, g, step_idx):
        t = step_idx + 1.0
        m_s = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m_s, g)
        v_s = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * (b * b), v_s, g)
        bc1, bc2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
        p = jax.tree.map(lambda x, a, b: x - lr * (a / bc1) / (jnp.sqrt(b / bc2) + 1e-8), p, m_s, v_s)
        return p, m_s, v_s

    key = jax.random.PRNGKey(seed)
    for step in range(steps):
        key, kb, ks = jax.random.split(key, 3)
        idx = jax.random.choice(kb, n_total, shape=(bs,), replace=False)
        bx = {m: x_data[m][idx] for m in present}
        bm = {m: m_data[m][idx] for m in present}
        _, grads = grad_fn(train_params, bx, bm, ks)
        train_params, ms, vs = adam_step(train_params, ms, vs, grads, jnp.asarray(step, dtype=jnp.float32))

    rots: Dict[str, np.ndarray] = {}
    for m in present:
        rm = _stiefel_qr_any(train_params[m]) if m in trainable else f_params[m]
        jax.block_until_ready(rm)
        rots[m] = np.asarray(rm, dtype=np.float32)
    return rots, float(time.perf_counter() - t0)


def _fit_wide_stiefel_infonce(
    dims: Mapping[str, int],
    train_data: Mapping[str, Any],
    sphere_dim: int,
    active_mask: Optional[Mapping[str, Any]] = None,
    frozen_rots: Optional[Mapping[str, Any]] = None,
    steps: int = 250,
    lr: float = 2e-2,
    batch_size: int = 128,
    seed: int = 0,
) -> Tuple[Dict[str, "np.ndarray"], float]:
    """Strict tall/wide Stiefel rotations (R^T R = I or R R^T = I) trained with shared-space symmetric InfoNCE."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from orthosphere.baselines import _masked_symmetric_infonce
    from orthosphere.loss import l2_normalize

    t0 = time.perf_counter()
    present = tuple(m for m in dims if m in train_data)
    frozen = set(frozen_rots.keys()) if frozen_rots else set()
    trainable = tuple(m for m in present if m not in frozen)
    x_data = {m: jnp.asarray(train_data[m], dtype=jnp.float32) for m in present}
    n_total = int(x_data[present[0]].shape[0])
    if active_mask is None:
        m_data = {m: jnp.ones((n_total,), dtype=jnp.float32) for m in present}
    else:
        m_data = {
            m: jnp.asarray(active_mask[m], dtype=jnp.float32) if m in active_mask else jnp.ones((n_total,), dtype=jnp.float32)
            for m in present
        }

    rng = np.random.default_rng(seed)
    init_params = {
        "raw": {m: jnp.asarray(_init_stiefel_any(rng, sphere_dim, dims[m]), dtype=jnp.float32) for m in trainable},
        "log_scale": jnp.asarray(np.log(10.0), dtype=jnp.float32),
    }
    f_params = {m: jnp.asarray(frozen_rots[m], dtype=jnp.float32) for m in present if m in frozen}
    pairs = [(present[i], present[j]) for i in range(len(present)) for j in range(i + 1, len(present))]
    bs = min(int(batch_size), n_total)
    max_ls = float(np.log(100.0))

    def loss_fn(params, bx, bm):
        ls = jnp.clip(params["log_scale"], -2.0, max_ls)
        zs = {}
        for m in present:
            rm = _stiefel_qr_any(params["raw"][m]) if m in trainable else f_params[m]
            zs[m] = l2_normalize(bx[m] @ rm.T, axis=-1)
        total = jnp.asarray(0.0, dtype=jnp.float32)
        for mi, mj in pairs:
            total = total + _masked_symmetric_infonce(zs[mi], zs[mj], bm[mi] * bm[mj], ls)
        return total / float(max(len(pairs), 1))

    grad_fn = jax.jit(jax.value_and_grad(loss_fn))
    ms = jax.tree.map(jnp.zeros_like, init_params)
    vs = jax.tree.map(jnp.zeros_like, init_params)

    @jax.jit
    def adam_step(p, m_s, v_s, g, step_idx):
        t = step_idx + 1.0
        m_s = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m_s, g)
        v_s = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * (b * b), v_s, g)
        bc1, bc2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
        p = jax.tree.map(lambda x, a, b: x - lr * (a / bc1) / (jnp.sqrt(b / bc2) + 1e-8), p, m_s, v_s)
        return p, m_s, v_s

    params = init_params
    key = jax.random.PRNGKey(seed)
    for step in range(steps):
        key, kb = jax.random.split(key)
        idx = jax.random.choice(kb, n_total, shape=(bs,), replace=False)
        bx = {m: x_data[m][idx] for m in present}
        bm = {m: m_data[m][idx] for m in present}
        _, grads = grad_fn(params, bx, bm)
        params, ms, vs = adam_step(params, ms, vs, grads, jnp.asarray(step, dtype=jnp.float32))

    rots: Dict[str, np.ndarray] = {}
    for m in present:
        rm = _stiefel_qr_any(params["raw"][m]) if m in trainable else f_params[m]
        jax.block_until_ready(rm)
        rots[m] = np.asarray(rm, dtype=np.float32)
    return rots, float(time.perf_counter() - t0)


def _fit_wide_online_gpu(
    dims: Mapping[str, int],
    train_data: Mapping[str, Any],
    sphere_dim: int,
    active_mask: Optional[Mapping[str, Any]] = None,
    frozen_rots: Optional[Mapping[str, Any]] = None,
    epochs: int = 4,
    lr: float = 0.06,
    ortho_lr: float = 0.5,
    delta_floor: float = 0.5,
    seed: int = 0,
    init_override: Optional[Mapping[str, "np.ndarray"]] = None,
) -> Tuple[Dict[str, "np.ndarray"], float]:
    """Zero-backprop online local LOO delta + tall/square/wide 1-step NS retraction via jax.lax.scan."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from orthosphere.loss import EPS

    t0 = time.perf_counter()
    present = tuple(m for m in dims if m in train_data)
    frozen = set(frozen_rots.keys()) if frozen_rots else set()
    x_gpu = {m: jnp.asarray(train_data[m], dtype=jnp.float32) for m in present}
    n_total = int(x_gpu[present[0]].shape[0])
    if active_mask is None:
        m_gpu = {m: jnp.ones((n_total,), dtype=jnp.float32) for m in present}
    else:
        m_gpu = {
            m: jnp.asarray(active_mask[m], dtype=jnp.float32) if m in active_mask else jnp.ones((n_total,), dtype=jnp.float32)
            for m in present
        }

    rng = np.random.default_rng(seed)
    init_rots = {}
    for m in present:
        if m in frozen:
            init_rots[m] = jnp.asarray(frozen_rots[m], dtype=jnp.float32)
        elif init_override is not None and m in init_override:
            init_rots[m] = jnp.asarray(init_override[m], dtype=jnp.float32)
        else:
            init_rots[m] = jnp.asarray(_init_stiefel_any(rng, sphere_dim, dims[m]), dtype=jnp.float32)

    idx_all = jnp.asarray(np.concatenate([rng.permutation(n_total) for _ in range(epochs)]).astype(np.int32))
    is_tall = {m: (sphere_dim >= dims[m]) for m in present}

    @jax.jit
    def run_scan(rots_init, xs, ms, order):
        def body(rots, idx):
            a = {m: ms[m][idx] for m in present}
            cnt = sum(a.values())
            has_two = (cnt >= 1.5).astype(jnp.float32)
            ys = {m: rots[m] @ xs[m][idx] for m in present}
            zs = {m: ys[m] / jnp.sqrt(jnp.dot(ys[m], ys[m]) + EPS * EPS) for m in present}
            z_sum = sum(a[m] * zs[m] for m in present)
            new_rots = {}
            for m in present:
                if m in frozen:
                    new_rots[m] = rots[m]
                    continue
                loo = z_sum - a[m] * zs[m]
                loo_n = jnp.sqrt(jnp.dot(loo, loo) + EPS * EPS)
                active_m = has_two * (a[m] > 0.5).astype(jnp.float32) * (loo_n > 1e-6).astype(jnp.float32)
                target = loo / loo_n
                xm = xs[m][idx]
                denom = jnp.dot(xm, xm) + delta_floor
                rc = rots[m] + (lr / denom) * jnp.outer(target - ys[m], xm)
                if is_tall[m]:
                    rc = rc + ortho_lr * (rc - rc @ (rc.T @ rc))
                else:
                    rc = rc + ortho_lr * (rc - (rc @ rc.T) @ rc)
                new_rots[m] = jnp.where(active_m > 0.5, rc, rots[m])
            return new_rots, None

        final_rots, _ = jax.lax.scan(body, rots_init, order)
        return final_rots

    out_rots = run_scan(init_rots, x_gpu, m_gpu, idx_all)
    jax.block_until_ready(out_rots)
    return {m: np.asarray(out_rots[m], dtype=np.float32) for m in present}, float(time.perf_counter() - t0)


def _fit_wide_gpa(
    dims: Mapping[str, int],
    train_data: Mapping[str, Any],
    sphere_dim: int,
    active_mask: Optional[Mapping[str, Any]] = None,
    frozen_rots: Optional[Mapping[str, Any]] = None,
    max_iters: int = 25,
    tol: float = 1e-4,
    seed: int = 0,
) -> Tuple[Dict[str, "np.ndarray"], float]:
    """Gauss-Seidel orthogonal Procrustes / wide subspace polar retraction (supports d < d_m and d >= d_m)."""
    import numpy as np
    from scipy.linalg import svd as scipy_svd

    t0 = time.perf_counter()
    present = tuple(m for m in dims if m in train_data)
    frozen = set(frozen_rots.keys()) if frozen_rots else set()
    trainable = tuple(m for m in present if m not in frozen)
    x_np = {m: np.asarray(train_data[m], dtype=np.float64) for m in present}
    n_total = len(x_np[present[0]])
    if active_mask is None:
        m_np = {m: np.ones((n_total,), dtype=np.float64) for m in present}
    else:
        m_np = {
            m: np.asarray(active_mask[m], dtype=np.float64) if m in active_mask else np.ones((n_total,), dtype=np.float64)
            for m in present
        }

    rng = np.random.default_rng(seed)
    rots = {}
    for m in present:
        if m in frozen:
            rots[m] = np.asarray(frozen_rots[m], dtype=np.float64).copy()
        else:
            rots[m] = _init_stiefel_any(rng, sphere_dim, dims[m]).astype(np.float64)

    counts = sum(m_np.values())
    valid = (counts >= 2.0).astype(np.float64)

    def _svd_safe(mat):
        try:
            return np.linalg.svd(mat, full_matrices=False)
        except np.linalg.LinAlgError:
            return scipy_svd(mat, full_matrices=False, lapack_driver="gesvd")

    for _ in range(max_iters):
        max_delta = 0.0
        for m in trainable:
            # Sequential Gauss-Seidel LOO sum
            loo = np.zeros((n_total, sphere_dim), dtype=np.float64)
            for other in present:
                if other == m:
                    continue
                loo += (m_np[other] * valid)[:, None] * (x_np[other] @ rots[other].T)
            w_m = (m_np[m] * valid)[:, None]
            cross = (w_m * loo).T @ x_np[m]  # (d, d_m)
            u, _, vt = _svd_safe(cross)
            new_r = u @ vt  # (d, d_m), exact R R^T = I_d if d <= d_m else R^T R = I_{d_m}
            delta = float(np.linalg.norm(new_r - rots[m], ord="fro"))
            if delta > max_delta:
                max_delta = delta
            rots[m] = new_r
        if max_delta < tol:
            break

    return {m: rots[m].astype(np.float32) for m in present}, float(time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Downstream Within-Sense Utility Evaluators
# ---------------------------------------------------------------------------

def _within_sense_downstream_modelnet(
    z_train: Mapping[str, "np.ndarray"],
    y_train: "np.ndarray",
    z_test: Mapping[str, "np.ndarray"],
    y_test: "np.ndarray",
    modalities: Sequence[str] = ("rgb", "depth", "pointcloud"),
) -> Dict[str, float]:
    """Evaluate real within-sense downstream utility (1-NN & closed-form Ridge linear probe) on aligned embeddings."""
    import numpy as np

    n_classes = int(np.max(y_train)) + 1
    y_onehot = np.zeros((len(y_train), n_classes), dtype=np.float64)
    y_onehot[np.arange(len(y_train)), y_train] = 1.0

    out: Dict[str, float] = {}
    nn1s, lps = [], []
    for m in modalities:
        tr = l2_normalize_np(z_train[m])
        te = l2_normalize_np(z_test[m])
        # 1-NN cosine classification
        sim = te @ tr.T
        pred_nn1 = y_train[np.argmax(sim, axis=1)]
        acc_nn1 = float(np.mean(pred_nn1 == y_test))
        # Closed-form L2 Ridge linear probe (alpha=1.0, exact & deterministic)
        d = tr.shape[1]
        w = np.linalg.solve(tr.T @ tr + 1.0 * np.eye(d), tr.T @ y_onehot)
        pred_lp = np.argmax(te @ w, axis=1)
        acc_lp = float(np.mean(pred_lp == y_test))

        out[f"ws_{m}_1nn"] = acc_nn1
        out[f"ws_{m}_linprobe"] = acc_lp
        nn1s.append(acc_nn1)
        lps.append(acc_lp)
    out["ws_mean_1nn"] = float(np.mean(nn1s))
    out["ws_mean_linprobe"] = float(np.mean(lps))
    return out


def _within_sense_semantic_flickr(
    raw_text_test: "np.ndarray",
    z_test: Mapping[str, "np.ndarray"],
    k: int = 5,
) -> Dict[str, float]:
    """Within-sense semantic retrieval retention on Flickr8k:
    Measures overlap between top-k within-sense neighbors in aligned image/audio space
    vs. oracle semantic neighbors defined by ground-truth BGE-Large text caption similarity.
    """
    import numpy as np

    txt = l2_normalize_np(raw_text_test)
    sim_txt = txt @ txt.T
    np.fill_diagonal(sim_txt, -np.inf)
    oracle_nn = np.argsort(-sim_txt, axis=1)[:, :k]

    out: Dict[str, float] = {}
    vals = []
    for m in ("image", "audio"):
        zm = l2_normalize_np(z_test[m])
        sm = zm @ zm.T
        np.fill_diagonal(sm, -np.inf)
        pred_nn = np.argsort(-sm, axis=1)[:, :k]
        rec = float(
            np.mean([len(set(oracle_nn[i].tolist()) & set(pred_nn[i].tolist())) / float(k) for i in range(len(zm))])
        )
        out[f"ws_{m}_sem_knn{k}"] = rec
        vals.append(rec)
    out[f"ws_mean_sem_knn{k}"] = float(np.mean(vals))
    return out


def _project_dict(rots: Mapping[str, "np.ndarray"], xs: Mapping[str, "np.ndarray"]) -> Dict[str, "np.ndarray"]:
    import numpy as np

    return {m: l2_normalize_np(xs[m] @ rots[m].T).astype(np.float32) for m in rots if m in xs}


def _eval_rots(
    suite: Dict[str, Any],
    rots: Mapping[str, "np.ndarray"],
    seed: int,
    compute_downstream: bool = True,
) -> Dict[str, float]:
    """Evaluate a rotation/projection dict on test set (retrieval, ZS, kNN, downstream utility, ortho err)."""
    import numpy as np

    mods = list(rots.keys())
    task_type = suite["meta"]["task_type"]
    z_te = _project_dict(rots, suite["test_c"])
    inst_mods = [m for m in mods if not (task_type == "4mod_retrieval_and_classification" and m == "text")]

    out: Dict[str, float] = {}
    r1s, r5s, r10s = [], [], []
    for src in inst_mods:
        for dst in inst_mods:
            if src == dst:
                continue
            mr = instance_retrieval_metrics(z_te[src], z_te[dst], ks=(1, 5, 10))
            out[f"{src}->{dst}_R@1"] = mr["R@1"]
            out[f"{src}->{dst}_R@5"] = mr["R@5"]
            out[f"{src}->{dst}_R@10"] = mr["R@10"]
            r1s.append(mr["R@1"])
            r5s.append(mr["R@5"])
            r10s.append(mr["R@10"])
    out["mean_R@1"] = float(np.mean(r1s))
    out["mean_R@5"] = float(np.mean(r5s))
    out["mean_R@10"] = float(np.mean(r10s))

    if task_type == "4mod_retrieval_and_classification" and "text" in rots and suite["class_text_proto_c"] is not None:
        zp = l2_normalize_np(suite["class_text_proto_c"] @ rots["text"].T).astype(np.float32)
        t1s, t5s = [], []
        for src in inst_mods:
            cr = class_zeroshot_metrics(z_te[src], suite["test_labels"], zp, ks=(1, 5))
            out[f"{src}->text_Top@1"] = cr["Top@1"]
            out[f"{src}->text_Top@5"] = cr["Top@5"]
            t1s.append(cr["Top@1"])
            t5s.append(cr["Top@5"])
        out["mean_zs_Top@1"] = float(np.mean(t1s))
        out["mean_zs_Top@5"] = float(np.mean(t5s))

    knns, rhos = [], []
    for m in inst_mods:
        geo = intra_modal_geometry_preservation(suite["test_c"][m], z_te[m], k=10, max_pairs=600, seed=seed)
        knns.append(geo["knn10_recall"])
        rhos.append(geo["spearman_rho"])
    out["mean_intra_knn10"] = float(np.mean(knns))
    out["mean_intra_spearman"] = float(np.mean(rhos))
    out["ortho_err"] = float(np.mean([orthogonality_error(rots[m]) for m in mods]))

    if compute_downstream:
        if task_type == "4mod_retrieval_and_classification":
            z_tr = _project_dict(rots, suite["train_c"])
            out.update(_within_sense_downstream_modelnet(z_tr, suite["train_labels"], z_te, suite["test_labels"]))
        else:
            out.update(_within_sense_semantic_flickr(suite["test_c"]["text"], z_te, k=5))
    return out


# ---------------------------------------------------------------------------
# Unified Method Dispatch for Wide Stiefel Sweep
# ---------------------------------------------------------------------------

def _fit_method_rots(
    method: str,
    dims: Mapping[str, int],
    train_data: Mapping[str, Any],
    sphere_dim: int,
    active_mask: Optional[Mapping[str, Any]],
    frozen_rots: Optional[Mapping[str, Any]],
    steps: int,
    batch_size: int,
    online_epochs: int,
    seed: int,
) -> Tuple[Dict[str, "np.ndarray"], float]:
    import numpy as np
    from orthosphere import BaselineConfig, CentroBindAligner, PairwiseCLIPAligner

    if method == "OrthoSphere-Wide-QR (lam=0)":
        return _fit_wide_qr_centroid(dims, train_data, sphere_dim, active_mask, frozen_rots, lam=0.0, steps=steps, lr=2e-2, batch_size=batch_size, seed=seed)
    if method == "OrthoSphere-Wide-QR (lam=0.35)":
        return _fit_wide_qr_centroid(dims, train_data, sphere_dim, active_mask, frozen_rots, lam=0.35, steps=steps, lr=2e-2, batch_size=batch_size, seed=seed)
    if method == "OrthoSphere-Wide-InfoNCE":
        return _fit_wide_stiefel_infonce(dims, train_data, sphere_dim, active_mask, frozen_rots, steps=steps, lr=2e-2, batch_size=batch_size, seed=seed)
    if method == "OrthoSphere-Wide-Online":
        return _fit_wide_online_gpu(dims, train_data, sphere_dim, active_mask, frozen_rots, epochs=online_epochs, lr=0.06, ortho_lr=0.5, delta_floor=0.5, seed=seed)
    if method == "GPA":
        return _fit_wide_gpa(dims, train_data, sphere_dim, active_mask, frozen_rots, max_iters=25, tol=1e-4, seed=seed)
    if method in ("CLIP-Shared", "CentroBind"):
        import jax.numpy as jnp

        t0 = time.perf_counter()
        cls = PairwiseCLIPAligner if method == "CLIP-Shared" else CentroBindAligner
        kw = {"shared_head": True} if method == "CLIP-Shared" else {}
        mdl = cls(dims, sphere_dim=sphere_dim, normalize_inputs=False, seed=seed, **kw)
        frozen_names = ()
        if frozen_rots:
            for fm, fw in frozen_rots.items():
                mdl.weights[fm] = jnp.asarray(fw, dtype=jnp.float32)
            frozen_names = tuple(frozen_rots.keys())
        mdl.fit(train_data, active_mask=active_mask, frozen_modalities=frozen_names, cfg=BaselineConfig(steps=steps, lr=1e-2, batch_size=batch_size, weight_decay=1e-4, seed=seed))
        t_el = time.perf_counter() - t0
        return {m: np.asarray(mdl.weights[m], dtype=np.float32) for m in dims if m in train_data}, float(t_el)
    raise ValueError(f"Unknown method {method!r}")


def run_wide_sweep_suite(
    suite: Dict[str, Any],
    d_list: Sequence[int],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    import numpy as np

    sname = suite["meta"]["suite"]
    dims = suite["dims"]
    mods = suite["modalities"]
    n_train = len(suite["train_c"][mods[0]])
    half = n_train // 2
    is_mn40 = suite["meta"]["task_type"] == "4mod_retrieval_and_classification"

    # Compute raw frozen downstream baseline once (zero projection!)
    if is_mn40:
        raw_downstream = _within_sense_downstream_modelnet(
            suite["train_c"], suite["train_labels"], suite["test_c"], suite["test_labels"]
        )
    else:
        raw_downstream = _within_sense_semantic_flickr(suite["test_c"]["text"], suite["test_c"], k=5)
    print(f"\n=== Wide Stiefel Sweep: {sname} (dims={dims}, raw_downstream={raw_downstream}) ===", flush=True)

    # Indirect bridge mask & hot-plug config
    if not is_mn40:
        bridge_mask = {
            "image": np.concatenate([np.ones(half), np.zeros(n_train - half)]).astype(np.float32),
            "audio": np.concatenate([np.zeros(half), np.ones(n_train - half)]).astype(np.float32),
            "text": np.ones(n_train, dtype=np.float32),
        }
        base_mods, new_mod = ["image", "text"], "audio"
        s2_keys = ["audio", "text"]
        eval_exist_pairs = [("image", "text"), ("text", "image")]
        eval_new_pairs = [("audio", "text"), ("audio", "image"), ("image", "audio")]
    else:
        bridge_mask = {
            "rgb": np.concatenate([np.ones(half), np.zeros(n_train - half)]).astype(np.float32),
            "depth": np.ones(n_train, dtype=np.float32),
            "pointcloud": np.concatenate([np.zeros(half), np.ones(n_train - half)]).astype(np.float32),
            "text": np.concatenate([np.ones(half), np.zeros(n_train - half)]).astype(np.float32),
        }
        base_mods, new_mod = ["rgb", "depth", "text"], "pointcloud"
        s2_keys = ["rgb", "depth", "pointcloud"]
        eval_exist_pairs = [("rgb", "depth"), ("depth", "rgb")]
        eval_new_pairs = [("pointcloud", "rgb"), ("pointcloud", "depth")]

    methods = [
        "OrthoSphere-Wide-QR (lam=0)",
        "OrthoSphere-Wide-QR (lam=0.35)",
        "OrthoSphere-Wide-InfoNCE",
        "OrthoSphere-Wide-Online",
        "CLIP-Shared",
        "CentroBind",
        "GPA",
    ]

    out: Dict[str, Any] = {
        "suite_metadata": suite["meta"],
        "raw_frozen_downstream": raw_downstream,
        "dims_swept": list(d_list),
        "by_d": {},
    }

    for d in d_list:
        print(f"\n--- {sname} | sphere_dim d={d} ---", flush=True)
        d_res: Dict[str, Any] = {
            "full_alignment": {"per_seed": {}, "summary": {}},
            "indirect_bridge": {"per_seed": {}, "summary": {}},
            "hot_plug": {"per_seed": {}, "summary": {}},
        }
        for method in methods:
            full_runs, br_runs, hp_runs = [], [], []
            for s in args.seeds:
                # 1. Full alignment + downstream within-sense utility
                rots_f, tf = _fit_method_rots(method, dims, suite["train_c"], d, None, None, args.steps, args.batch_size, args.online_epochs, s)
                ev_f = _eval_rots(suite, rots_f, seed=s, compute_downstream=True)
                ev_f["train_wall_sec"] = tf
                full_runs.append(ev_f)

                # 2. Unseen indirect bridge
                rots_b, tb = _fit_method_rots(method, dims, suite["train_c"], d, bridge_mask, None, args.steps, args.batch_size, args.online_epochs, s)
                ev_b = _eval_rots(suite, rots_b, seed=s, compute_downstream=False)
                ev_b["train_wall_sec"] = tb
                br_runs.append(ev_b)

                # 3. Frozen hot-plug (Stage 1 on base_mods, freeze base_mods, Stage 2 on new_mod)
                base_dims = {m: dims[m] for m in base_mods}
                base_tr = {m: suite["train_c"][m] for m in base_mods}
                rots_s1, _ = _fit_method_rots(method, base_dims, base_tr, d, None, None, args.steps, args.batch_size, args.online_epochs, s)
                z_b = _project_dict(rots_s1, suite["test_c"])
                before_r1 = float(np.mean([instance_retrieval_metrics(z_b[a], z_b[b], ks=(1,))["R@1"] for a, b in eval_exist_pairs]))

                s2_dims = {m: dims[m] for m in s2_keys}
                s2_tr = {m: suite["train_c"][m] for m in s2_keys}
                frozen_s2 = {m: rots_s1[m] for m in s2_keys if m in rots_s1}
                rots_s2_part, t2 = _fit_method_rots(method, s2_dims, s2_tr, d, None, frozen_s2, max(120, args.steps // 2), args.batch_size, args.online_epochs, s + 100)
                rots_hp = dict(rots_s1)
                rots_hp[new_mod] = rots_s2_part[new_mod]
                z_a = _project_dict(rots_hp, suite["test_c"])
                max_drift = float(max(np.max(np.abs(z_a[m] - z_b[m])) for m in base_mods))
                after_r1 = float(np.mean([instance_retrieval_metrics(z_a[a], z_a[b], ks=(1,))["R@1"] for a, b in eval_exist_pairs]))
                new_r1 = float(np.mean([instance_retrieval_metrics(z_a[a], z_a[b], ks=(1,))["R@1"] for a, b in eval_new_pairs]))
                hp_row = {
                    "existing_R@1_before": before_r1,
                    "existing_R@1_after": after_r1,
                    "delta_existing_R@1": after_r1 - before_r1,
                    "max_embed_drift": max_drift,
                    "new_mod_R@1": new_r1,
                    "hotplug_wall_sec": t2,
                }
                if is_mn40 and suite["class_text_proto_c"] is not None:
                    zp_a = l2_normalize_np(suite["class_text_proto_c"] @ rots_hp["text"].T).astype(np.float32)
                    hp_row["new_mod_zs_Top@1"] = class_zeroshot_metrics(z_a[new_mod], suite["test_labels"], zp_a, ks=(1,))["Top@1"]
                geo_new = intra_modal_geometry_preservation(suite["test_c"][new_mod], z_a[new_mod], k=10, max_pairs=600, seed=s)
                hp_row["new_mod_intra_knn10"] = geo_new["knn10_recall"]
                hp_runs.append(hp_row)

            d_res["full_alignment"]["per_seed"][method] = full_runs
            d_res["full_alignment"]["summary"][method] = aggregate_seed_dicts(full_runs)
            d_res["indirect_bridge"]["per_seed"][method] = br_runs
            d_res["indirect_bridge"]["summary"][method] = aggregate_seed_dicts(br_runs)
            d_res["hot_plug"]["per_seed"][method] = hp_runs
            d_res["hot_plug"]["summary"][method] = aggregate_seed_dicts(hp_runs)

            sf = d_res["full_alignment"]["summary"][method]
            sb = d_res["indirect_bridge"]["summary"][method]
            sh = d_res["hot_plug"]["summary"][method]
            if is_mn40:
                print(
                    f"  [d={d:4d}] {method:30s} | full ZS={sf['mean_zs_Top@1']['mean']:.3f} R1={sf['mean_R@1']['mean']:.3f} "
                    f"kNN={sf['mean_intra_knn10']['mean']:.3f} ws1NN={sf['ws_mean_1nn']['mean']:.3f} wsLP={sf['ws_mean_linprobe']['mean']:.3f} | "
                    f"br3D={sb['pointcloud->text_Top@1']['mean']:.3f} | hp3D={sh['new_mod_zs_Top@1']['mean']:.3f}",
                    flush=True,
                )
            else:
                print(
                    f"  [d={d:4d}] {method:30s} | full R1={sf['mean_R@1']['mean']:.3f} R5={sf['mean_R@5']['mean']:.3f} "
                    f"kNN={sf['mean_intra_knn10']['mean']:.3f} wsSem5={sf['ws_mean_sem_knn5']['mean']:.3f} | "
                    f"brA2I={sb['audio->image_R@1']['mean']:.3f}/{sb['image->audio_R@1']['mean']:.3f} | hpR1={sh['new_mod_R@1']['mean']:.3f}",
                    flush=True,
                )
        out["by_d"][str(d)] = d_res
    return out


# ---------------------------------------------------------------------------
# Three Crisp Diagnostics
# ---------------------------------------------------------------------------

def run_diag1_lambda_sweep(flickr: Dict[str, Any], mn40: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Diag 1: lambda in {0.0, 0.1, 0.35, 0.45} on tall/square OrthoSphere-QR vs batch GPA."""
    print("\n=== Diag 1: SUSReg Weight lambda Sweep (Tall/Square OrthoSphere-QR vs GPA) ===", flush=True)
    res: Dict[str, Any] = {}
    for sname, suite, d in [("flickr8k_large", flickr, 1024), ("modelnet40_full", mn40, 768)]:
        s_out: Dict[str, Any] = {"sphere_dim": d, "per_seed": {}, "summary": {}}
        for lam in [0.0, 0.1, 0.35, 0.45]:
            key = f"OrthoSphere-QR (lam={lam:.2f})"
            runs = []
            for s in args.seeds:
                rots, t = _fit_wide_qr_centroid(suite["dims"], suite["train_c"], d, None, None, lam=lam, steps=300, lr=2e-2, batch_size=args.batch_size, seed=s)
                ev = _eval_rots(suite, rots, seed=s, compute_downstream=False)
                ev["train_wall_sec"] = t
                runs.append(ev)
            s_out["per_seed"][key] = runs
            s_out["summary"][key] = aggregate_seed_dicts(runs)
            sm = s_out["summary"][key]
            zs = f" ZS1={sm['mean_zs_Top@1']['mean']:.4f}" if "mean_zs_Top@1" in sm else ""
            print(f"  [{sname:15s} d={d}] {key:28s} | R@1={sm['mean_R@1']['mean']:.4f}±{sm['mean_R@1']['std']:.4f}{zs}", flush=True)

        # GPA reference
        gpa_runs = []
        for s in args.seeds:
            rots, t = _fit_wide_gpa(suite["dims"], suite["train_c"], d, None, None, max_iters=25, tol=1e-4, seed=s)
            ev = _eval_rots(suite, rots, seed=s, compute_downstream=False)
            ev["train_wall_sec"] = t
            gpa_runs.append(ev)
        s_out["per_seed"]["GPA"] = gpa_runs
        s_out["summary"]["GPA"] = aggregate_seed_dicts(gpa_runs)
        sm = s_out["summary"]["GPA"]
        zs = f" ZS1={sm['mean_zs_Top@1']['mean']:.4f}" if "mean_zs_Top@1" in sm else ""
        print(f"  [{sname:15s} d={d}] {'GPA (1975)':28s} | R@1={sm['mean_R@1']['mean']:.4f}±{sm['mean_R@1']['std']:.4f}{zs}", flush=True)
        res[sname] = s_out
    return res


def run_diag2_connectedness(flickr: Dict[str, Any], mn40: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Diag 2: Topological connectedness d = d_m vs d = d_m + 1 for Cayley (SO(d)) and Online (O(d)/St)."""
    import numpy as np
    from orthosphere import OrthoSphereConfig, SphericalAligner

    print("\n=== Diag 2: Topological Connectedness (d = d_m vs d = d_m + 1) ===", flush=True)
    res: Dict[str, Any] = {}
    for sname, suite, d_base in [("flickr8k_large", flickr, 1024), ("modelnet40_full", mn40, 768)]:
        s_out: Dict[str, Any] = {"per_seed": {}, "summary": {}}
        for d in [d_base, d_base + 1]:
            # 1. Cayley (SO(d) — orientation-locked when d == d_m, unlocked when d == d_m + 1!)
            k_cay = f"Cayley (d={d})"
            c_runs = []
            for s in args.seeds:
                t0 = time.perf_counter()
                mdl = SphericalAligner(suite["dims"], sphere_dim=d, parameterization="cayley", init_mode="haar", normalize_inputs=False, seed=s)
                mdl.fit_offline(suite["train_c"], cfg=OrthoSphereConfig(steps=args.steps, lr=1.5e-2, uniformity_weight=0.0, batch_size=args.batch_size, seed=s))
                t_el = time.perf_counter() - t0
                rots = {m: np.asarray(mdl.rotation_matrix(m), dtype=np.float32) for m in suite["modalities"]}
                ev = _eval_rots(suite, rots, seed=s, compute_downstream=False)
                ev["train_wall_sec"] = float(t_el)
                c_runs.append(ev)
            s_out["per_seed"][k_cay] = c_runs
            s_out["summary"][k_cay] = aggregate_seed_dicts(c_runs)

            # 2. Online 1-step NS (same check at d vs d+1)
            k_on = f"Online-NS (d={d})"
            o_runs = []
            for s in args.seeds:
                rots, t_el = _fit_wide_online_gpu(suite["dims"], suite["train_c"], d, None, None, epochs=args.online_epochs, lr=0.06, ortho_lr=0.5, delta_floor=0.5, seed=s)
                ev = _eval_rots(suite, rots, seed=s, compute_downstream=False)
                ev["train_wall_sec"] = t_el
                o_runs.append(ev)
            s_out["per_seed"][k_on] = o_runs
            s_out["summary"][k_on] = aggregate_seed_dicts(o_runs)

            # 3. QR reference at d vs d+1
            k_qr = f"QR (d={d})"
            q_runs = []
            for s in args.seeds:
                rots, t_el = _fit_wide_qr_centroid(suite["dims"], suite["train_c"], d, None, None, lam=0.0, steps=args.steps, lr=2e-2, batch_size=args.batch_size, seed=s)
                ev = _eval_rots(suite, rots, seed=s, compute_downstream=False)
                ev["train_wall_sec"] = t_el
                q_runs.append(ev)
            s_out["per_seed"][k_qr] = q_runs
            s_out["summary"][k_qr] = aggregate_seed_dicts(q_runs)

            for k in (k_cay, k_on, k_qr):
                sm = s_out["summary"][k]
                zs = f" ZS1={sm['mean_zs_Top@1']['mean']:.4f}" if "mean_zs_Top@1" in sm else ""
                print(f"  [{sname:15s}] {k:20s} | R@1={sm['mean_R@1']['mean']:.4f}±{sm['mean_R@1']['std']:.4f}{zs} kNN={sm['mean_intra_knn10']['mean']:.4f}", flush=True)
        res[sname] = s_out
    return res


def run_diag3_mub_vs_haar(flickr: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Diag 3: Real MUB vs Haar-QR initialization (5 seeds, d=256, M=3, synthetic + real PCA-256)."""
    import numpy as np
    from orthosphere import OrthoSphereConfig, SphericalAligner
    from orthosphere.mub import haar_orthonormal, init_modality_rotations, max_cross_coherence

    print("\n=== Diag 3: Real MUB vs Haar-QR Initialization (d=256, M=3, 5 seeds) ===", flush=True)
    d = 256
    seeds5 = [0, 1, 2, 3, 4]
    out: Dict[str, Any] = {}

    # Dataset A: Synthetic 3-mod (d=256, C=32, 16 samples/concept)
    rng_s = np.random.default_rng(77)
    c_lat = l2_normalize_np(rng_s.standard_normal((32, d))).astype(np.float32)
    synth_dims = {"m0": d, "m1": d, "m2": d}
    synth_tr, synth_te = {}, {}
    for m in synth_dims:
        qm = haar_orthonormal(rng_s, d, d).astype(np.float32)
        pm = l2_normalize_np(c_lat @ qm).astype(np.float32)
        synth_tr[m] = np.concatenate([l2_normalize_np(pm[c][None, :] + 0.08 * rng_s.standard_normal((16, d))).astype(np.float32) for c in range(32)], axis=0)
        synth_te[m] = l2_normalize_np(pm + 0.08 * rng_s.standard_normal((32, d))).astype(np.float32)

    # Dataset B: Real Flickr8k-Large PCA-256 (train-only PCA so d_m = d = 256 for all 3 modalities!)
    real_dims = {"image": d, "audio": d, "text": d}
    real_tr, real_te = {}, {}
    for m in real_dims:
        xtr = flickr["train_c"][m].astype(np.float64)
        xte = flickr["test_c"][m].astype(np.float64)
        _, _, vt = np.linalg.svd(xtr, full_matrices=False)
        basis = vt[:d].T
        real_tr[m] = l2_normalize_np(xtr @ basis).astype(np.float32)
        real_te[m] = l2_normalize_np(xte @ basis).astype(np.float32)

    for ds_name, dims, tr, te in [("synthetic_d256", synth_dims, synth_tr, synth_te), ("flickr8k_pca256", real_dims, real_tr, real_te)]:
        ds_out: Dict[str, Any] = {"per_seed": {}, "summary": {}}
        mods = list(dims.keys())
        for init_mode in ("mub", "haar"):
            for regime in ("Online-1ep", "Online-4ep", "QR-Offline"):
                key = f"{regime} ({init_mode.upper()})"
                runs = []
                for s in seeds5:
                    init_rots = init_modality_rotations(dims, d, mode=init_mode, seed=s)
                    # Measure initial max cross-coherence across modality pairs
                    init_coh = float(max_cross_coherence(init_rots))
                    if regime.startswith("Online"):
                        ep = 1 if regime == "Online-1ep" else 4
                        rots, t_el = _fit_wide_online_gpu(dims, tr, d, None, None, epochs=ep, lr=0.06, ortho_lr=0.5, delta_floor=0.5, seed=s, init_override=init_rots)
                    else:
                        t0 = time.perf_counter()
                        mdl = SphericalAligner(dims, sphere_dim=d, parameterization="qr", init_mode=init_mode, normalize_inputs=False, seed=s)
                        mdl.fit_offline(tr, cfg=OrthoSphereConfig(steps=200, lr=2e-2, uniformity_weight=0.0, batch_size=128, seed=s))
                        t_el = time.perf_counter() - t0
                        rots = {m: np.asarray(mdl.rotation_matrix(m), dtype=np.float32) for m in mods}
                    z_te = _project_dict(rots, te)
                    r1s = [instance_retrieval_metrics(z_te[a], z_te[b], ks=(1,))["R@1"] for a in mods for b in mods if a != b]
                    r5s = [instance_retrieval_metrics(z_te[a], z_te[b], ks=(5,))["R@5"] for a in mods for b in mods if a != b]
                    runs.append({"mean_R@1": float(np.mean(r1s)), "mean_R@5": float(np.mean(r5s)), "init_max_coherence": init_coh, "train_wall_sec": float(t_el)})
                ds_out["per_seed"][key] = runs
                ds_out["summary"][key] = aggregate_seed_dicts(runs)
                sm = ds_out["summary"][key]
                print(
                    f"  [{ds_name:15s}] {key:22s} | R@1={sm['mean_R@1']['mean']:.4f}±{sm['mean_R@1']['std']:.4f} "
                    f"R@5={sm['mean_R@5']['mean']:.4f} init_coh={sm['init_max_coherence']['mean']:.4f}",
                    flush=True,
                )
        out[ds_name] = ds_out
    return out


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=30.0)
    if not (status.available and status.idle):
        raise RuntimeError(f"GPU safety abort: {status.reason}")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    sys.path.insert(0, str(Path(args.orthosphere_src).resolve()))

    import jax
    from run_public_benchmarks import _load_suite

    print(f"[suite_a] GPU={status.name}, JAX backend={jax.default_backend()}", flush=True)
    t0 = time.perf_counter()

    flickr = _load_suite(args.flickr_cache)
    mn40 = _load_suite(args.modelnet_cache)

    payload = {
        "hardware": {"gpu_name": status.name, "jax_backend": jax.default_backend()},
        "config": {
            "seeds": list(args.seeds),
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "online_epochs": int(args.online_epochs),
        },
        "wide_sweep_flickr8k_large": run_wide_sweep_suite(flickr, [128, 256, 384, 512, 768, 1024], args),
        "wide_sweep_modelnet40_full": run_wide_sweep_suite(mn40, [128, 256, 384, 768], args),
        "diag1_lambda_sweep": run_diag1_lambda_sweep(flickr, mn40, args),
        "diag2_connectedness_d_plus_1": run_diag2_connectedness(flickr, mn40, args),
        "diag3_mub_vs_haar": run_diag3_mub_vs_haar(flickr, args),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize(payload), indent=2, allow_nan=False))
    print(f"\n[suite_a] Saved {out_path} in {payload['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
