#!/usr/bin/env python3
"""Suite B: Realistic Asynchronous, Sparse-Label, Distractor-Rich Continual Streaming (RTX A6000).

Produces `results/gpu_async_streaming.json` (strict RFC JSON, n=3 seeds, mean + std):
  Part 1: ModelNet40-Full (9,840/2,468, 40 classes, 8 sequential 5-class tasks,
          raw UNCENTERED embeddings, ZERO replay buffer):
    - Every tick activates 2 of 3 sensory modalities ({rgb, depth, pointcloud}) asynchronously.
    - `text` label arrives on only 20% of ticks (80% unlabeled).
    - On 20% of ticks, 1 active sensory modality is replaced by an unpaired distractor from a
      random wrong class (with reliability_mask=0.0; No-CoLoc ablation ignores reliability_mask).
    - 11 fair, non-strawman methods (all hyperparams + buffer_samples explicitly logged):
        1. OrthoSphere-Online (Full, d=768)
        2. OrthoSphere-Online (Wide, d=256)
        3. Online-Landing (Backprop-Free, d=768)         [Ablin & Peyre skew tangent + cubic landing]
        4. Online-GPA (CumCov + Periodic SVD, K=50)
        5. Online-GPA (Novelty-Gated + CumCov + SVD, K=50)
        6. Online-Contrastive (1-Sample, Zero Queue)     [buffer_samples=0]
        7. Online-Contrastive (Queue=64)                 [buffer_samples=64]
        8. OrthoSphere-Online (No-CoLoc)
        9. OrthoSphere-Online (No-Consolidation)
       10. OrthoSphere-Online (No-Centering)
       11. OrthoSphere-Online (No-ORTHO)

  Part 2: Flickr8k-Large (6,000/1,000, 1024/768/1024, raw UNCENTERED, 3 seeds):
    - Sparse-text (20% text) + distractor (20%) streaming check across core methods.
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
    p = argparse.ArgumentParser(description="Suite B: Asynchronous Sparse-Label Distractor Streaming on RTX A6000")
    p.add_argument("--modelnet-cache", type=str, default="/data/orthosphere/cache/modelnet40_full_768.npz")
    p.add_argument("--flickr-cache", type=str, default="/data/orthosphere/cache/flickr8k_large.npz")
    p.add_argument("--orthosphere-src", type=str, default="/data/orthosphere/code/src")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/gpu_async_streaming.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--text-rate", type=float, default=0.20)
    p.add_argument("--distractor-rate", type=float, default=0.20)
    p.add_argument("--gpa-svd-period", type=int, default=50)
    return p.parse_args()


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def _init_stiefel_any(rng: "np.random.Generator", d: int, dm: int) -> "np.ndarray":
    import numpy as np
    from orthosphere.mub import haar_orthonormal

    if d >= dm:
        return haar_orthonormal(rng, d, dm).astype(np.float32)
    return haar_orthonormal(rng, dm, d).T.astype(np.float32)


def _polar_svd_safe(mat: "np.ndarray") -> "np.ndarray":
    """Exact polar factor U V^T for any (d, d_m) with gesvd fallback for rank-deficient inputs."""
    import numpy as np
    from scipy.linalg import svd as scipy_svd

    a = np.asarray(mat, dtype=np.float64)
    try:
        u, _, vt = np.linalg.svd(a, full_matrices=False)
    except np.linalg.LinAlgError:
        u, _, vt = scipy_svd(a, full_matrices=False, lapack_driver="gesvd")
    return (u @ vt).astype(np.float32)


def _project_causal(
    rots: Mapping[str, "np.ndarray"],
    means: Mapping[str, "np.ndarray"],
    mean_init: Mapping[str, bool],
    use_centering: bool,
    xs_raw: Mapping[str, "np.ndarray"],
) -> Dict[str, "np.ndarray"]:
    """Causally center (using online learned running mean) and project onto S^{d-1}."""
    import numpy as np

    out: Dict[str, np.ndarray] = {}
    for m, rm in rots.items():
        if m not in xs_raw:
            continue
        arr = np.asarray(xs_raw[m], dtype=np.float64)
        if use_centering and mean_init.get(m, False):
            arr = arr - np.asarray(means[m], dtype=np.float64)[None, :]
        arr_u = l2_normalize_np(arr)
        out[m] = l2_normalize_np(arr_u @ np.asarray(rm, dtype=np.float64).T).astype(np.float32)
    return out


def _within_sense_1nn(
    z_train: Mapping[str, "np.ndarray"],
    y_train: "np.ndarray",
    z_test: Mapping[str, "np.ndarray"],
    y_test: "np.ndarray",
    modalities: Sequence[str] = ("rgb", "depth", "pointcloud"),
) -> Dict[str, float]:
    import numpy as np

    out: Dict[str, float] = {}
    vals = []
    for m in modalities:
        tr = l2_normalize_np(z_train[m])
        te = l2_normalize_np(z_test[m])
        sim = te @ tr.T
        pred = y_train[np.argmax(sim, axis=1)]
        acc = float(np.mean(pred == y_test))
        out[f"ws_{m}_1nn"] = acc
        vals.append(acc)
    out["ws_mean_1nn"] = float(np.mean(vals))
    return out


# ---------------------------------------------------------------------------
# Stream Generators (Exact Identical Per-Seed Tick Streams Across Methods)
# ---------------------------------------------------------------------------

def _build_modelnet_async_stream(
    train_raw: Mapping[str, "np.ndarray"],
    train_labels: "np.ndarray",
    text_rate: float,
    distractor_rate: float,
    seed: int,
) -> Tuple[List[List[int]], List[Dict[str, "np.ndarray"]]]:
    """Build 8 sequential 5-class task chunks with asynchronous 2-of-3 sensory sampling,
    20% sparse text labels, and 20% unpaired cross-class distractors.
    """
    import numpy as np

    rng = np.random.default_rng(seed + 1000)
    sensory = ("rgb", "depth", "pointcloud")
    all_mods = ("rgb", "depth", "pointcloud", "text")
    n_total = len(train_labels)

    class_order = rng.permutation(40)
    tasks = [class_order[t * 5 : (t + 1) * 5].tolist() for t in range(8)]

    task_chunks: List[Dict[str, np.ndarray]] = []
    for task_classes in tasks:
        mask = np.isin(train_labels, task_classes)
        idxs = np.where(mask)[0]
        rng.shuffle(idxs)
        n_t = len(idxs)

        x_chunk = {m: train_raw[m][idxs].astype(np.float32).copy() for m in all_mods}
        pres = {m: np.zeros((n_t,), dtype=np.float32) for m in all_mods}
        rel = {m: np.ones((n_t,), dtype=np.float32) for m in all_mods}

        # Pick 2 of 3 sensory modalities per tick
        drop_choice = rng.integers(0, 3, size=n_t)
        for m_i, m in enumerate(sensory):
            pres[m] = (drop_choice != m_i).astype(np.float32)
        # Sparse text labels (20% of ticks)
        pres["text"] = (rng.random(n_t) < text_rate).astype(np.float32)

        # Unpaired distractor on 20% of ticks: corrupt one active sensory modality with wrong class
        is_dist = rng.random(n_t) < distractor_rate
        dist_ticks = np.where(is_dist)[0]
        for ti in dist_ticks:
            active_s = [m for m in sensory if pres[m][ti] > 0.5]
            m_corrupt = active_s[int(rng.integers(0, len(active_s)))]
            true_c = int(train_labels[idxs[ti]])
            # Draw random training sample from a different class
            j = int(rng.integers(0, n_total))
            while int(train_labels[j]) == true_c:
                j = int(rng.integers(0, n_total))
            x_chunk[m_corrupt][ti] = train_raw[m_corrupt][j]
            rel[m_corrupt][ti] = 0.0

        task_chunks.append({"x": x_chunk, "pres": pres, "rel": rel, "n": n_t})
    return tasks, task_chunks


def _build_flickr_async_stream(
    train_raw: Mapping[str, "np.ndarray"],
    text_rate: float,
    distractor_rate: float,
    seed: int,
) -> Dict[str, Any]:
    """Build 1-pass asynchronous sparse-text + distractor stream on Flickr8k-Large."""
    import numpy as np

    rng = np.random.default_rng(seed + 2000)
    mods = ("image", "audio", "text")
    n_total = len(train_raw["image"])
    order = rng.permutation(n_total)

    x_chunk = {m: train_raw[m][order].astype(np.float32).copy() for m in mods}
    pres = {
        "image": np.ones((n_total,), dtype=np.float32),
        "audio": np.ones((n_total,), dtype=np.float32),
        "text": (rng.random(n_total) < text_rate).astype(np.float32),
    }
    rel = {m: np.ones((n_total,), dtype=np.float32) for m in mods}

    # On 20% of ticks, replace image or audio with an unpaired random sample
    dist_ticks = np.where(rng.random(n_total) < distractor_rate)[0]
    for ti in dist_ticks:
        m_c = "audio" if rng.random() < 0.5 else "image"
        j = int(rng.integers(0, n_total - 1))
        if j >= int(order[ti]):
            j += 1
        x_chunk[m_c][ti] = train_raw[m_c][j]
        rel[m_c][ti] = 0.0
    return {"x": x_chunk, "pres": pres, "rel": rel, "n": n_total}


# ---------------------------------------------------------------------------
# GPU-Accelerated Streaming Learners (JAX lax.scan, Exact 1-Sample Semantics)
# ---------------------------------------------------------------------------

def _make_jax_stream_runner(
    modalities: Tuple[str, ...],
    dims: Mapping[str, int],
    sphere_dim: int,
    rule: str,
    cfg: Mapping[str, Any],
):
    """Build a JIT-compiled chunk runner for exact 1-sample streaming on GPU.

    Supported rules:
      - "orthosphere"   : local LOO delta + tall/wide 1-step NS (or no-ortho)
      - "landing"       : Ablin & Peyre backprop-free skew tangent Psi(R)R + cubic landing
      - "gpa_accum"     : cumulative cross-covariance accumulation (SVD run between chunks)
      - "contrastive_0" : 1-sample zero-queue cosine pull SGD (buffer_samples=0)
      - "contrastive_q" : online InfoNCE SGD with recency queue (buffer_samples=queue_size)
    """
    import jax
    import jax.numpy as jnp
    from orthosphere.loss import EPS

    use_centering = bool(cfg.get("use_centering", True))
    centering_ema = float(cfg.get("centering_ema", 0.02))
    use_coloc = bool(cfg.get("use_coloc_gating", True))
    use_consol = bool(cfg.get("use_novelty_consolidation", False))
    use_ortho = bool(cfg.get("use_ortho", True))
    align_lr = float(cfg.get("align_lr", 0.08))
    ortho_lr = float(cfg.get("ortho_lr", 0.5))
    delta_floor = float(cfg.get("delta_floor", 0.5))
    landing_lr = float(cfg.get("landing_lr", 0.16))
    landing_lam = float(cfg.get("landing_lambda", 0.5))
    vigilance = float(cfg.get("vigilance", 0.45))
    proto_lr = float(cfg.get("proto_lr", 0.05))
    consol_ticks = float(cfg.get("consolidation_ticks", 60.0))
    contr_lr = float(cfg.get("contrastive_lr", 0.04))
    inv_temp = 1.0 / float(cfg.get("temperature", 0.15))
    q_size = int(cfg.get("queue_size", 64))
    is_tall = {m: (sphere_dim >= dims[m]) for m in modalities}
    pairs = [(modalities[i], modalities[j]) for i in range(len(modalities)) for j in range(i + 1, len(modalities))]

    @jax.jit
    def run_chunk(state, x_seq, pres_seq, rel_seq):
        def body(st, inp):
            rots, means, minit, protos, occ, exp, prev_new, covs, q_buf, q_ptr, q_len, l1_acc, act_acc = st
            x_t, p_t, r_t = inp

            # 1. Causal online EMA mean-centering + unit normalization
            new_means = {}
            new_minit = {}
            xu = {}
            y_raw = {}
            y_norm = {}
            zu = {}
            valid_obs = {}

            for m in modalities:
                pm = p_t[m] > 0.5
                xm = x_t[m]
                if use_centering:
                    first = pm & (~minit[m])
                    upd = pm & minit[m]
                    mm = jnp.where(
                        first,
                        xm,
                        jnp.where(upd, (1.0 - centering_ema) * means[m] + centering_ema * xm, means[m]),
                    )
                    mi = minit[m] | pm
                    vm = jnp.where(mi, xm - mm, xm)
                else:
                    mm = means[m]
                    mi = minit[m]
                    vm = xm
                new_means[m] = mm
                new_minit[m] = mi
                vn = jnp.sqrt(jnp.dot(vm, vm) + 1e-16)
                v_ok = pm & (vn > 1e-6)
                xum = jnp.where(v_ok, vm / jnp.maximum(vn, 1e-6), jnp.zeros_like(vm))
                ym = rots[m] @ xum
                yn = jnp.sqrt(jnp.dot(ym, ym) + EPS * EPS)
                zum = ym / yn
                xu[m] = xum
                y_raw[m] = ym
                y_norm[m] = yn
                zu[m] = zum
                valid_obs[m] = v_ok

            n_valid = sum(valid_obs[m].astype(jnp.float32) for m in modalities)
            has_obs = n_valid > 0.5

            # 2. ART prototype novelty-gated consolidation (prev_new)
            if use_consol:
                plastic = jnp.clip(prev_new, 0.0, 1.0)
                c_sum = sum(jnp.where(valid_obs[m], zu[m], jnp.zeros((sphere_dim,), dtype=jnp.float32)) for m in modalities)
                c_vec = c_sum / jnp.sqrt(jnp.dot(c_sum, c_sum) + EPS * EPS)

                scores = jnp.where(occ, protos @ c_vec, -2.0)
                best_idx = jnp.argmax(scores)
                best_score = scores[best_idx]
                matched = has_obs & (best_score >= vigilance)

                free_avail = jnp.any(~occ)
                free_idx = jnp.argmax(~occ)
                allocated = has_obs & (~matched) & free_avail

                w_exp = exp[best_idx]
                nov_match = jnp.maximum(0.0, 1.0 - w_exp)
                p_upd = protos[best_idx] + (proto_lr * nov_match) * (c_vec - protos[best_idx])
                p_upd = p_upd / jnp.sqrt(jnp.dot(p_upd, p_upd) + EPS * EPS)
                exp_upd = jnp.minimum(1.0, w_exp + 1.0 / consol_ticks)

                protos_m = protos.at[best_idx].set(p_upd)
                exp_m = exp.at[best_idx].set(exp_upd)

                protos_a = protos.at[free_idx].set(c_vec)
                occ_a = occ.at[free_idx].set(True)
                exp_a = exp.at[free_idx].set(1.0 / consol_ticks)

                new_protos = jnp.where(matched, protos_m, jnp.where(allocated, protos_a, protos))
                new_occ = jnp.where(matched, occ, jnp.where(allocated, occ_a, occ))
                new_exp = jnp.where(matched, exp_m, jnp.where(allocated, exp_a, exp))
                next_prev_new = jnp.where(matched, nov_match, jnp.where(allocated, 1.0, 0.0))
            else:
                plastic = jnp.asarray(1.0, dtype=jnp.float32)
                new_protos, new_occ, new_exp, next_prev_new = protos, occ, exp, prev_new

            # 3. Co-localization / reliability gating
            elig = {}
            for m in modalities:
                if use_coloc:
                    elig[m] = valid_obs[m] & (r_t[m] >= 0.5)
                else:
                    elig[m] = valid_obs[m]
            n_elig = sum(elig[m].astype(jnp.float32) for m in modalities)
            can_update = (n_elig >= 1.5) & (plastic > 0.02)

            new_rots = dict(rots)
            new_covs = dict(covs)
            new_q_buf = dict(q_buf)
            new_q_ptr = dict(q_ptr)
            new_q_len = dict(q_len)
            tick_l1 = jnp.asarray(0.0, dtype=jnp.float32)

            if rule in ("orthosphere", "landing", "gpa_accum"):
                z_elig_sum = sum(
                    jnp.where(elig[m], zu[m], jnp.zeros((sphere_dim,), dtype=jnp.float32)) for m in modalities
                )
                for m in modalities:
                    loo = z_elig_sum - jnp.where(elig[m], zu[m], jnp.zeros((sphere_dim,), dtype=jnp.float32))
                    loo_n = jnp.sqrt(jnp.dot(loo, loo) + 1e-16)
                    do_m = can_update & elig[m] & (loo_n > 1e-6)
                    target = loo / jnp.maximum(loo_n, 1e-6)

                    if rule == "orthosphere":
                        denom = jnp.dot(xu[m], xu[m]) + delta_floor
                        r_c = rots[m] + (align_lr * plastic / denom) * jnp.outer(target - y_raw[m], xu[m])
                        if use_ortho:
                            if is_tall[m]:
                                r_c = r_c + ortho_lr * (r_c - r_c @ (r_c.T @ r_c))
                            else:
                                r_c = r_c + ortho_lr * (r_c - (r_c @ r_c.T) @ r_c)
                        r_next = jnp.where(do_m, r_c, rots[m])
                        tick_l1 = tick_l1 + jnp.sum(jnp.abs(r_next - rots[m]))
                        new_rots[m] = r_next

                    elif rule == "landing":
                        # Ablin & Peyre backprop-free Stiefel Landing:
                        # G = e x^T, e = (R x - target)/(||x||^2 + phi)
                        # Psi(R) R = 0.5 * (e (y^T R) - y (e^T R))  [exact O(d d_m) tangent step]
                        # N(R)     = landing_lam * R (R^T R - I)     [cubic landing restoring field]
                        denom = jnp.dot(xu[m], xu[m]) + delta_floor
                        e_vec = (y_raw[m] - target) / denom
                        rm = rots[m]
                        ym = y_raw[m]
                        psi_r = 0.5 * (jnp.outer(e_vec, ym @ rm) - jnp.outer(ym, e_vec @ rm))
                        if is_tall[m]:
                            rest = rm @ (rm.T @ rm) - rm
                        else:
                            rest = (rm @ rm.T) @ rm - rm
                        r_c = rm - (landing_lr * plastic) * psi_r - landing_lam * rest
                        r_next = jnp.where(do_m, r_c, rm)
                        tick_l1 = tick_l1 + jnp.sum(jnp.abs(r_next - rm))
                        new_rots[m] = r_next

                    elif rule == "gpa_accum":
                        c_c = covs[m] + plastic * jnp.outer(target, xu[m])
                        new_covs[m] = jnp.where(do_m, c_c, covs[m])

            elif rule == "contrastive_0":
                # 1-sample zero-queue cosine pull SGD (buffer_samples=0, unconstrained W_m)
                grads = {m: jnp.zeros_like(rots[m]) for m in modalities}
                n_pairs_act = jnp.asarray(0.0, dtype=jnp.float32)
                for mi, mj in pairs:
                    p_act = (elig[mi] & elig[mj]).astype(jnp.float32)
                    n_pairs_act = n_pairs_act + p_act
                    # d(1 - z_i . z_j)/dz_i = -z_j; chain through L2 norm
                    for src, dst in ((mi, mj), (mj, mi)):
                        gz = -zu[dst]
                        gy = (gz - jnp.dot(gz, zu[src]) * zu[src]) / y_norm[src]
                        grads[src] = grads[src] + p_act * jnp.outer(gy, xu[src])
                scale = contr_lr / jnp.maximum(n_pairs_act, 1.0)
                for m in modalities:
                    do_m = can_update & elig[m] & (n_pairs_act > 0.5)
                    r_c = rots[m] - scale * grads[m]
                    r_next = jnp.where(do_m, r_c, rots[m])
                    tick_l1 = tick_l1 + jnp.sum(jnp.abs(r_next - rots[m]))
                    new_rots[m] = r_next

            elif rule == "contrastive_q":
                # Online InfoNCE SGD with recency queue (buffer_samples=q_size)
                grads = {m: jnp.zeros_like(rots[m]) for m in modalities}
                n_pairs_act = jnp.asarray(0.0, dtype=jnp.float32)
                idx_q = jnp.arange(q_size, dtype=jnp.int32)
                for mi, mj in pairs:
                    p_act = (elig[mi] & elig[mj]).astype(jnp.float32)
                    n_pairs_act = n_pairs_act + p_act
                    for src, dst in ((mi, mj), (mj, mi)):
                        pos_logit = inv_temp * jnp.dot(zu[dst], zu[src])
                        neg_logits = inv_temp * (q_buf[dst] @ zu[src])
                        valid_neg = idx_q < q_len[dst]
                        neg_logits = jnp.where(valid_neg, neg_logits, -1e9)
                        all_logits = jnp.concatenate([pos_logit[None], neg_logits], axis=0)
                        all_logits = all_logits - jnp.max(all_logits)
                        exps = jnp.exp(all_logits)
                        probs = exps / jnp.sum(exps)
                        exp_k = probs[0] * zu[dst] + jnp.sum(probs[1:, None] * q_buf[dst], axis=0)
                        gz = inv_temp * (exp_k - zu[dst])
                        gy = (gz - jnp.dot(gz, zu[src]) * zu[src]) / y_norm[src]
                        grads[src] = grads[src] + p_act * jnp.outer(gy, xu[src])
                scale = contr_lr / jnp.maximum(n_pairs_act, 1.0)
                for m in modalities:
                    do_m = can_update & elig[m] & (n_pairs_act > 0.5)
                    r_c = rots[m] - scale * grads[m]
                    r_next = jnp.where(do_m, r_c, rots[m])
                    tick_l1 = tick_l1 + jnp.sum(jnp.abs(r_next - rots[m]))
                    new_rots[m] = r_next
                    # Push current z_m to ring buffer if eligible & active
                    buf_upd = q_buf[m].at[q_ptr[m]].set(zu[m])
                    new_q_buf[m] = jnp.where(do_m, buf_upd, q_buf[m])
                    new_q_ptr[m] = jnp.where(do_m, (q_ptr[m] + 1) % q_size, q_ptr[m])
                    new_q_len[m] = jnp.where(do_m, jnp.minimum(q_size, q_len[m] + 1), q_len[m])

            new_l1 = l1_acc + tick_l1
            new_act = act_acc + can_update.astype(jnp.int32)
            new_st = (
                new_rots,
                new_means,
                new_minit,
                new_protos,
                new_occ,
                new_exp,
                next_prev_new,
                new_covs,
                new_q_buf,
                new_q_ptr,
                new_q_len,
                new_l1,
                new_act,
            )
            return new_st, None

        final_st, _ = jax.lax.scan(body, state, (x_seq, pres_seq, rel_seq))
        return final_st

    return run_chunk


def _init_stream_state(
    modalities: Tuple[str, ...],
    dims: Mapping[str, int],
    sphere_dim: int,
    num_prototypes: int,
    queue_size: int,
    seed: int,
):
    import jax.numpy as jnp
    import numpy as np

    rng = np.random.default_rng(seed)
    rots = {m: jnp.asarray(_init_stiefel_any(rng, sphere_dim, dims[m]), dtype=jnp.float32) for m in modalities}
    means = {m: jnp.zeros((dims[m],), dtype=jnp.float32) for m in modalities}
    minit = {m: jnp.asarray(False) for m in modalities}
    protos = jnp.zeros((num_prototypes, sphere_dim), dtype=jnp.float32)
    occ = jnp.zeros((num_prototypes,), dtype=jnp.bool_)
    exp = jnp.zeros((num_prototypes,), dtype=jnp.float32)
    prev_new = jnp.asarray(1.0, dtype=jnp.float32)
    # Initialize cumulative covariance at 1.0 * R_0 for well-conditioned initial polar SVD
    covs = {m: rots[m] for m in modalities}
    q_buf = {m: jnp.zeros((queue_size, sphere_dim), dtype=jnp.float32) for m in modalities}
    q_ptr = {m: jnp.asarray(0, dtype=jnp.int32) for m in modalities}
    q_len = {m: jnp.asarray(0, dtype=jnp.int32) for m in modalities}
    l1_acc = jnp.asarray(0.0, dtype=jnp.float32)
    act_acc = jnp.asarray(0, dtype=jnp.int32)
    return (rots, means, minit, protos, occ, exp, prev_new, covs, q_buf, q_ptr, q_len, l1_acc, act_acc)


def _retract_gpa_state(state, modalities: Tuple[str, ...]):
    """Run periodic polar SVD on cumulative covariances and record exact L1 delta."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    rots, means, minit, protos, occ, exp, prev_new, covs, q_buf, q_ptr, q_len, l1_acc, act_acc = state
    new_rots = {}
    delta_l1 = 0.0
    for m in modalities:
        cm = covs[m]
        u, _, vt = jnp.linalg.svd(cm, full_matrices=False)
        r_gpu = u @ vt
        if bool(jnp.all(jnp.isfinite(r_gpu))):
            r_new = r_gpu
        else:
            r_new = jnp.asarray(_polar_svd_safe(np.asarray(cm)), dtype=jnp.float32)
        delta_l1 += float(jnp.sum(jnp.abs(r_new - rots[m])))
        new_rots[m] = r_new
    new_l1 = l1_acc + jnp.asarray(delta_l1, dtype=jnp.float32)
    return (new_rots, means, minit, protos, occ, exp, prev_new, covs, q_buf, q_ptr, q_len, new_l1, act_acc)


def _extract_state_np(state, modalities: Tuple[str, ...]):
    import numpy as np

    rots, means, minit, _, occ, _, _, _, _, _, _, l1_acc, act_acc = state
    rots_np = {m: np.asarray(rots[m], dtype=np.float32) for m in modalities}
    means_np = {m: np.asarray(means[m], dtype=np.float32) for m in modalities}
    minit_np = {m: bool(minit[m]) for m in modalities}
    return rots_np, means_np, minit_np, float(l1_acc), int(act_acc), int(np.sum(np.asarray(occ)))


# ---------------------------------------------------------------------------
# Suite B Part 1: ModelNet40-Full Asynchronous 8-Task Continual Streaming
# ---------------------------------------------------------------------------

def run_modelnet_async_streaming(args: argparse.Namespace) -> Dict[str, Any]:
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
    n_test = len(test_labels)

    # Raw frozen within-sense 1-NN reference (both raw uncentered and offline centered)
    raw_1nn_uncentered = _within_sense_1nn(train_raw, train_labels, test_raw, test_labels, sensory)
    train_c = {m: train_raw[m] - train_raw[m].mean(0, keepdims=True) for m in sensory}
    test_c = {m: test_raw[m] - train_raw[m].mean(0, keepdims=True) for m in sensory}
    raw_1nn_centered = _within_sense_1nn(train_c, train_labels, test_c, test_labels, sensory)

    print(
        f"\n=== Suite B Part 1: ModelNet40-Full Async Continual Streaming "
        f"(N={n_train}/{n_test}, dims={dims}, text_rate={args.text_rate}, distractor_rate={args.distractor_rate}) ===",
        flush=True,
    )
    print(f"  Raw frozen within-sense 1-NN: uncentered={raw_1nn_uncentered['ws_mean_1nn']:.4f}, centered={raw_1nn_centered['ws_mean_1nn']:.4f}", flush=True)

    # Shared default hygiene hyperparameters (explicitly logged in JSON!)
    base_hygiene = {
        "align_lr": 0.08,
        "ortho_lr": 0.5,
        "delta_floor": 0.5,
        "centering_ema": 0.02,
        "num_prototypes": 512,
        "vigilance": 0.30,
        "proto_lr": 0.05,
        "consolidation_ticks": 80.0,
    }

    method_specs: List[Tuple[str, str, int, Dict[str, Any]]] = [
        (
            "OrthoSphere-Online (Full, d=768)",
            "orthosphere",
            768,
            {**base_hygiene, "use_ortho": True, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": True, "buffer_samples": 0},
        ),
        (
            "OrthoSphere-Online (Wide, d=256)",
            "orthosphere",
            256,
            {**base_hygiene, "use_ortho": True, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": True, "buffer_samples": 0},
        ),
        (
            "Online-Landing (Backprop-Free, d=768)",
            "landing",
            768,
            {**base_hygiene, "landing_lr": 0.16, "landing_lambda": 0.5, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": True, "buffer_samples": 0},
        ),
        (
            "Online-GPA (CumCov + Periodic SVD, K=50)",
            "gpa_accum",
            768,
            {**base_hygiene, "svd_period": args.gpa_svd_period, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0},
        ),
        (
            "Online-GPA (Novelty-Gated + CumCov + SVD, K=50)",
            "gpa_accum",
            768,
            {**base_hygiene, "svd_period": args.gpa_svd_period, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": True, "buffer_samples": 0},
        ),
        (
            "Online-Contrastive (1-Sample, Zero Queue)",
            "contrastive_0",
            768,
            {"contrastive_lr": 0.04, "loss": "1_minus_cosine_positive_only", "centering_ema": 0.02, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0},
        ),
        (
            "Online-Contrastive (Queue=64)",
            "contrastive_q",
            768,
            {"contrastive_lr": 0.04, "temperature": 0.15, "queue_size": 64, "centering_ema": 0.02, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 64},
        ),
        (
            "OrthoSphere-Online (No-CoLoc)",
            "orthosphere",
            768,
            {**base_hygiene, "use_ortho": True, "use_centering": True, "use_coloc_gating": False, "use_novelty_consolidation": True, "buffer_samples": 0},
        ),
        (
            "OrthoSphere-Online (No-Consolidation)",
            "orthosphere",
            768,
            {**base_hygiene, "use_ortho": True, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0},
        ),
        (
            "OrthoSphere-Online (No-Centering)",
            "orthosphere",
            768,
            {**base_hygiene, "use_ortho": True, "use_centering": False, "use_coloc_gating": True, "use_novelty_consolidation": True, "buffer_samples": 0},
        ),
        (
            "OrthoSphere-Online (No-ORTHO)",
            "orthosphere",
            768,
            {**base_hygiene, "use_ortho": False, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": True, "buffer_samples": 0},
        ),
    ]

    # Pre-build exact identical per-seed streams so every method sees the exact same ticks
    seed_streams = {
        s: _build_modelnet_async_stream(train_raw, train_labels, args.text_rate, args.distractor_rate, s)
        for s in args.seeds
    }

    per_seed: Dict[str, List[Dict[str, float]]] = {}
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    hyperparams_log: Dict[str, Dict[str, Any]] = {}

    for mname, rule, d, mcfg in method_specs:
        hyperparams_log[mname] = {"rule": rule, "sphere_dim": d, **mcfg}
        runner = _make_jax_stream_runner(mods, dims, d, rule, mcfg)
        q_size = int(mcfg.get("queue_size", 4))
        n_proto = int(mcfg.get("num_prototypes", 200))
        use_cen = bool(mcfg.get("use_centering", True))
        svd_k = int(mcfg.get("svd_period", args.gpa_svd_period))

        runs: List[Dict[str, float]] = []
        for s in args.seeds:
            tasks, task_chunks = seed_streams[s]
            state = _init_stream_state(mods, dims, d, n_proto, q_size, seed=s)

            # Warmup compile on 1-tick slice outside timing on seed 0? No, keep pure wall-time or warm up once.
            if s == args.seeds[0]:
                c0 = task_chunks[0]
                _w_st = runner(
                    state,
                    {m: jnp.asarray(c0["x"][m][:2]) for m in mods},
                    {m: jnp.asarray(c0["pres"][m][:2]) for m in mods},
                    {m: jnp.asarray(c0["rel"][m][:2]) for m in mods},
                )
                jax.block_until_ready(_w_st[0])
                state = _init_stream_state(mods, dims, d, n_proto, q_size, seed=s)

            acc_mat = np.zeros((8, 8), dtype=np.float64)
            t_stream_total = 0.0

            for t_idx, chunk in enumerate(task_chunks):
                t0 = time.perf_counter()
                n_t = chunk["n"]
                if rule == "gpa_accum":
                    # Run K-tick GPU accumulation subchunks, then exact polar SVD every K ticks
                    for start in range(0, n_t, svd_k):
                        end = min(start + svd_k, n_t)
                        x_sub = {m: jnp.asarray(chunk["x"][m][start:end]) for m in mods}
                        p_sub = {m: jnp.asarray(chunk["pres"][m][start:end]) for m in mods}
                        r_sub = {m: jnp.asarray(chunk["rel"][m][start:end]) for m in mods}
                        state = runner(state, x_sub, p_sub, r_sub)
                        state = _retract_gpa_state(state, mods)
                else:
                    x_sub = {m: jnp.asarray(chunk["x"][m]) for m in mods}
                    p_sub = {m: jnp.asarray(chunk["pres"][m]) for m in mods}
                    r_sub = {m: jnp.asarray(chunk["rel"][m]) for m in mods}
                    state = runner(state, x_sub, p_sub, r_sub)
                jax.block_until_ready(state[0])
                t_stream_total += time.perf_counter() - t0

                # Evaluate zero-shot Top@1 on each seen task j <= t_idx against all 40 class text prototypes
                rots_np, means_np, minit_np, _, _, _ = _extract_state_np(state, mods)
                z_te = _project_causal(rots_np, means_np, minit_np, use_cen, test_raw)
                z_proto = _project_causal({"text": rots_np["text"]}, means_np, minit_np, use_cen, {"text": class_text_raw})["text"]

                for j in range(t_idx + 1):
                    t_mask = np.isin(test_labels, tasks[j])
                    j_accs = [
                        class_zeroshot_metrics(z_te[sm][t_mask], test_labels[t_mask], z_proto, ks=(1,))["Top@1"]
                        for sm in sensory
                    ]
                    acc_mat[t_idx, j] = float(np.mean(j_accs))

            # Final comprehensive evaluation after all 8 tasks
            rots_np, means_np, minit_np, tot_l1, act_ticks, n_occ = _extract_state_np(state, mods)
            z_tr = _project_causal(rots_np, means_np, minit_np, use_cen, train_raw)
            z_te = _project_causal(rots_np, means_np, minit_np, use_cen, test_raw)
            z_proto = _project_causal({"text": rots_np["text"]}, means_np, minit_np, use_cen, {"text": class_text_raw})["text"]

            zs_by_mod = {}
            for sm in sensory:
                cr = class_zeroshot_metrics(z_te[sm], test_labels, z_proto, ks=(1, 5))
                zs_by_mod[f"{sm}_to_text_Top@1"] = cr["Top@1"]
                zs_by_mod[f"{sm}_to_text_Top@5"] = cr["Top@5"]
            final_avg_zs = float(np.mean([zs_by_mod[f"{sm}_to_text_Top@1"] for sm in sensory]))
            forgetting = float(np.mean([np.max(acc_mat[j:, j]) - acc_mat[7, j] for j in range(7)]))

            ws = _within_sense_1nn(z_tr, train_labels, z_te, test_labels, sensory)
            knns = [
                intra_modal_geometry_preservation(test_c[sm], z_te[sm], k=10, max_pairs=600, seed=s)["knn10_recall"]
                for sm in sensory
            ]
            o_err = float(np.mean([orthogonality_error(rots_np[m]) for m in mods]))

            row: Dict[str, float] = {
                "final_avg_zs_Top@1": final_avg_zs,
                "pc_to_text_Top@1": zs_by_mod["pointcloud_to_text_Top@1"],
                "rgb_to_text_Top@1": zs_by_mod["rgb_to_text_Top@1"],
                "depth_to_text_Top@1": zs_by_mod["depth_to_text_Top@1"],
                "forgetting_Top@1": forgetting,
                "mean_intra_knn10": float(np.mean(knns)),
                "ortho_err": o_err,
                "total_l1_updates": tot_l1,
                "active_tick_frac": float(act_ticks) / float(n_train),
                "occupied_prototypes": float(n_occ),
                "stream_wall_sec": float(t_stream_total),
                "buffer_samples": float(mcfg["buffer_samples"]),
                **ws,
            }
            runs.append(row)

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

    return {
        "protocol": {
            "dataset": "modelnet40_full_768",
            "n_train": n_train,
            "n_test": n_test,
            "n_classes": 40,
            "n_tasks": 8,
            "classes_per_task": 5,
            "sensory_active_per_tick": "2_of_3_async",
            "text_arrival_prob": float(args.text_rate),
            "distractor_prob": float(args.distractor_rate),
            "raw_uncentered_inputs": True,
            "replay_buffer": 0,
            "seeds": list(args.seeds),
        },
        "raw_frozen_1nn_uncentered": raw_1nn_uncentered,
        "raw_frozen_1nn_centered": raw_1nn_centered,
        "hyperparams": hyperparams_log,
        "per_seed": per_seed,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Suite B Part 2: Quick Flickr8k-Large Sparse-Text + Distractor Streaming Check
# ---------------------------------------------------------------------------

def run_flickr_async_streaming(args: argparse.Namespace) -> Dict[str, Any]:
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
    n_test = len(test_raw["image"])

    print(
        f"\n=== Suite B Part 2: Flickr8k-Large Sparse-Text + Distractor Streaming "
        f"(N={n_train}/{n_test}, dims={dims}, text_rate={args.text_rate}, distractor_rate={args.distractor_rate}) ===",
        flush=True,
    )

    base_h = {
        "align_lr": 0.06,
        "ortho_lr": 0.5,
        "delta_floor": 0.5,
        "centering_ema": 0.02,
        "num_prototypes": 256,
        "vigilance": 0.55,
        "proto_lr": 0.05,
        "consolidation_ticks": 80.0,
    }
    specs: List[Tuple[str, str, int, Dict[str, Any]]] = [
        ("OrthoSphere-Online (Full, d=1024)", "orthosphere", 1024, {**base_h, "use_ortho": True, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("OrthoSphere-Online (Wide, d=256)", "orthosphere", 256, {**base_h, "use_ortho": True, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("Online-Landing (Backprop-Free, d=1024)", "landing", 1024, {**base_h, "landing_lr": 0.12, "landing_lambda": 0.5, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("Online-GPA (CumCov + Periodic SVD, K=50)", "gpa_accum", 1024, {**base_h, "svd_period": args.gpa_svd_period, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("Online-Contrastive (1-Sample, Zero Queue)", "contrastive_0", 1024, {"contrastive_lr": 0.04, "centering_ema": 0.02, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("Online-Contrastive (Queue=64)", "contrastive_q", 1024, {"contrastive_lr": 0.04, "temperature": 0.15, "queue_size": 64, "centering_ema": 0.02, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 64}),
        ("OrthoSphere-Online (No-CoLoc)", "orthosphere", 1024, {**base_h, "use_ortho": True, "use_centering": True, "use_coloc_gating": False, "use_novelty_consolidation": False, "buffer_samples": 0}),
        ("OrthoSphere-Online (No-ORTHO)", "orthosphere", 1024, {**base_h, "use_ortho": False, "use_centering": True, "use_coloc_gating": True, "use_novelty_consolidation": False, "buffer_samples": 0}),
    ]

    streams = {s: _build_flickr_async_stream(train_raw, args.text_rate, args.distractor_rate, s) for s in args.seeds}
    per_seed: Dict[str, List[Dict[str, float]]] = {}
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    hyperparams_log: Dict[str, Dict[str, Any]] = {}

    for mname, rule, d, mcfg in specs:
        hyperparams_log[mname] = {"rule": rule, "sphere_dim": d, **mcfg}
        runner = _make_jax_stream_runner(mods, dims, d, rule, mcfg)
        q_size = int(mcfg.get("queue_size", 4))
        use_cen = bool(mcfg.get("use_centering", True))
        svd_k = int(mcfg.get("svd_period", args.gpa_svd_period))

        runs = []
        for s in args.seeds:
            st_data = streams[s]
            state = _init_stream_state(mods, dims, d, 256, q_size, seed=s)
            if s == args.seeds[0]:
                _w = runner(
                    state,
                    {m: jnp.asarray(st_data["x"][m][:2]) for m in mods},
                    {m: jnp.asarray(st_data["pres"][m][:2]) for m in mods},
                    {m: jnp.asarray(st_data["rel"][m][:2]) for m in mods},
                )
                jax.block_until_ready(_w[0])
                state = _init_stream_state(mods, dims, d, 256, q_size, seed=s)

            t0 = time.perf_counter()
            if rule == "gpa_accum":
                for start in range(0, n_train, svd_k):
                    end = min(start + svd_k, n_train)
                    state = runner(
                        state,
                        {m: jnp.asarray(st_data["x"][m][start:end]) for m in mods},
                        {m: jnp.asarray(st_data["pres"][m][start:end]) for m in mods},
                        {m: jnp.asarray(st_data["rel"][m][start:end]) for m in mods},
                    )
                    state = _retract_gpa_state(state, mods)
            else:
                state = runner(
                    state,
                    {m: jnp.asarray(st_data["x"][m]) for m in mods},
                    {m: jnp.asarray(st_data["pres"][m]) for m in mods},
                    {m: jnp.asarray(st_data["rel"][m]) for m in mods},
                )
            jax.block_until_ready(state[0])
            t_el = time.perf_counter() - t0

            rots_np, means_np, minit_np, tot_l1, act_ticks, _ = _extract_state_np(state, mods)
            z_te = _project_causal(rots_np, means_np, minit_np, use_cen, test_raw)
            r1s, r5s = [], []
            pair_r1 = {}
            for a in mods:
                for b in mods:
                    if a == b:
                        continue
                    mr = instance_retrieval_metrics(z_te[a], z_te[b], ks=(1, 5))
                    pair_r1[f"{a}->{b}_R@1"] = mr["R@1"]
                    r1s.append(mr["R@1"])
                    r5s.append(mr["R@5"])
            knns = [intra_modal_geometry_preservation(test_c[m], z_te[m], k=10, max_pairs=600, seed=s)["knn10_recall"] for m in mods]
            runs.append({
                "mean_R@1": float(np.mean(r1s)),
                "mean_R@5": float(np.mean(r5s)),
                "image->audio_R@1": pair_r1["image->audio_R@1"],
                "audio->image_R@1": pair_r1["audio->image_R@1"],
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
            f"  {mname:44s} | R@1={sm['mean_R@1']['mean']:.4f}±{sm['mean_R@1']['std']:.4f} "
            f"R@5={sm['mean_R@5']['mean']:.4f} kNN={sm['mean_intra_knn10']['mean']:.4f} "
            f"oErr={sm['ortho_err']['mean']:.2e} buf={int(mcfg['buffer_samples'])} t={sm['stream_wall_sec']['mean']:.2f}s",
            flush=True,
        )

    return {
        "protocol": {
            "dataset": "flickr8k_large",
            "n_train": n_train,
            "n_test": n_test,
            "text_arrival_prob": float(args.text_rate),
            "distractor_prob": float(args.distractor_rate),
            "raw_uncentered_inputs": True,
            "seeds": list(args.seeds),
        },
        "hyperparams": hyperparams_log,
        "per_seed": per_seed,
        "summary": summary,
    }


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=30.0)
    if not (status.available and status.idle):
        raise RuntimeError(f"GPU safety abort: {status.reason}")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    sys.path.insert(0, str(Path(args.orthosphere_src).resolve()))

    import jax

    print(f"[suite_b] GPU={status.name}, JAX backend={jax.default_backend()}", flush=True)
    t0 = time.perf_counter()

    payload = {
        "hardware": {"gpu_name": status.name, "jax_backend": jax.default_backend()},
        "modelnet40_async_streaming": run_modelnet_async_streaming(args),
        "flickr8k_async_streaming": run_flickr_async_streaming(args),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize(payload), indent=2, allow_nan=False))
    print(f"\n[suite_b] Saved {out_path} in {payload['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
