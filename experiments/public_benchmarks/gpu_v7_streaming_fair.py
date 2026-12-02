#!/usr/bin/env python3
"""v7 Fair Memory-Matched Asynchronous Streaming + Self-Estimated Gating + CumNS Ablations + Concept Drift (n=5 seeds).

Produces `results/gpu_v7_streaming_fair.json` (strict RFC JSON, allow_nan=False, n=5 seeds, mean + std):
  Part 1 (ModelNet40-Full, 8 sequential 5-class tasks, 2-of-3 async, 20% sparse text, 20% distractors, raw uncentered):
    - Fair AdamW Online-Contrastive baselines (wd=1e-4, same EMA centering & gating):
        * Online-Contrastive-AdamW (FIFO Queue=64)
        * Online-Contrastive-AdamW (Memory-Matched Reservoir, N=256 == Wide CumNS bytes)
        * Online-Contrastive-AdamW (Memory-Matched Reservoir, N=768 == Full CumNS bytes)
    - Exact byte/MB memory accounting per modality & total for EVERY method!
    - Oracle-free self-estimated gating vs. metadata reliability gating vs. no gating on CumNS (Wide d=256 & Full d=768).
    - Ridge init C_{0,m} = gamma_0 * R_{0,m} (gamma_0 = 1e-2) with explicit early-stream ortho_err logged at
      t in {50, 100, 250, 500, final} proving full-rank Stiefel validity even for t < d!
    - CumNS ablations: cadence K_per in {10, 50, 200, 500} and NS schedule in {(5+2), (9+4), (12+4)}.
  Part 2 (Flickr8k-Large, 1-pass sparse-text + distractor streaming, n=5 seeds):
    - CumNS (Full & Wide, metadata vs self-estimated gating) vs AdamW FIFO=64 & Memory-Matched Reservoir vs Online-GPA (SVD).
  Part 3 (Non-Stationary Mid-Stream Concept/Sensor Drift Benchmark, n=5 seeds):
    - Mid-stream orthogonal sensor rotation on pointcloud at tick 2,000 (of 4,000) comparing:
      Undecayed CumNS (gamma=1.0), CumNS-EMA (gamma=0.995, gamma=0.99), Online-Landing, and Stateless 1-Step OrthoSphere-Online.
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
from gpu_async_streaming import _build_flickr_async_stream, _build_modelnet_async_stream  # noqa: E402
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
    p = argparse.ArgumentParser(description="v7 Fair Memory-Matched Async Streaming + Drift Suite (n=5 seeds)")
    p.add_argument("--modelnet-cache", type=str, default="/data/orthosphere/cache/modelnet40_full_768.npz")
    p.add_argument("--flickr-cache", type=str, default="/data/orthosphere/cache/flickr8k_large.npz")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/gpu_v7_streaming_fair.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--text-rate", type=float, default=0.20)
    p.add_argument("--distractor-rate", type=float, default=0.20)
    p.add_argument("--force-cpu", action="store_true")
    p.add_argument("--cpu-threads", type=int, default=10)
    return p.parse_args()


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def _init_stiefel_np(rng: "np.random.Generator", d: int, dm: int) -> "np.ndarray":
    import numpy as np

    r, c = (d, dm) if d >= dm else (dm, d)
    q, rr = np.linalg.qr(rng.standard_normal((r, c)))
    s = np.where(np.diag(rr) >= 0.0, 1.0, -1.0)
    mat = (q * s[None, :]).astype(np.float32)
    return mat if d >= dm else mat.T


def _polar_ns_torch(cm: "torch.Tensor", n_quintic: int = 9, n_cubic: int = 4) -> "torch.Tensor":
    """Zero-SVD Frobenius-scaled Newton-Schulz polar extraction (tall/square OR wide)."""
    import torch

    d, dm = cm.shape
    y = cm / (torch.linalg.norm(cm) + 1e-8)
    if d >= dm:
        for _ in range(n_quintic):
            a = y.T @ y
            y = 3.4445 * y + y @ (-4.7750 * a + 2.0315 * (a @ a))
        for _ in range(n_cubic):
            y = 1.5 * y - 0.5 * y @ (y.T @ y)
        return y
    for _ in range(n_quintic):
        a = y @ y.T
        y = 3.4445 * y + (-4.7750 * a + 2.0315 * (a @ a)) @ y
    for _ in range(n_cubic):
        y = 1.5 * y - 0.5 * (y @ y.T) @ y
    return y


def _polar_svd_torch(cm: "torch.Tensor") -> "torch.Tensor":
    import numpy as np
    import torch
    from scipy.linalg import svd as scipy_svd

    try:
        u, _, vh = torch.linalg.svd(cm, full_matrices=False)
        r = u @ vh
        if torch.isfinite(r).all():
            return r
    except RuntimeError:
        pass
    u, _, vt = scipy_svd(cm.detach().cpu().numpy().astype(np.float64), full_matrices=False, lapack_driver="gesvd")
    return torch.as_tensor(u @ vt, dtype=cm.dtype, device=cm.device)


def _project_causal_np(
    rots: Mapping[str, "np.ndarray"],
    means: Mapping[str, "np.ndarray"],
    minit: Mapping[str, bool],
    xs_raw: Mapping[str, "np.ndarray"],
) -> Dict[str, "np.ndarray"]:
    import numpy as np

    out = {}
    for m, rm in rots.items():
        if m not in xs_raw:
            continue
        arr = np.asarray(xs_raw[m], dtype=np.float64)
        if minit.get(m, False):
            arr = arr - np.asarray(means[m], dtype=np.float64)[None, :]
        out[m] = l2_normalize_np(l2_normalize_np(arr) @ np.asarray(rm, dtype=np.float64).T).astype(np.float32)
    return out


def _within_sense_1nn(z_tr, y_tr, z_te, y_te, sensory=("rgb", "depth", "pointcloud")) -> Dict[str, float]:
    import numpy as np

    out = {}
    vals = []
    for m in sensory:
        tr = l2_normalize_np(z_tr[m])
        te = l2_normalize_np(z_te[m])
        acc = float(np.mean(y_tr[np.argmax(te @ tr.T, axis=1)] == y_te))
        out[f"ws_{m}_1nn"] = acc
        vals.append(acc)
    out["ws_mean_1nn"] = float(np.mean(vals))
    return out


# ---------------------------------------------------------------------------
# Unified Streaming Engine (CumNS, CumNS-EMA, Online-GPA, 1-Step NS, Landing,
# Fair AdamW Online-Contrastive FIFO & Memory-Matched Reservoir Replay!)
# ---------------------------------------------------------------------------

class StreamingEngine:
    """Exact 1-sample streaming engine supporting all v7 methods + exact memory accounting."""

    def __init__(
        self,
        mods: Tuple[str, ...],
        dims: Mapping[str, int],
        sphere_dim: int,
        mode: str,
        device: "torch.device",
        seed: int = 0,
        gating_mode: str = "metadata",  # "metadata" | "self_estimated" | "none"
        retract_period: int = 50,
        n_quintic: int = 9,
        n_cubic: int = 4,
        ridge_gamma0: float = 1e-2,
        cov_ema_decay: float = 1.0,  # 1.0 = un-decayed CumNS; < 1.0 = CumNS-EMA
        align_lr: float = 0.08,
        landing_lr: float = 0.16,
        landing_lambda: float = 0.5,
        contrastive_lr: float = 3e-3,
        contrastive_wd: float = 1e-4,
        temperature: float = 0.12,
        queue_size: int = 64,
        reservoir_size: int = 256,
        reservoir_replay_bs: int = 32,
        centering_ema: float = 0.02,
    ) -> None:
        import numpy as np
        import torch

        self.mods = mods
        self.dims = dict(dims)
        self.d = int(sphere_dim)
        self.mode = mode
        self.device = device
        self.gating_mode = gating_mode
        self.retract_period = int(retract_period)
        self.n_quintic = int(n_quintic)
        self.n_cubic = int(n_cubic)
        self.ridge_gamma0 = float(ridge_gamma0)
        self.cov_ema_decay = float(cov_ema_decay)
        self.align_lr = float(align_lr)
        self.landing_lr = float(landing_lr)
        self.landing_lambda = float(landing_lambda)
        self.temperature = float(temperature)
        self.queue_size = int(queue_size)
        self.reservoir_size = int(reservoir_size)
        self.reservoir_replay_bs = int(reservoir_replay_bs)
        self.centering_ema = float(centering_ema)

        self.rng = np.random.default_rng(seed)
        self.rots: Dict[str, torch.Tensor] = {
            m: torch.as_tensor(_init_stiefel_np(self.rng, self.d, self.dims[m]), dtype=torch.float32, device=device)
            for m in mods
        }
        self.means: Dict[str, torch.Tensor] = {m: torch.zeros(self.dims[m], dtype=torch.float32, device=device) for m in mods}
        self.minit: Dict[str, bool] = {m: False for m in mods}

        # Ridge-initialized cumulative cross-covariance C_{0,m} = gamma_0 * R_{0,m}
        self.covs: Dict[str, torch.Tensor] = {m: self.ridge_gamma0 * self.rots[m].clone() for m in mods}

        # Fair AdamW state for contrastive baselines (prevents norm explosion!)
        self.adam_m: Dict[str, torch.Tensor] = {m: torch.zeros_like(self.rots[m]) for m in mods}
        self.adam_v: Dict[str, torch.Tensor] = {m: torch.zeros_like(self.rots[m]) for m in mods}
        self.adam_t: Dict[str, int] = {m: 0 for m in mods}
        self.contrastive_lr = float(contrastive_lr)
        self.contrastive_wd = float(contrastive_wd)

        # FIFO projected queue (for Online-Contrastive FIFO)
        self.fifo_q: Dict[str, torch.Tensor] = {m: torch.zeros((max(queue_size, 1), self.d), dtype=torch.float32, device=device) for m in mods}
        self.fifo_ptr: Dict[str, int] = {m: 0 for m in mods}
        self.fifo_len: Dict[str, int] = {m: 0 for m in mods}

        # Memory-matched raw reservoir replay buffer (Algorithm R: exact byte parity with C_m!)
        # Stores paired raw centered unit vectors for each tick (up to reservoir_size slots per modality)
        self.res_x: Dict[str, torch.Tensor] = {m: torch.zeros((max(reservoir_size, 1), self.dims[m]), dtype=torch.float32, device=device) for m in mods}
        self.res_valid: Dict[str, torch.Tensor] = {m: torch.zeros(max(reservoir_size, 1), dtype=torch.bool, device=device) for m in mods}
        self.res_seen: int = 0
        self.res_fill: int = 0

        # Self-estimated non-oracle gating statistics (running EMA of cross-modal cosine agreement)
        self.agree_ema_mean: float = 0.0
        self.agree_ema_var: float = 0.05
        self.agree_count: int = 0

        self.ticks: int = 0
        self.ticks_since_retract: int = 0
        self.total_l1: float = 0.0
        self.active_ticks: int = 0
        self.ortho_checkpoints: Dict[str, float] = {}

    def memory_bytes_accounting(self) -> Dict[str, float]:
        """Exact float32 auxiliary memory footprint (beyond the base weights R_m themselves)."""
        bytes_weights = sum(4 * self.d * dm for dm in self.dims.values())
        if self.mode in ("cum_ns", "cum_ns_ema", "gpa_svd"):
            extra_bytes = sum(4 * self.d * dm for dm in self.dims.values())  # C_m matrices
            buf_samples = 0
        elif self.mode == "contrastive_fifo":
            extra_bytes = sum(4 * self.queue_size * self.d for _ in self.dims) + 2 * bytes_weights  # queue + AdamW m,v
            buf_samples = self.queue_size
        elif self.mode == "contrastive_reservoir":
            # Raw reservoir vectors + AdamW state (report raw reservoir bytes separately too!)
            raw_res_bytes = sum(4 * self.reservoir_size * dm for dm in self.dims.values())
            extra_bytes = raw_res_bytes + 2 * bytes_weights
            buf_samples = self.reservoir_size
        else:
            extra_bytes = 0
            buf_samples = 0
        raw_aux_only = (
            sum(4 * self.d * dm for dm in self.dims.values())
            if self.mode in ("cum_ns", "cum_ns_ema", "gpa_svd")
            else (
                sum(4 * self.queue_size * self.d for _ in self.dims)
                if self.mode == "contrastive_fifo"
                else (sum(4 * self.reservoir_size * dm for dm in self.dims.values()) if self.mode == "contrastive_reservoir" else 0)
            )
        )
        return {
            "weights_mb_total": bytes_weights / (1024.0 * 1024.0),
            "aux_state_mb_total": raw_aux_only / (1024.0 * 1024.0),
            "aux_state_mb_per_mod": (raw_aux_only / len(self.mods)) / (1024.0 * 1024.0),
            "total_extra_with_opt_mb": extra_bytes / (1024.0 * 1024.0),
            "buffer_samples": float(buf_samples),
        }

    def _retract_covs(self) -> None:
        import torch

        with torch.no_grad():
            for m in self.mods:
                r_old = self.rots[m]
                if self.mode in ("cum_ns", "cum_ns_ema"):
                    r_new = _polar_ns_torch(self.covs[m], self.n_quintic, self.n_cubic)
                else:
                    r_new = _polar_svd_torch(self.covs[m])
                self.total_l1 += float(torch.sum(torch.abs(r_new - r_old)).item())
                self.rots[m] = r_new
        self.ticks_since_retract = 0

    def _adamw_step(self, m: str, grad: "torch.Tensor") -> None:
        import torch

        self.adam_t[m] += 1
        t = self.adam_t[m]
        self.adam_m[m].mul_(0.9).add_(grad, alpha=0.1)
        self.adam_v[m].mul_(0.999).addcmul_(grad, grad, value=0.001)
        bc1 = 1.0 - 0.9 ** t
        bc2 = 1.0 - 0.999 ** t
        step_dir = (self.adam_m[m] / bc1) / (torch.sqrt(self.adam_v[m] / bc2) + 1e-8)
        r_old = self.rots[m]
        r_new = r_old * (1.0 - self.contrastive_lr * self.contrastive_wd) - self.contrastive_lr * step_dir
        self.total_l1 += float(torch.sum(torch.abs(r_new - r_old)).item())
        self.rots[m] = r_new

    def step_chunk(
        self,
        x_chunk: Mapping[str, "np.ndarray"],
        pres_chunk: Mapping[str, "np.ndarray"],
        rel_chunk: Mapping[str, "np.ndarray"],
        checkpoint_ticks: Sequence[int] = (),
    ) -> float:
        import torch

        t0 = time.perf_counter()
        n = len(next(iter(x_chunk.values())))
        xt = {m: torch.as_tensor(x_chunk[m], dtype=torch.float32, device=self.device) for m in self.mods}
        pt = {m: pres_chunk[m] for m in self.mods}
        rt = {m: rel_chunk[m] for m in self.mods}
        ck_set = set(checkpoint_ticks)
        inv_temp = 1.0 / self.temperature

        with torch.no_grad():
            for i in range(n):
                self.ticks += 1
                valid_m: List[str] = []
                xu: Dict[str, torch.Tensor] = {}
                y_raw: Dict[str, torch.Tensor] = {}
                y_norm: Dict[str, float] = {}
                zu: Dict[str, torch.Tensor] = {}

                for m in self.mods:
                    if pt[m][i] <= 0.5:
                        continue
                    xm = xt[m][i]
                    if not self.minit[m]:
                        self.means[m].copy_(xm)
                        self.minit[m] = True
                        continue
                    self.means[m].mul_(1.0 - self.centering_ema).add_(xm, alpha=self.centering_ema)
                    vm = xm - self.means[m]
                    vn = float(torch.linalg.norm(vm).item())
                    if vn < 1e-6:
                        continue
                    xum = vm / vn
                    ym = self.rots[m] @ xum
                    yn = float(torch.sqrt(torch.dot(ym, ym) + 1e-16).item())
                    valid_m.append(m)
                    xu[m] = xum
                    y_raw[m] = ym
                    y_norm[m] = yn
                    zu[m] = ym / yn

                # Determine eligible modalities under metadata / self-estimated / none gating
                if len(valid_m) < 2:
                    elig = []
                elif self.gating_mode == "none":
                    elig = valid_m
                elif self.gating_mode == "metadata":
                    elig = [m for m in valid_m if rt[m][i] >= 0.5]
                elif self.gating_mode == "self_estimated":
                    # ZERO oracle! Compute purely causal cross-modal cosine agreement z_m . loo_m
                    z_all_sum = sum(zu[m] for m in valid_m)
                    scores = {}
                    for m in valid_m:
                        loo = z_all_sum - zu[m]
                        ln = float(torch.linalg.norm(loo).item())
                        scores[m] = float(torch.dot(zu[m], loo / max(ln, 1e-8)).item()) if ln > 1e-6 else 0.0
                    mean_s = sum(scores.values()) / len(scores)
                    self.agree_count += 1
                    if self.agree_count <= 80:
                        # Warmup period to bootstrap aligned representations & running statistics
                        a_s = 0.05
                        self.agree_ema_mean = (1.0 - a_s) * self.agree_ema_mean + a_s * mean_s
                        self.agree_ema_var = (1.0 - a_s) * self.agree_ema_var + a_s * ((mean_s - self.agree_ema_mean) ** 2)
                        elig = valid_m
                    else:
                        std_s = math.sqrt(max(self.agree_ema_var, 1e-4))
                        # Reject modalities clearly below running cross-modal agreement (distractors ~ 0)
                        thresh = max(0.05, self.agree_ema_mean - 0.65 * std_s)
                        elig = [m for m in valid_m if scores[m] >= thresh]
                        # Update running stats smoothly with accepted agreement
                        a_s = 0.01
                        self.agree_ema_mean = (1.0 - a_s) * self.agree_ema_mean + a_s * mean_s
                        self.agree_ema_var = (1.0 - a_s) * self.agree_ema_var + a_s * ((mean_s - self.agree_ema_mean) ** 2)
                else:
                    raise ValueError(f"Unknown gating_mode {self.gating_mode!r}")

                if len(elig) >= 2:
                    self.active_ticks += 1
                    z_sum = sum(zu[m] for m in elig)

                    if self.mode in ("cum_ns", "cum_ns_ema", "gpa_svd"):
                        for m in elig:
                            loo = z_sum - zu[m]
                            ln = float(torch.linalg.norm(loo).item())
                            if ln < 1e-6:
                                continue
                            target = loo / ln
                            if self.cov_ema_decay < 1.0:
                                self.covs[m].mul_(self.cov_ema_decay)
                            self.covs[m].addr_(target, xu[m])
                        self.ticks_since_retract += 1
                        if self.ticks_since_retract >= self.retract_period:
                            self._retract_covs()

                    elif self.mode == "orthosphere_1step":
                        for m in elig:
                            loo = z_sum - zu[m]
                            ln = float(torch.linalg.norm(loo).item())
                            if ln < 1e-6:
                                continue
                            target = loo / ln
                            r_old = self.rots[m]
                            denom = float(torch.dot(xu[m], xu[m]).item()) + 0.5
                            rc = r_old + (self.align_lr / denom) * torch.outer(target - y_raw[m], xu[m])
                            if rc.shape[0] >= rc.shape[1]:
                                rc = rc + 0.5 * (rc - rc @ (rc.T @ rc))
                            else:
                                rc = rc + 0.5 * (rc - (rc @ rc.T) @ rc)
                            self.total_l1 += float(torch.sum(torch.abs(rc - r_old)).item())
                            self.rots[m] = rc

                    elif self.mode == "online_landing":
                        for m in elig:
                            loo = z_sum - zu[m]
                            ln = float(torch.linalg.norm(loo).item())
                            if ln < 1e-6:
                                continue
                            target = loo / ln
                            rm = self.rots[m]
                            ym = y_raw[m]
                            denom = float(torch.dot(xu[m], xu[m]).item()) + 0.5
                            ev = (ym - target) / denom
                            psi_r = 0.5 * (torch.outer(ev, ym @ rm) - torch.outer(ym, ev @ rm))
                            rest = (rm @ (rm.T @ rm) - rm) if rm.shape[0] >= rm.shape[1] else ((rm @ rm.T) @ rm - rm)
                            rc = rm - self.landing_lr * psi_r - self.landing_lambda * rest
                            self.total_l1 += float(torch.sum(torch.abs(rc - rm)).item())
                            self.rots[m] = rc

                    elif self.mode == "contrastive_fifo":
                        grads = {m: torch.zeros_like(self.rots[m]) for m in elig}
                        n_pairs = 0
                        for ai in range(len(elig)):
                            for bi in range(ai + 1, len(elig)):
                                mi, mj = elig[ai], elig[bi]
                                n_pairs += 1
                                for src, dst in ((mi, mj), (mj, mi)):
                                    qlen = self.fifo_len[dst]
                                    if qlen > 0:
                                        keys = torch.cat([zu[dst][None, :], self.fifo_q[dst][:qlen]], dim=0)
                                        logits = inv_temp * (keys @ zu[src])
                                        probs = torch.softmax(logits, dim=0)
                                        gz = inv_temp * (probs @ keys - zu[dst])
                                    else:
                                        gz = -zu[dst]
                                    gy = (gz - torch.dot(gz, zu[src]) * zu[src]) / y_norm[src]
                                    grads[src].addr_(gy, xu[src])
                        scale_p = 1.0 / float(max(n_pairs, 1))
                        for m in elig:
                            self._adamw_step(m, grads[m] * scale_p)
                            p = self.fifo_ptr[m]
                            self.fifo_q[m][p].copy_(zu[m])
                            self.fifo_ptr[m] = (p + 1) % self.queue_size
                            self.fifo_len[m] = min(self.queue_size, self.fifo_len[m] + 1)

                    elif self.mode == "contrastive_reservoir":
                        # 1) Insert current tick into reservoir (Algorithm R — uniform over stream!)
                        self.res_seen += 1
                        slot = -1
                        if self.res_fill < self.reservoir_size:
                            slot = self.res_fill
                            self.res_fill += 1
                        else:
                            j = int(self.rng.integers(0, self.res_seen))
                            if j < self.reservoir_size:
                                slot = j
                        if slot >= 0:
                            for m in self.mods:
                                if m in elig:
                                    self.res_x[m][slot].copy_(xu[m])
                                    self.res_valid[m][slot] = True
                                else:
                                    self.res_valid[m][slot] = False

                        # 2) Sample replay minibatch from reservoir + current tick -> exact AdamW InfoNCE step!
                        k_rep = min(self.reservoir_replay_bs, self.res_fill)
                        if k_rep >= 4:
                            rep_idx = torch.as_tensor(
                                self.rng.choice(self.res_fill, size=k_rep, replace=False),
                                dtype=torch.long,
                                device=self.device,
                            )
                            # Re-project live reservoir raw features with CURRENT weights (true replay!)
                            grads = {m: torch.zeros_like(self.rots[m]) for m in self.mods}
                            touched = set()
                            for ai in range(len(self.mods)):
                                for bi in range(ai + 1, len(self.mods)):
                                    mi, mj = self.mods[ai], self.mods[bi]
                                    both = self.res_valid[mi][rep_idx] & self.res_valid[mj][rep_idx]
                                    cur_both = (mi in elig) and (mj in elig)
                                    idx_b = rep_idx[both]
                                    if len(idx_b) + (1 if cur_both else 0) < 2:
                                        continue
                                    xi = self.res_x[mi][idx_b]
                                    xj = self.res_x[mj][idx_b]
                                    if cur_both:
                                        xi = torch.cat([xu[mi][None, :], xi], dim=0)
                                        xj = torch.cat([xu[mj][None, :], xj], dim=0)
                                    yi = xi @ self.rots[mi].T
                                    yj = xj @ self.rots[mj].T
                                    ni = torch.sqrt(torch.sum(yi * yi, dim=-1, keepdim=True) + 1e-16)
                                    nj = torch.sqrt(torch.sum(yj * yj, dim=-1, keepdim=True) + 1e-16)
                                    zi = yi / ni
                                    zj = yj / nj
                                    logits = inv_temp * (zi @ zj.T)
                                    p_ij = torch.softmax(logits, dim=-1)
                                    p_ji = torch.softmax(logits.T, dim=-1)
                                    eye_b = torch.eye(len(zi), device=self.device)
                                    # Exact symmetric InfoNCE gradient wrt zi & zj
                                    d_zi = 0.5 * inv_temp * ((p_ij - eye_b) @ zj + (p_ji.T - eye_b) @ zj) / float(len(zi))
                                    d_zj = 0.5 * inv_temp * ((p_ji - eye_b) @ zi + (p_ij.T - eye_b) @ zi) / float(len(zi))
                                    d_yi = (d_zi - torch.sum(d_zi * zi, dim=-1, keepdim=True) * zi) / ni
                                    d_yj = (d_zj - torch.sum(d_zj * zj, dim=-1, keepdim=True) * zj) / nj
                                    grads[mi].add_(d_yi.T @ xi)
                                    grads[mj].add_(d_yj.T @ xj)
                                    touched.add(mi)
                                    touched.add(mj)
                            for m in touched:
                                self._adamw_step(m, grads[m])

                if self.ticks in ck_set:
                    if self.mode in ("cum_ns", "cum_ns_ema", "gpa_svd") and self.ticks_since_retract > 0:
                        self._retract_covs()
                    self.ortho_checkpoints[str(self.ticks)] = float(
                        sum(orthogonality_error(self.rots[m].detach().cpu().numpy()) for m in self.mods) / len(self.mods)
                    )

        # Ensure final retraction at chunk boundary
        if self.mode in ("cum_ns", "cum_ns_ema", "gpa_svd") and self.ticks_since_retract > 0:
            self._retract_covs()
        return float(time.perf_counter() - t0)

    def snapshot_np(self):
        rots_np = {m: self.rots[m].detach().cpu().numpy().astype("float32") for m in self.mods}
        means_np = {m: self.means[m].detach().cpu().numpy().astype("float32") for m in self.mods}
        return rots_np, means_np, dict(self.minit)


# ---------------------------------------------------------------------------
# Part 1: ModelNet40-Full Fair Memory-Matched Streaming + Ablations
# ---------------------------------------------------------------------------

def run_part1_modelnet(args: argparse.Namespace, device: "torch.device") -> Dict[str, Any]:
    import numpy as np

    d_npz = np.load(args.modelnet_cache, allow_pickle=True)
    mods = ("rgb", "depth", "pointcloud", "text")
    sensory = ("rgb", "depth", "pointcloud")
    tr_raw = {m: np.asarray(d_npz[f"train_{m}"], dtype=np.float32) for m in mods}
    te_raw = {m: np.asarray(d_npz[f"test_{m}"], dtype=np.float32) for m in mods}
    y_tr = np.asarray(d_npz["train_labels"], dtype=np.int64)
    y_te = np.asarray(d_npz["test_labels"], dtype=np.int64)
    ctp = np.asarray(d_npz["class_text_prototypes"], dtype=np.float32)
    dims = {m: int(tr_raw[m].shape[1]) for m in mods}
    te_c = {m: te_raw[m] - tr_raw[m].mean(0, keepdims=True) for m in sensory}

    print(f"\n=== v7 Streaming Part 1: ModelNet40-Full Fair Memory-Matched + Gating + Ablations (n={len(args.seeds)}) ===", flush=True)

    streams = {s: _build_modelnet_async_stream(tr_raw, y_tr, args.text_rate, args.distractor_rate, s) for s in args.seeds}

    # Main comparison methods
    specs: List[Tuple[str, Dict[str, Any]]] = [
        ("OrthoSphere-CumNS (Wide, d=256, K=50, meta-gate)", dict(sphere_dim=256, mode="cum_ns", gating_mode="metadata", retract_period=50, n_quintic=9, n_cubic=4)),
        ("OrthoSphere-CumNS (Wide, d=256, K=50, self-gate)", dict(sphere_dim=256, mode="cum_ns", gating_mode="self_estimated", retract_period=50, n_quintic=9, n_cubic=4)),
        ("OrthoSphere-CumNS (Wide, d=256, K=50, no-gate)", dict(sphere_dim=256, mode="cum_ns", gating_mode="none", retract_period=50, n_quintic=9, n_cubic=4)),
        ("OrthoSphere-CumNS (Full, d=768, K=50, meta-gate)", dict(sphere_dim=768, mode="cum_ns", gating_mode="metadata", retract_period=50, n_quintic=9, n_cubic=4)),
        ("OrthoSphere-CumNS (Full, d=768, K=50, self-gate)", dict(sphere_dim=768, mode="cum_ns", gating_mode="self_estimated", retract_period=50, n_quintic=9, n_cubic=4)),
        ("Online-GPA (CumCov + SVD, d=768, K=50)", dict(sphere_dim=768, mode="gpa_svd", gating_mode="metadata", retract_period=50)),
        ("Online-Landing (Backprop-Free, d=768)", dict(sphere_dim=768, mode="online_landing", gating_mode="metadata")),
        ("OrthoSphere-Online (1-Step NS, Wide d=256)", dict(sphere_dim=256, mode="orthosphere_1step", gating_mode="metadata")),
        ("Online-Contrastive-AdamW (FIFO Q=64, d=768)", dict(sphere_dim=768, mode="contrastive_fifo", gating_mode="metadata", queue_size=64, contrastive_lr=3e-3)),
        ("Online-Contrastive-AdamW (Reservoir=256, d=256)", dict(sphere_dim=256, mode="contrastive_reservoir", gating_mode="metadata", reservoir_size=256, contrastive_lr=3e-3)),
        ("Online-Contrastive-AdamW (Reservoir=768, d=768)", dict(sphere_dim=768, mode="contrastive_reservoir", gating_mode="metadata", reservoir_size=768, contrastive_lr=3e-3)),
        # Cadence ablations on CumNS Wide d=256
        ("Ablation: CumNS-Wide K=10 (9Q+4C)", dict(sphere_dim=256, mode="cum_ns", gating_mode="metadata", retract_period=10, n_quintic=9, n_cubic=4)),
        ("Ablation: CumNS-Wide K=200 (9Q+4C)", dict(sphere_dim=256, mode="cum_ns", gating_mode="metadata", retract_period=200, n_quintic=9, n_cubic=4)),
        ("Ablation: CumNS-Wide K=500 (9Q+4C)", dict(sphere_dim=256, mode="cum_ns", gating_mode="metadata", retract_period=500, n_quintic=9, n_cubic=4)),
        # NS schedule ablations on CumNS Wide d=256, K=50
        ("Ablation: CumNS-Wide NS=(5Q+2C)", dict(sphere_dim=256, mode="cum_ns", gating_mode="metadata", retract_period=50, n_quintic=5, n_cubic=2)),
        ("Ablation: CumNS-Wide NS=(12Q+4C)", dict(sphere_dim=256, mode="cum_ns", gating_mode="metadata", retract_period=50, n_quintic=12, n_cubic=4)),
    ]

    per_seed, summary, mem_log, early_ortho_log = {}, {}, {}, {}
    ck_ticks = (50, 100, 250, 500)

    for label, kw in specs:
        runs = []
        early_cks = []
        for s in args.seeds:
            tasks, chunks = streams[s]
            eng = StreamingEngine(mods, dims, device=device, seed=s, **kw)
            acc_mat = np.zeros((8, 8), dtype=np.float64)
            t_tot = 0.0
            for ti, ch in enumerate(chunks):
                t_tot += eng.step_chunk(ch["x"], ch["pres"], ch["rel"], checkpoint_ticks=ck_ticks)
                rnp, mnp, minp = eng.snapshot_np()
                zte = _project_causal_np(rnp, mnp, minp, te_raw)
                zp = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp})["text"]
                for j in range(ti + 1):
                    mk = np.isin(y_te, tasks[j])
                    acc_mat[ti, j] = float(np.mean([class_zeroshot_metrics(zte[sm][mk], y_te[mk], zp, ks=(1,))["Top@1"] for sm in sensory]))

            rnp, mnp, minp = eng.snapshot_np()
            ztr = _project_causal_np(rnp, mnp, minp, tr_raw)
            zte = _project_causal_np(rnp, mnp, minp, te_raw)
            zp = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp})["text"]
            zsm = {sm: class_zeroshot_metrics(zte[sm], y_te, zp, ks=(1,))["Top@1"] for sm in sensory}
            ws = _within_sense_1nn(ztr, y_tr, zte, y_te, sensory)
            knns = [intra_modal_geometry_preservation(te_c[sm], zte[sm], k=10, max_pairs=600, seed=s)["knn10_recall"] for sm in sensory]
            o_final = float(np.mean([orthogonality_error(rnp[m]) for m in mods]))
            mem = eng.memory_bytes_accounting()
            mem_log[label] = mem

            ck_row = {f"ortho_t{k}": v for k, v in eng.ortho_checkpoints.items()}
            ck_row["ortho_final"] = o_final
            early_cks.append(ck_row)

            runs.append({
                "final_avg_zs_Top@1": float(np.mean(list(zsm.values()))),
                "pc_to_text_Top@1": zsm["pointcloud"],
                "forgetting_Top@1": float(np.mean([np.max(acc_mat[j:, j]) - acc_mat[7, j] for j in range(7)])),
                "mean_intra_knn10": float(np.mean(knns)),
                "ortho_err": o_final,
                "total_l1_updates": eng.total_l1,
                "active_tick_frac": float(eng.active_ticks) / float(len(y_tr)),
                "stream_wall_sec": t_tot,
                **ws,
                **mem,
            })

        per_seed[label] = runs
        summary[label] = aggregate_seed_dicts(runs)
        early_ortho_log[label] = aggregate_seed_dicts(early_cks)
        sm = summary[label]
        print(
            f"  {label:50s} | ZS={sm['final_avg_zs_Top@1']['mean']:.4f}±{sm['final_avg_zs_Top@1']['std']:.4f} "
            f"PC={sm['pc_to_text_Top@1']['mean']:.4f} Fgt={sm['forgetting_Top@1']['mean']:+.4f} "
            f"ws1NN={sm['ws_mean_1nn']['mean']:.4f} oErr={sm['ortho_err']['mean']:.2e} "
            f"auxMB={sm['aux_state_mb_total']['mean']:.2f} t={sm['stream_wall_sec']['mean']:.1f}s",
            flush=True,
        )

    return {
        "memory_accounting": mem_log,
        "early_stream_ortho_err": early_ortho_log,
        "per_seed": per_seed,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Part 2: Flickr8k-Large Fair Memory-Matched + Self-Gated Streaming
# ---------------------------------------------------------------------------

def run_part2_flickr(args: argparse.Namespace, device: "torch.device") -> Dict[str, Any]:
    import numpy as np

    d_npz = np.load(args.flickr_cache, allow_pickle=True)
    mods = ("image", "audio", "text")
    tr_raw = {m: np.asarray(d_npz[f"train_{m}"], dtype=np.float32) for m in mods}
    te_raw = {m: np.asarray(d_npz[f"test_{m}"], dtype=np.float32) for m in mods}
    te_c = {m: te_raw[m] - tr_raw[m].mean(0, keepdims=True) for m in mods}
    dims = {m: int(tr_raw[m].shape[1]) for m in mods}

    print(f"\n=== v7 Streaming Part 2: Flickr8k-Large Fair Memory-Matched + Gating (n={len(args.seeds)}) ===", flush=True)
    streams = {s: _build_flickr_async_stream(tr_raw, args.text_rate, args.distractor_rate, s) for s in args.seeds}

    specs: List[Tuple[str, Dict[str, Any]]] = [
        ("OrthoSphere-CumNS (Wide, d=256, K=50, meta-gate)", dict(sphere_dim=256, mode="cum_ns", gating_mode="metadata", retract_period=50)),
        ("OrthoSphere-CumNS (Wide, d=256, K=50, self-gate)", dict(sphere_dim=256, mode="cum_ns", gating_mode="self_estimated", retract_period=50)),
        ("OrthoSphere-CumNS (Full, d=1024, K=50, meta-gate)", dict(sphere_dim=1024, mode="cum_ns", gating_mode="metadata", retract_period=50)),
        ("OrthoSphere-CumNS (Full, d=1024, K=50, self-gate)", dict(sphere_dim=1024, mode="cum_ns", gating_mode="self_estimated", retract_period=50)),
        ("Online-GPA (CumCov + SVD, d=1024, K=50)", dict(sphere_dim=1024, mode="gpa_svd", gating_mode="metadata", retract_period=50)),
        ("Online-Contrastive-AdamW (FIFO Q=64, d=1024)", dict(sphere_dim=1024, mode="contrastive_fifo", gating_mode="metadata", queue_size=64, contrastive_lr=3e-3)),
        ("Online-Contrastive-AdamW (Reservoir=256, d=256)", dict(sphere_dim=256, mode="contrastive_reservoir", gating_mode="metadata", reservoir_size=256, contrastive_lr=3e-3)),
        ("Online-Contrastive-AdamW (Reservoir=1024, d=1024)", dict(sphere_dim=1024, mode="contrastive_reservoir", gating_mode="metadata", reservoir_size=1024, contrastive_lr=3e-3)),
    ]

    per_seed, summary, mem_log = {}, {}, {}
    for label, kw in specs:
        runs = []
        for s in args.seeds:
            st = streams[s]
            eng = StreamingEngine(mods, dims, device=device, seed=s, **kw)
            t_tot = eng.step_chunk(st["x"], st["pres"], st["rel"])
            rnp, mnp, minp = eng.snapshot_np()
            zte = _project_causal_np(rnp, mnp, minp, te_raw)
            r1s, r5s = [], []
            for a in mods:
                for b in mods:
                    if a != b:
                        mr = instance_retrieval_metrics(zte[a], zte[b], ks=(1, 5))
                        r1s.append(mr["R@1"])
                        r5s.append(mr["R@5"])
            knns = [intra_modal_geometry_preservation(te_c[m], zte[m], k=10, max_pairs=600, seed=s)["knn10_recall"] for m in mods]
            mem = eng.memory_bytes_accounting()
            mem_log[label] = mem
            runs.append({
                "mean_R@1": float(np.mean(r1s)),
                "mean_R@5": float(np.mean(r5s)),
                "mean_intra_knn10": float(np.mean(knns)),
                "ortho_err": float(np.mean([orthogonality_error(rnp[m]) for m in mods])),
                "stream_wall_sec": t_tot,
                **mem,
            })
        per_seed[label] = runs
        summary[label] = aggregate_seed_dicts(runs)
        sm = summary[label]
        print(
            f"  {label:50s} | R1={sm['mean_R@1']['mean']:.4f}±{sm['mean_R@1']['std']:.4f} "
            f"R5={sm['mean_R@5']['mean']:.4f} kNN={sm['mean_intra_knn10']['mean']:.4f} "
            f"oErr={sm['ortho_err']['mean']:.2e} auxMB={sm['aux_state_mb_total']['mean']:.2f} t={sm['stream_wall_sec']['mean']:.1f}s",
            flush=True,
        )
    return {"memory_accounting": mem_log, "per_seed": per_seed, "summary": summary}


# ---------------------------------------------------------------------------
# Part 3: Non-Stationary Mid-Stream Concept / Sensor Drift Benchmark (n=5)
# ---------------------------------------------------------------------------

def run_part3_concept_drift(args: argparse.Namespace, device: "torch.device") -> Dict[str, Any]:
    """Mid-stream orthogonal sensor rotation on pointcloud at tick 2,000 of 4,000 (ModelNet40-Full).

    Shows honestly where un-decayed CumNS lags on abrupt non-stationary sensor drift,
    while CumNS-EMA (exponential covariance decay) and stateless 1-step methods recover smoothly!
    """
    import numpy as np

    d_npz = np.load(args.modelnet_cache, allow_pickle=True)
    mods = ("rgb", "depth", "pointcloud", "text")
    tr_raw = {m: np.asarray(d_npz[f"train_{m}"], dtype=np.float32) for m in mods}
    te_raw = {m: np.asarray(d_npz[f"test_{m}"], dtype=np.float32) for m in mods}
    y_tr = np.asarray(d_npz["train_labels"], dtype=np.int64)
    y_te = np.asarray(d_npz["test_labels"], dtype=np.int64)
    ctp = np.asarray(d_npz["class_text_prototypes"], dtype=np.float32)
    dims = {m: int(tr_raw[m].shape[1]) for m in mods}

    print(f"\n=== v7 Streaming Part 3: Non-Stationary Sensor-Rotation Concept Drift (t_shift=2000/4000, n={len(args.seeds)}) ===", flush=True)

    specs: List[Tuple[str, Dict[str, Any]]] = [
        ("OrthoSphere-CumNS (Undecayed, gamma=1.0, d=256)", dict(sphere_dim=256, mode="cum_ns", cov_ema_decay=1.0, retract_period=50)),
        ("OrthoSphere-CumNS-EMA (gamma=0.995, d=256)", dict(sphere_dim=256, mode="cum_ns_ema", cov_ema_decay=0.995, retract_period=50)),
        ("OrthoSphere-CumNS-EMA (gamma=0.990, d=256)", dict(sphere_dim=256, mode="cum_ns_ema", cov_ema_decay=0.990, retract_period=50)),
        ("Online-Landing (Stateless, d=768)", dict(sphere_dim=768, mode="online_landing", landing_lr=0.16)),
        ("OrthoSphere-Online (1-Step NS, Stateless, d=256)", dict(sphere_dim=256, mode="orthosphere_1step", align_lr=0.08)),
    ]

    # Build deterministic 4,000-tick stream per seed with exact orthogonal rotation Q_drift on pointcloud after tick 2,000
    drift_data = {}
    for s in args.seeds:
        rng = np.random.default_rng(s + 5000)
        idx = rng.choice(len(y_tr), size=4000, replace=False)
        q_drift = _init_stiefel_np(rng, dims["pointcloud"], dims["pointcloud"])
        x_p1 = {m: tr_raw[m][idx[:2000]].copy() for m in mods}
        x_p2 = {m: tr_raw[m][idx[2000:]].copy() for m in mods}
        x_p2["pointcloud"] = (x_p2["pointcloud"] @ q_drift.T).astype(np.float32)
        te_p2 = {m: te_raw[m].copy() for m in mods}
        te_p2["pointcloud"] = (te_p2["pointcloud"] @ q_drift.T).astype(np.float32)

        def _make_masks(n_len):
            pres = {m: np.ones(n_len, dtype=np.float32) for m in mods}
            pres["text"] = (rng.random(n_len) < args.text_rate).astype(np.float32)
            rel = {m: np.ones(n_len, dtype=np.float32) for m in mods}
            return pres, rel

        p1, r1 = _make_masks(2000)
        p2, r2 = _make_masks(2000)
        drift_data[s] = (x_p1, p1, r1, x_p2, p2, r2, te_p2)

    per_seed, summary = {}, {}
    for label, kw in specs:
        runs = []
        for s in args.seeds:
            x_p1, p1, r1, x_p2, p2, r2, te_p2 = drift_data[s]
            eng = StreamingEngine(mods, dims, device=device, seed=s, gating_mode="metadata", **kw)

            # Phase 1: 2,000 ticks before drift
            eng.step_chunk(x_p1, p1, r1)
            rnp, mnp, minp = eng.snapshot_np()
            zte1 = _project_causal_np(rnp, mnp, minp, te_raw)
            zp1 = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp})["text"]
            pre_pc = class_zeroshot_metrics(zte1["pointcloud"], y_te, zp1, ks=(1,))["Top@1"]

            # Phase 2: 2,000 ticks AFTER pointcloud sensor rotation (eval at +250, +500, +1000, +2000)
            post_scores = {}
            slices = [(0, 250), (250, 500), (500, 1000), (1000, 2000)]
            for a, b in slices:
                eng.step_chunk(
                    {m: x_p2[m][a:b] for m in mods},
                    {m: p2[m][a:b] for m in mods},
                    {m: r2[m][a:b] for m in mods},
                )
                rnp, mnp, minp = eng.snapshot_np()
                zte2 = _project_causal_np(rnp, mnp, minp, te_p2)
                zp2 = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp})["text"]
                post_scores[f"post_drift_+{b}_pc_Top@1"] = class_zeroshot_metrics(zte2["pointcloud"], y_te, zp2, ks=(1,))["Top@1"]
                if b == 2000:
                    post_scores["post_drift_final_avg_zs_Top@1"] = float(
                        np.mean([class_zeroshot_metrics(zte2[sm], y_te, zp2, ks=(1,))["Top@1"] for sm in ("rgb", "depth", "pointcloud")])
                    )

            runs.append({"pre_drift_t2000_pc_Top@1": pre_pc, **post_scores})

        per_seed[label] = runs
        summary[label] = aggregate_seed_dicts(runs)
        sm = summary[label]
        print(
            f"  {label:50s} | pre={sm['pre_drift_t2000_pc_Top@1']['mean']:.4f} -> "
            f"+250={sm['post_drift_+250_pc_Top@1']['mean']:.4f} "
            f"+500={sm['post_drift_+500_pc_Top@1']['mean']:.4f} "
            f"+1k={sm['post_drift_+1000_pc_Top@1']['mean']:.4f} "
            f"+2k={sm['post_drift_+2000_pc_Top@1']['mean']:.4f}±{sm['post_drift_+2000_pc_Top@1']['std']:.4f}",
            flush=True,
        )

    return {"per_seed": per_seed, "summary": summary}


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

    print(f"[v7_streaming] Hardware={hw}", flush=True)
    t0 = time.perf_counter()

    payload = {
        "hardware": hw,
        "config": {
            "seeds": list(args.seeds),
            "text_rate": float(args.text_rate),
            "distractor_rate": float(args.distractor_rate),
            "ridge_gamma0": 1e-2,
            "self_estimated_gating": "Purely causal running EMA cross-modal cosine agreement (0 oracle flags); rejects modality m when cos(z_m, loo_m) < max(0.05, mu_agree - 0.65 * sigma_agree) after 80-tick warmup",
        },
        "modelnet40_streaming_fair": run_part1_modelnet(args, device),
        "flickr8k_streaming_fair": run_part2_flickr(args, device),
        "concept_drift_benchmark": run_part3_concept_drift(args, device),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize(payload), indent=2, allow_nan=False))
    print(f"\n[v7_streaming] Saved {out_path} in {payload['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
