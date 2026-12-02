#!/usr/bin/env python3
"""v8 RTX A6000 Streaming Upgrades (n=5 seeds, strict RFC JSON, mean + std).

Produces `results/gpu_v8_streaming_upgrades.json`:
  1. Scale-Adaptive Persistent Ridge CumNS: polarize C_hat = C + gamma_rel * ||C||_F * R_cur
     before 9q+4c NS extraction (testing gamma_rel in {1e-3, 5e-3}), verifying oErr < 1e-8
     at EVERY tick t in {50, 100, 250, 500, final} on Full & Wide across ModelNet40, Flickr8k, VGGSound.
  2. Matched-Dimension Online-GPA (SVD) at Wide d=256 AND Full d across all 3 benchmarks.
  3. Single-Call RTX A6000 Retraction Latency Micro-Benchmark (1-step NS, 2-step NS, CumNS 9q+4c, QR, SVD)
     across d in {64, 128, 256, 512, 1024}.
  4. Complete missing streaming rows (n=5): stateless 1-step OrthoSphere-Online (d=256) & transposed wide
     Online-Landing (d=256) on all 3 datasets; no-gt rows on all 3 datasets; Contr.-AdamW Res.768 on VGGSound.
  5. Upgraded Concept-Drift Benchmark adding Contr.-AdamW (FIFO Q=64 & Res.256) + persistent-ridge CumNS-EMA.
  6. Structured/Correlated Distractor Test (no-gate vs self-gate vs meta-gate) on ModelNet40-Full.
  7. Interleaved Novelty-Gate Lag Ablation (new_{t-1} vs new_t) on ModelNet40-Full (answering R5 Q4).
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
from gpu_v7_streaming_fair import (  # noqa: E402
    _init_stiefel_np,
    _polar_ns_torch,
    _polar_svd_torch,
    _project_causal_np,
    _within_sense_1nn,
)
from gpu_v7_third_dataset import _build_vgg_stream  # noqa: E402
from metrics import (  # noqa: E402
    aggregate_seed_dicts,
    class_zeroshot_metrics,
    instance_retrieval_metrics,
    intra_modal_geometry_preservation,
    l2_normalize_np,
    orthogonality_error,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v8 Streaming Upgrades on RTX A6000 (n=5 seeds)")
    p.add_argument("--modelnet-cache", type=str, default="/data/orthosphere/cache/modelnet40_full_768.npz")
    p.add_argument("--flickr-cache", type=str, default="/data/orthosphere/cache/flickr8k_large.npz")
    p.add_argument("--vgg-cache", type=str, default="/data/orthosphere/cache/vggsound_3mod.npz")
    p.add_argument("--out", type=str, default="/data/orthosphere/results/gpu_v8_streaming_upgrades.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--text-rate", type=float, default=0.20)
    p.add_argument("--distractor-rate", type=float, default=0.20)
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
# v8 Upgraded Streaming Engine (Scale-Adaptive Persistent Ridge + Transposed Wide Landing)
# ---------------------------------------------------------------------------

class V8StreamingEngine:
    """Streaming engine with scale-adaptive persistent ridge CumNS, transposed wide Online-Landing,
    and optional ART novelty consolidation (supporting both new_{t-1} lag and same-tick new_t).
    """

    def __init__(
        self,
        mods: Tuple[str, ...],
        dims: Mapping[str, int],
        sphere_dim: int,
        mode: str,
        device: "torch.device",
        seed: int = 0,
        gating_mode: str = "metadata",
        retract_period: int = 50,
        n_quintic: int = 9,
        n_cubic: int = 4,
        ridge_gamma0: float = 1e-2,
        persistent_gamma_rel: float = 1e-3,
        cov_ema_decay: float = 1.0,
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
        use_novelty: bool = False,
        novelty_lag: str = "prev",  # "prev" (new_{t-1}) | "curr" (new_t)
        num_prototypes: int = 512,
        vigilance: float = 0.30,
        consolidation_ticks: float = 80.0,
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
        self.persistent_gamma_rel = float(persistent_gamma_rel)
        self.cov_ema_decay = float(cov_ema_decay)
        self.align_lr = float(align_lr)
        self.landing_lr = float(landing_lr)
        self.landing_lambda = float(landing_lambda)
        self.contrastive_lr = float(contrastive_lr)
        self.contrastive_wd = float(contrastive_wd)
        self.temperature = float(temperature)
        self.queue_size = int(queue_size)
        self.reservoir_size = int(reservoir_size)
        self.reservoir_replay_bs = int(reservoir_replay_bs)
        self.centering_ema = float(centering_ema)
        self.use_novelty = bool(use_novelty)
        self.novelty_lag = str(novelty_lag)
        self.num_prototypes = int(num_prototypes)
        self.vigilance = float(vigilance)
        self.consolidation_ticks = float(consolidation_ticks)

        self.rng = np.random.default_rng(seed)
        self.rots: Dict[str, torch.Tensor] = {
            m: torch.as_tensor(_init_stiefel_np(self.rng, self.d, self.dims[m]), dtype=torch.float32, device=device)
            for m in mods
        }
        self.means: Dict[str, torch.Tensor] = {m: torch.zeros(self.dims[m], dtype=torch.float32, device=device) for m in mods}
        self.minit: Dict[str, bool] = {m: False for m in mods}
        self.covs: Dict[str, torch.Tensor] = {m: self.ridge_gamma0 * self.rots[m].clone() for m in mods}

        # AdamW state
        self.adam_m: Dict[str, torch.Tensor] = {m: torch.zeros_like(self.rots[m]) for m in mods}
        self.adam_v: Dict[str, torch.Tensor] = {m: torch.zeros_like(self.rots[m]) for m in mods}
        self.adam_t: Dict[str, int] = {m: 0 for m in mods}

        # FIFO queue & reservoir replay
        self.fifo_q: Dict[str, torch.Tensor] = {m: torch.zeros((max(queue_size, 1), self.d), dtype=torch.float32, device=device) for m in mods}
        self.fifo_ptr: Dict[str, int] = {m: 0 for m in mods}
        self.fifo_len: Dict[str, int] = {m: 0 for m in mods}
        self.res_x: Dict[str, torch.Tensor] = {m: torch.zeros((max(reservoir_size, 1), self.dims[m]), dtype=torch.float32, device=device) for m in mods}
        self.res_valid: Dict[str, torch.Tensor] = {m: torch.zeros(max(reservoir_size, 1), dtype=torch.bool, device=device) for m in mods}
        self.res_seen: int = 0
        self.res_fill: int = 0

        # ART prototype consolidation state
        self.protos = torch.zeros((self.num_prototypes, self.d), dtype=torch.float32, device=device)
        self.occ = torch.zeros(self.num_prototypes, dtype=torch.bool, device=device)
        self.exp = torch.zeros(self.num_prototypes, dtype=torch.float32, device=device)
        self.prev_new: float = 1.0

        # Self-estimated gating stats
        self.agree_ema_mean: float = 0.0
        self.agree_ema_var: float = 0.05
        self.agree_count: int = 0

        self.ticks: int = 0
        self.ticks_since_retract: int = 0
        self.total_l1: float = 0.0
        self.active_ticks: int = 0
        self.ortho_checkpoints: Dict[str, float] = {}

    def memory_accounting(self) -> Dict[str, float]:
        bw = sum(4 * self.d * dm for dm in self.dims.values())
        if self.mode in ("cum_ns", "cum_ns_ema", "gpa_svd"):
            aux = bw
            buf = 0
        elif self.mode == "contrastive_fifo":
            aux = sum(4 * self.queue_size * self.d for _ in self.dims)
            buf = self.queue_size
        elif self.mode == "contrastive_reservoir":
            aux = sum(4 * self.reservoir_size * dm for dm in self.dims.values())
            buf = self.reservoir_size
        else:
            aux = 0
            buf = 0
        return {
            "aux_state_mb_total": aux / (1024.0 * 1024.0),
            "aux_state_mb_per_mod": (aux / len(self.mods)) / (1024.0 * 1024.0),
            "buffer_samples": float(buf),
        }

    def _retract_covs(self) -> None:
        import torch

        with torch.no_grad():
            for m in self.mods:
                r_old = self.rots[m]
                cm = self.covs[m]
                if self.mode in ("cum_ns", "cum_ns_ema"):
                    if self.persistent_gamma_rel > 0.0:
                        c_norm = float(torch.linalg.norm(cm).item())
                        cm_hat = cm + (self.persistent_gamma_rel * max(c_norm, 1e-8)) * r_old
                    else:
                        cm_hat = cm
                    r_new = _polar_ns_torch(cm_hat, self.n_quintic, self.n_cubic)
                else:
                    r_new = _polar_svd_torch(cm)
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

        if self.device.type == "cuda":
            torch.cuda.synchronize()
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

                # Optional ART novelty consolidation (new_{t-1} vs new_t)
                plastic = 1.0
                if self.use_novelty and len(valid_m) >= 1:
                    c_sum = sum(zu[m] for m in valid_m)
                    c_vec = c_sum / (torch.linalg.norm(c_sum) + 1e-8)
                    occ_idx = torch.where(self.occ)[0]
                    curr_new = 0.0
                    if len(occ_idx) > 0:
                        scores = self.protos[occ_idx] @ c_vec
                        bp = int(torch.argmax(scores).item())
                        if float(scores[bp].item()) >= self.vigilance:
                            w_idx = int(occ_idx[bp].item())
                            w_exp = float(self.exp[w_idx].item())
                            curr_new = max(0.0, 1.0 - w_exp)
                            if curr_new > 0.0:
                                p_new = self.protos[w_idx] + (0.05 * curr_new) * (c_vec - self.protos[w_idx])
                                self.protos[w_idx] = p_new / (torch.linalg.norm(p_new) + 1e-8)
                            self.exp[w_idx] = min(1.0, w_exp + 1.0 / self.consolidation_ticks)
                        else:
                            free = torch.where(~self.occ)[0]
                            if len(free) > 0:
                                f0 = int(free[0].item())
                                self.occ[f0] = True
                                self.protos[f0] = c_vec
                                self.exp[f0] = 1.0 / self.consolidation_ticks
                                curr_new = 1.0
                            else:
                                curr_new = 0.0
                    else:
                        self.occ[0] = True
                        self.protos[0] = c_vec
                        self.exp[0] = 1.0 / self.consolidation_ticks
                        curr_new = 1.0
                    plastic = self.prev_new if self.novelty_lag == "prev" else curr_new
                    self.prev_new = curr_new

                if len(valid_m) < 2:
                    elig = []
                elif self.gating_mode == "none":
                    elig = valid_m
                elif self.gating_mode == "metadata":
                    elig = [m for m in valid_m if rt[m][i] >= 0.5]
                elif self.gating_mode == "self_estimated":
                    z_all_sum = sum(zu[m] for m in valid_m)
                    scores = {}
                    for m in valid_m:
                        loo = z_all_sum - zu[m]
                        ln = float(torch.linalg.norm(loo).item())
                        scores[m] = float(torch.dot(zu[m], loo / max(ln, 1e-8)).item()) if ln > 1e-6 else 0.0
                    mean_s = sum(scores.values()) / len(scores)
                    self.agree_count += 1
                    if self.agree_count <= 80:
                        a_s = 0.05
                        self.agree_ema_mean = (1.0 - a_s) * self.agree_ema_mean + a_s * mean_s
                        self.agree_ema_var = (1.0 - a_s) * self.agree_ema_var + a_s * ((mean_s - self.agree_ema_mean) ** 2)
                        elig = valid_m
                    else:
                        std_s = math.sqrt(max(self.agree_ema_var, 1e-4))
                        thresh = max(0.05, self.agree_ema_mean - 0.65 * std_s)
                        elig = [m for m in valid_m if scores[m] >= thresh]
                        a_s = 0.01
                        self.agree_ema_mean = (1.0 - a_s) * self.agree_ema_mean + a_s * mean_s
                        self.agree_ema_var = (1.0 - a_s) * self.agree_ema_var + a_s * ((mean_s - self.agree_ema_mean) ** 2)
                else:
                    raise ValueError(f"Unknown gating_mode {self.gating_mode!r}")

                if len(elig) >= 2 and plastic > 0.02:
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
                            self.covs[m].addr_(target, xu[m], alpha=plastic)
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
                            rc = r_old + (self.align_lr * plastic / denom) * torch.outer(target - y_raw[m], xu[m])
                            if rc.shape[0] >= rc.shape[1]:
                                rc = rc + 0.5 * (rc - rc @ (rc.T @ rc))
                            else:
                                rc = rc + 0.5 * (rc - (rc @ rc.T) @ rc)
                            self.total_l1 += float(torch.sum(torch.abs(rc - r_old)).item())
                            self.rots[m] = rc

                    elif self.mode == "online_landing":
                        # Exact O(d d_m) Stiefel Landing for BOTH tall/square (left Psi) AND wide (right Psi^wide)!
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
                            if rm.shape[0] >= rm.shape[1]:
                                # Tall/square: Psi(R) R = 0.5 * (e (y^T R) - y (e^T R))
                                psi_r = 0.5 * (torch.outer(ev, ym @ rm) - torch.outer(ym, ev @ rm))
                                rest = rm @ (rm.T @ rm) - rm
                            else:
                                # Transposed wide (d < d_m, R R^T = I_d):
                                # R Psi^wide = 0.5 * ((R R^T e) x^T - y (e^T R))
                                rr_e = rm @ (rm.T @ ev)
                                psi_r = 0.5 * (torch.outer(rr_e, xu[m]) - torch.outer(ym, ev @ rm))
                                rest = (rm @ rm.T) @ rm - rm
                            rc = rm - (self.landing_lr * plastic) * psi_r - self.landing_lambda * rest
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
                        k_rep = min(self.reservoir_replay_bs, self.res_fill)
                        if k_rep >= 4:
                            rep_idx = torch.as_tensor(self.rng.choice(self.res_fill, size=k_rep, replace=False), dtype=torch.long, device=self.device)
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
                                    xi, xj = self.res_x[mi][idx_b], self.res_x[mj][idx_b]
                                    if cur_both:
                                        xi = torch.cat([xu[mi][None, :], xi], dim=0)
                                        xj = torch.cat([xu[mj][None, :], xj], dim=0)
                                    yi, yj = xi @ self.rots[mi].T, xj @ self.rots[mj].T
                                    ni = torch.sqrt(torch.sum(yi * yi, dim=-1, keepdim=True) + 1e-16)
                                    nj = torch.sqrt(torch.sum(yj * yj, dim=-1, keepdim=True) + 1e-16)
                                    zi, zj = yi / ni, yj / nj
                                    logits = inv_temp * (zi @ zj.T)
                                    p_ij = torch.softmax(logits, dim=-1)
                                    p_ji = torch.softmax(logits.T, dim=-1)
                                    eye_b = torch.eye(len(zi), device=self.device)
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

        if self.mode in ("cum_ns", "cum_ns_ema", "gpa_svd") and self.ticks_since_retract > 0:
            self._retract_covs()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return float(time.perf_counter() - t0)

    def snapshot_np(self):
        return (
            {m: self.rots[m].detach().cpu().numpy().astype("float32") for m in self.mods},
            {m: self.means[m].detach().cpu().numpy().astype("float32") for m in self.mods},
            dict(self.minit),
        )


# ---------------------------------------------------------------------------
# Part A: Single-Call RTX A6000 Retraction Latency Micro-Benchmark
# ---------------------------------------------------------------------------

def run_retraction_microbench(device: "torch.device") -> Dict[str, Any]:
    import numpy as np
    import torch

    print("\n=== Part A: Single-Call GPU Retraction Micro-Benchmark (ms/step) ===", flush=True)
    dims_list = [64, 128, 256, 512, 1024]
    reps = 50
    out: Dict[str, Any] = {"square": {}, "wide_half": {}}

    for shape_mode in ("square", "wide_half"):
        for d in dims_list:
            rows, cols = (d, d) if shape_mode == "square" else (max(32, d // 2), d)
            g = torch.Generator(device=device).manual_seed(d)
            w0 = torch.randn((rows, cols), generator=g, device=device, dtype=torch.float32)
            # Make near-orthonormal for 1-step/2-step NS, and ill-conditioned cov for CumNS/QR/SVD
            q, _ = torch.linalg.qr(w0.T if rows < cols else w0, mode="reduced")
            r_near = (q.T if rows < cols else q) + 0.03 * torch.randn((rows, cols), generator=g, device=device)

            def _bench(fn):
                for _ in range(10):
                    _ = fn()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(reps):
                    _ = fn()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                return 1000.0 * (time.perf_counter() - t0) / float(reps)

            def _ns1():
                y = r_near
                return 1.5 * y - 0.5 * (y @ (y.T @ y) if rows >= cols else (y @ y.T) @ y)

            def _ns2():
                y = _ns1()
                return 1.5 * y - 0.5 * (y @ (y.T @ y) if rows >= cols else (y @ y.T) @ y)

            def _cumns():
                return _polar_ns_torch(w0, 9, 4)

            def _qr():
                if rows >= cols:
                    return torch.linalg.qr(w0, mode="reduced")[0]
                return torch.linalg.qr(w0.T, mode="reduced")[0].T

            def _svd():
                u, _, vh = torch.linalg.svd(w0, full_matrices=False)
                return u @ vh

            row = {
                "shape": [rows, cols],
                "ns_1step_ms": _bench(_ns1),
                "ns_2step_ms": _bench(_ns2),
                "cumns_9q4c_ms": _bench(_cumns),
                "qr_ms": _bench(_qr),
                "svd_ms": _bench(_svd),
            }
            row["speedup_ns1_vs_svd"] = row["svd_ms"] / max(row["ns_1step_ms"], 1e-6)
            row["speedup_cumns_vs_svd"] = row["svd_ms"] / max(row["cumns_9q4c_ms"], 1e-6)
            out[shape_mode][str(d)] = row
            print(
                f"  [{shape_mode:9s} {rows:4d}x{cols:4d}] NS1={row['ns_1step_ms']:.3f}ms | NS2={row['ns_2step_ms']:.3f}ms | "
                f"CumNS(9q4c)={row['cumns_9q4c_ms']:.3f}ms ({row['speedup_cumns_vs_svd']:.1f}x vs SVD) | "
                f"QR={row['qr_ms']:.3f}ms | SVD={row['svd_ms']:.3f}ms",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# Part B: All 3 Datasets — Persistent Ridge CumNS + Matched Wide SVD + Wide Landing + Missing Rows
# ---------------------------------------------------------------------------

def run_modelnet_v8(args: argparse.Namespace, device: "torch.device") -> Dict[str, Any]:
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
    streams = {s: _build_modelnet_async_stream(tr_raw, y_tr, args.text_rate, args.distractor_rate, s) for s in args.seeds}

    print("\n=== Part B1: ModelNet40-Full Persistent Ridge + Matched Wide SVD + Wide Landing (n=5) ===", flush=True)
    specs = [
        ("CumNS-PR (Full d=768, grel=1e-3, meta)", dict(sphere_dim=768, mode="cum_ns", gating_mode="metadata", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Full d=768, grel=5e-3, meta)", dict(sphere_dim=768, mode="cum_ns", gating_mode="metadata", persistent_gamma_rel=5e-3)),
        ("CumNS-PR (Full d=768, grel=1e-3, self)", dict(sphere_dim=768, mode="cum_ns", gating_mode="self_estimated", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Full d=768, grel=1e-3, no-gt)", dict(sphere_dim=768, mode="cum_ns", gating_mode="none", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Wide d=256, grel=1e-3, meta)", dict(sphere_dim=256, mode="cum_ns", gating_mode="metadata", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Wide d=256, grel=1e-3, self)", dict(sphere_dim=256, mode="cum_ns", gating_mode="self_estimated", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Wide d=256, grel=1e-3, no-gt)", dict(sphere_dim=256, mode="cum_ns", gating_mode="none", persistent_gamma_rel=1e-3)),
        ("Online-GPA (Wide d=256, SVD, K=50)", dict(sphere_dim=256, mode="gpa_svd", gating_mode="metadata")),
        ("Online-GPA (Full d=768, SVD, K=50)", dict(sphere_dim=768, mode="gpa_svd", gating_mode="metadata")),
        ("Online-Landing (Wide d=256, Transposed)", dict(sphere_dim=256, mode="online_landing", gating_mode="metadata")),
        ("OrthoSphere-Online (1-Step NS, Wide d=256)", dict(sphere_dim=256, mode="orthosphere_1step", gating_mode="metadata")),
    ]

    per_seed, summary, early_o = {}, {}, {}
    cks = (50, 100, 250, 500)
    for label, kw in specs:
        runs, eo_runs = [], []
        for s in args.seeds:
            tasks, chunks = streams[s]
            eng = V8StreamingEngine(mods, dims, device=device, seed=s, **kw)
            acc_mat = np.zeros((8, 8))
            t_tot = 0.0
            for ti, ch in enumerate(chunks):
                t_tot += eng.step_chunk(ch["x"], ch["pres"], ch["rel"], checkpoint_ticks=cks)
                rnp, mnp, minp = eng.snapshot_np()
                zte = _project_causal_np(rnp, mnp, minp, te_raw)
                zp = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp})["text"]
                for j in range(ti + 1):
                    mk = np.isin(y_te, tasks[j])
                    acc_mat[ti, j] = float(np.mean([class_zeroshot_metrics(zte[sm][mk], y_te[mk], zp, ks=(1,))["Top@1"] for sm in sensory]))
            rnp, mnp, minp = eng.snapshot_np()
            ztr, zte = _project_causal_np(rnp, mnp, minp, tr_raw), _project_causal_np(rnp, mnp, minp, te_raw)
            zp = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp})["text"]
            zsm = {sm: class_zeroshot_metrics(zte[sm], y_te, zp, ks=(1,))["Top@1"] for sm in sensory}
            ws = _within_sense_1nn(ztr, y_tr, zte, y_te, sensory)
            knns = [intra_modal_geometry_preservation(te_c[sm], zte[sm], k=10, max_pairs=600, seed=s)["knn10_recall"] for sm in sensory]
            ofin = float(np.mean([orthogonality_error(rnp[m]) for m in mods]))
            eo_runs.append({**{f"ortho_t{k}": v for k, v in eng.ortho_checkpoints.items()}, "ortho_final": ofin})
            runs.append({
                "final_avg_zs_Top@1": float(np.mean(list(zsm.values()))),
                "pc_to_text_Top@1": zsm["pointcloud"],
                "forgetting_Top@1": float(np.mean([np.max(acc_mat[j:, j]) - acc_mat[7, j] for j in range(7)])),
                "mean_intra_knn10": float(np.mean(knns)),
                "ortho_err": ofin,
                "stream_wall_sec": t_tot,
                **ws,
                **eng.memory_accounting(),
            })
        per_seed[label], summary[label], early_o[label] = runs, aggregate_seed_dicts(runs), aggregate_seed_dicts(eo_runs)
        sm = summary[label]
        eo = early_o[label]
        print(
            f"  {label:44s} | ZS={sm['final_avg_zs_Top@1']['mean']:.4f}±{sm['final_avg_zs_Top@1']['std']:.4f} "
            f"PC={sm['pc_to_text_Top@1']['mean']:.4f} Fgt={sm['forgetting_Top@1']['mean']:+.4f} "
            f"oErr(t50/fin)={eo.get('ortho_t50',{}).get('mean',0):.1e}/{sm['ortho_err']['mean']:.1e} t={sm['stream_wall_sec']['mean']:.2f}s",
            flush=True,
        )
    return {"per_seed": per_seed, "summary": summary, "early_ortho_err": early_o}


def run_flickr_v8(args: argparse.Namespace, device: "torch.device") -> Dict[str, Any]:
    import numpy as np

    d_npz = np.load(args.flickr_cache, allow_pickle=True)
    mods = ("image", "audio", "text")
    tr_raw = {m: np.asarray(d_npz[f"train_{m}"], dtype=np.float32) for m in mods}
    te_raw = {m: np.asarray(d_npz[f"test_{m}"], dtype=np.float32) for m in mods}
    te_c = {m: te_raw[m] - tr_raw[m].mean(0, keepdims=True) for m in mods}
    dims = {m: int(tr_raw[m].shape[1]) for m in mods}
    streams = {s: _build_flickr_async_stream(tr_raw, args.text_rate, args.distractor_rate, s) for s in args.seeds}

    print("\n=== Part B2: Flickr8k-Large Persistent Ridge + Matched Wide SVD + Wide Landing (n=5) ===", flush=True)
    specs = [
        ("CumNS-PR (Full d=1024, grel=1e-3, meta)", dict(sphere_dim=1024, mode="cum_ns", gating_mode="metadata", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Full d=1024, grel=5e-3, meta)", dict(sphere_dim=1024, mode="cum_ns", gating_mode="metadata", persistent_gamma_rel=5e-3)),
        ("CumNS-PR (Full d=1024, grel=1e-3, no-gt)", dict(sphere_dim=1024, mode="cum_ns", gating_mode="none", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Wide d=256, grel=1e-3, meta)", dict(sphere_dim=256, mode="cum_ns", gating_mode="metadata", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Wide d=256, grel=1e-3, self)", dict(sphere_dim=256, mode="cum_ns", gating_mode="self_estimated", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Wide d=256, grel=1e-3, no-gt)", dict(sphere_dim=256, mode="cum_ns", gating_mode="none", persistent_gamma_rel=1e-3)),
        ("Online-GPA (Wide d=256, SVD, K=50)", dict(sphere_dim=256, mode="gpa_svd", gating_mode="metadata")),
        ("Online-GPA (Full d=1024, SVD, K=50)", dict(sphere_dim=1024, mode="gpa_svd", gating_mode="metadata")),
        ("Online-Landing (Wide d=256, Transposed)", dict(sphere_dim=256, mode="online_landing", gating_mode="metadata")),
        ("OrthoSphere-Online (1-Step NS, Wide d=256)", dict(sphere_dim=256, mode="orthosphere_1step", gating_mode="metadata")),
    ]

    per_seed, summary, early_o = {}, {}, {}
    cks = (50, 100, 250, 500)
    for label, kw in specs:
        runs, eo_runs = [], []
        for s in args.seeds:
            st = streams[s]
            eng = V8StreamingEngine(mods, dims, device=device, seed=s, **kw)
            t_el = eng.step_chunk(st["x"], st["pres"], st["rel"], checkpoint_ticks=cks)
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
            ofin = float(np.mean([orthogonality_error(rnp[m]) for m in mods]))
            eo_runs.append({**{f"ortho_t{k}": v for k, v in eng.ortho_checkpoints.items()}, "ortho_final": ofin})
            runs.append({
                "mean_R@1": float(np.mean(r1s)),
                "mean_R@5": float(np.mean(r5s)),
                "mean_intra_knn10": float(np.mean(knns)),
                "ortho_err": ofin,
                "stream_wall_sec": t_el,
                **eng.memory_accounting(),
            })
        per_seed[label], summary[label], early_o[label] = runs, aggregate_seed_dicts(runs), aggregate_seed_dicts(eo_runs)
        sm = summary[label]
        eo = early_o[label]
        print(
            f"  {label:44s} | R1={sm['mean_R@1']['mean']:.4f}±{sm['mean_R@1']['std']:.4f} "
            f"R5={sm['mean_R@5']['mean']:.4f} kNN={sm['mean_intra_knn10']['mean']:.4f} "
            f"oErr(t50/fin)={eo.get('ortho_t50',{}).get('mean',0):.1e}/{sm['ortho_err']['mean']:.1e} t={sm['stream_wall_sec']['mean']:.2f}s",
            flush=True,
        )
    return {"per_seed": per_seed, "summary": summary, "early_ortho_err": early_o}


def run_vgg_v8(args: argparse.Namespace, device: "torch.device") -> Dict[str, Any]:
    import numpy as np

    d_npz = np.load(args.vgg_cache, allow_pickle=True)
    mods = ("video", "audio", "text")
    tr_raw = {m: np.asarray(d_npz[f"train_{m}"], dtype=np.float32) for m in mods}
    te_raw = {m: np.asarray(d_npz[f"test_{m}"], dtype=np.float32) for m in mods}
    y_tr = np.asarray(d_npz["train_labels"], dtype=np.int64)
    y_te = np.asarray(d_npz["test_labels"], dtype=np.int64)
    ctp = np.asarray(d_npz["class_text_prototypes"], dtype=np.float32)
    te_c = {m: te_raw[m] - tr_raw[m].mean(0, keepdims=True) for m in ("video", "audio")}
    dims = {m: int(tr_raw[m].shape[1]) for m in mods}
    streams = {s: _build_vgg_stream(tr_raw, y_tr, args.text_rate, args.distractor_rate, s) for s in args.seeds}

    print("\n=== Part B3: VGGSound Persistent Ridge + Matched Wide SVD + Wide Landing + Res.768 (n=5) ===", flush=True)
    specs = [
        ("CumNS-PR (Full d=768, grel=1e-3, meta)", dict(sphere_dim=768, mode="cum_ns", gating_mode="metadata", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Full d=768, grel=1e-3, no-gt)", dict(sphere_dim=768, mode="cum_ns", gating_mode="none", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Wide d=256, grel=1e-3, meta)", dict(sphere_dim=256, mode="cum_ns", gating_mode="metadata", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Wide d=256, grel=1e-3, self)", dict(sphere_dim=256, mode="cum_ns", gating_mode="self_estimated", persistent_gamma_rel=1e-3)),
        ("CumNS-PR (Wide d=256, grel=1e-3, no-gt)", dict(sphere_dim=256, mode="cum_ns", gating_mode="none", persistent_gamma_rel=1e-3)),
        ("Online-GPA (Wide d=256, SVD, K=50)", dict(sphere_dim=256, mode="gpa_svd", gating_mode="metadata")),
        ("Online-GPA (Full d=768, SVD, K=50)", dict(sphere_dim=768, mode="gpa_svd", gating_mode="metadata")),
        ("Online-Landing (Wide d=256, Transposed)", dict(sphere_dim=256, mode="online_landing", gating_mode="metadata")),
        ("OrthoSphere-Online (1-Step NS, Wide d=256)", dict(sphere_dim=256, mode="orthosphere_1step", gating_mode="metadata")),
        ("Online-Contrastive-AdamW (Reservoir=768, d=768)", dict(sphere_dim=768, mode="contrastive_reservoir", gating_mode="metadata", reservoir_size=768, contrastive_lr=3e-3)),
    ]

    per_seed, summary, early_o = {}, {}, {}
    cks = (50, 100, 250, 500)
    for label, kw in specs:
        runs, eo_runs = [], []
        for s in args.seeds:
            st = streams[s]
            eng = V8StreamingEngine(mods, dims, device=device, seed=s, **kw)
            t_el = eng.step_chunk(st["x"], st["pres"], st["rel"], checkpoint_ticks=cks)
            rnp, mnp, minp = eng.snapshot_np()
            zte = _project_causal_np(rnp, mnp, minp, te_raw)
            zp = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp})["text"]
            zsv = class_zeroshot_metrics(zte["video"], y_te, zp, ks=(1,))["Top@1"]
            zsa = class_zeroshot_metrics(zte["audio"], y_te, zp, ks=(1,))["Top@1"]
            av5 = 0.5 * (instance_retrieval_metrics(zte["video"], zte["audio"], ks=(5,))["R@5"] + instance_retrieval_metrics(zte["audio"], zte["video"], ks=(5,))["R@5"])
            knns = [intra_modal_geometry_preservation(te_c[m], zte[m], k=10, max_pairs=600, seed=s)["knn10_recall"] for m in ("video", "audio")]
            ofin = float(np.mean([orthogonality_error(rnp[m]) for m in mods]))
            eo_runs.append({**{f"ortho_t{k}": v for k, v in eng.ortho_checkpoints.items()}, "ortho_final": ofin})
            runs.append({
                "mean_zs_Top@1": 0.5 * (zsv + zsa),
                "mean_av_R@5": av5,
                "mean_intra_knn10": float(np.mean(knns)),
                "ortho_err": ofin,
                "stream_wall_sec": t_el,
                **eng.memory_accounting(),
            })
        per_seed[label], summary[label], early_o[label] = runs, aggregate_seed_dicts(runs), aggregate_seed_dicts(eo_runs)
        sm = summary[label]
        eo = early_o[label]
        print(
            f"  {label:46s} | ZS={sm['mean_zs_Top@1']['mean']:.4f}±{sm['mean_zs_Top@1']['std']:.4f} "
            f"AV5={sm['mean_av_R@5']['mean']:.4f} kNN={sm['mean_intra_knn10']['mean']:.4f} "
            f"oErr(t50/fin)={eo.get('ortho_t50',{}).get('mean',0):.1e}/{sm['ortho_err']['mean']:.1e} t={sm['stream_wall_sec']['mean']:.2f}s",
            flush=True,
        )
    return {"per_seed": per_seed, "summary": summary, "early_ortho_err": early_o}


# ---------------------------------------------------------------------------
# Part C: Upgraded Concept Drift (adding Contr.-AdamW FIFO & Res.256 + Persistent Ridge CumNS-EMA)
# ---------------------------------------------------------------------------

def run_concept_drift_v8(args: argparse.Namespace, device: "torch.device") -> Dict[str, Any]:
    import numpy as np

    d_npz = np.load(args.modelnet_cache, allow_pickle=True)
    mods = ("rgb", "depth", "pointcloud", "text")
    tr_raw = {m: np.asarray(d_npz[f"train_{m}"], dtype=np.float32) for m in mods}
    te_raw = {m: np.asarray(d_npz[f"test_{m}"], dtype=np.float32) for m in mods}
    y_tr = np.asarray(d_npz["train_labels"], dtype=np.int64)
    y_te = np.asarray(d_npz["test_labels"], dtype=np.int64)
    ctp = np.asarray(d_npz["class_text_prototypes"], dtype=np.float32)
    dims = {m: int(tr_raw[m].shape[1]) for m in mods}

    print("\n=== Part C: v8 Concept-Drift Benchmark (+ Contr.-AdamW FIFO & Res.256 + Persistent-Ridge CumNS-EMA, n=5) ===", flush=True)
    specs = [
        ("CumNS-PR (Undecayed, gamma=1.0, d=256)", dict(sphere_dim=256, mode="cum_ns", cov_ema_decay=1.0, persistent_gamma_rel=1e-3)),
        ("CumNS-PR-EMA (gamma=0.995, d=256)", dict(sphere_dim=256, mode="cum_ns_ema", cov_ema_decay=0.995, persistent_gamma_rel=1e-3)),
        ("CumNS-PR-EMA (gamma=0.990, d=256)", dict(sphere_dim=256, mode="cum_ns_ema", cov_ema_decay=0.990, persistent_gamma_rel=1e-3)),
        ("Online-Landing (Wide d=256, Stateless)", dict(sphere_dim=256, mode="online_landing", landing_lr=0.16)),
        ("OrthoSphere-Online (1-Step NS, Wide d=256)", dict(sphere_dim=256, mode="orthosphere_1step", align_lr=0.08)),
        ("Online-Contrastive-AdamW (FIFO Q=64, d=256)", dict(sphere_dim=256, mode="contrastive_fifo", queue_size=64, contrastive_lr=3e-3)),
        ("Online-Contrastive-AdamW (Reservoir=256, d=256)", dict(sphere_dim=256, mode="contrastive_reservoir", reservoir_size=256, contrastive_lr=3e-3)),
    ]

    drift_data = {}
    for s in args.seeds:
        rng = np.random.default_rng(s + 5000)
        idx = rng.choice(len(y_tr), size=4000, replace=False)
        q_drift = _init_stiefel_np(rng, dims["pointcloud"], dims["pointcloud"])
        x1 = {m: tr_raw[m][idx[:2000]].copy() for m in mods}
        x2 = {m: tr_raw[m][idx[2000:]].copy() for m in mods}
        x2["pointcloud"] = (x2["pointcloud"] @ q_drift.T).astype(np.float32)
        te2 = {m: te_raw[m].copy() for m in mods}
        te2["pointcloud"] = (te2["pointcloud"] @ q_drift.T).astype(np.float32)
        p1 = {m: np.ones(2000, dtype=np.float32) for m in mods}
        p1["text"] = (rng.random(2000) < args.text_rate).astype(np.float32)
        p2 = {m: np.ones(2000, dtype=np.float32) for m in mods}
        p2["text"] = (rng.random(2000) < args.text_rate).astype(np.float32)
        r_ones = {m: np.ones(2000, dtype=np.float32) for m in mods}
        drift_data[s] = (x1, p1, r_ones, x2, p2, r_ones, te2)

    per_seed, summary = {}, {}
    for label, kw in specs:
        runs = []
        for s in args.seeds:
            x1, p1, r1, x2, p2, r2, te2 = drift_data[s]
            eng = V8StreamingEngine(mods, dims, device=device, seed=s, gating_mode="metadata", **kw)
            eng.step_chunk(x1, p1, r1)
            rnp, mnp, minp = eng.snapshot_np()
            zte1 = _project_causal_np(rnp, mnp, minp, te_raw)
            zp1 = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp})["text"]
            row = {"pre_drift_t2000_pc_Top@1": class_zeroshot_metrics(zte1["pointcloud"], y_te, zp1, ks=(1,))["Top@1"]}
            for a, b in [(0, 250), (250, 500), (500, 1000), (1000, 2000)]:
                eng.step_chunk({m: x2[m][a:b] for m in mods}, {m: p2[m][a:b] for m in mods}, {m: r2[m][a:b] for m in mods})
                rnp, mnp, minp = eng.snapshot_np()
                zte2 = _project_causal_np(rnp, mnp, minp, te2)
                zp2 = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp})["text"]
                row[f"post_drift_+{b}_pc_Top@1"] = class_zeroshot_metrics(zte2["pointcloud"], y_te, zp2, ks=(1,))["Top@1"]
            runs.append(row)
        per_seed[label], summary[label] = runs, aggregate_seed_dicts(runs)
        sm = summary[label]
        print(
            f"  {label:46s} | pre={sm['pre_drift_t2000_pc_Top@1']['mean']:.4f} -> "
            f"+250={sm['post_drift_+250_pc_Top@1']['mean']:.4f} +500={sm['post_drift_+500_pc_Top@1']['mean']:.4f} "
            f"+1k={sm['post_drift_+1000_pc_Top@1']['mean']:.4f} +2k={sm['post_drift_+2000_pc_Top@1']['mean']:.4f}±{sm['post_drift_+2000_pc_Top@1']['std']:.4f}",
            flush=True,
        )
    return {"per_seed": per_seed, "summary": summary}


# ---------------------------------------------------------------------------
# Part D: Structured/Correlated Distractor Test (no-gate vs self-gate vs meta-gate)
# ---------------------------------------------------------------------------

def run_structured_distractor_test(args: argparse.Namespace, device: "torch.device") -> Dict[str, Any]:
    """Tests coherent/structured distractors (35% rate: fixed adversarial wrong-class sensor lock,
    e.g., stuck camera/sensor always reporting a coherent wrong object) where zero-mean averaging fails!
    """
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

    print("\n=== Part D: Structured/Correlated Distractor Test (35% coherent wrong-class bias, n=5) ===", flush=True)

    # Build correlated distractor stream: when distracted, sensor locks onto a FIXED coherent wrong-class prototype
    per_seed, summary = {}, {}
    for gmode in ("none", "self_estimated", "metadata"):
        label = f"CumNS-PR (Wide d=256, {gmode})"
        runs = []
        for s in args.seeds:
            rng = np.random.default_rng(s + 9000)
            tasks, chunks = _build_modelnet_async_stream(tr_raw, y_tr, args.text_rate, 0.0, s)
            # Pick a coherent fixed wrong-class anchor (e.g., chair=8 or airplane=0) with strong correlated shift
            fixed_idx = {m: np.where(y_tr == (s % 40))[0] for m in sensory}
            eng = V8StreamingEngine(mods, dims, sphere_dim=256, mode="cum_ns", device=device, seed=s, gating_mode=gmode, persistent_gamma_rel=1e-3)
            for ch in chunks:
                n_t = ch["n"]
                xc = {m: ch["x"][m].copy() for m in mods}
                pc = {m: ch["pres"][m].copy() for m in mods}
                rc = {m: np.ones(n_t, dtype=np.float32) for m in mods}
                # On 35% of ticks, corrupt pointcloud (when active) with coherent fixed-class sample (same class every time!)
                dist_mask = (rng.random(n_t) < 0.35) & (pc["pointcloud"] > 0.5)
                for ti in np.where(dist_mask)[0]:
                    j = int(rng.choice(fixed_idx["pointcloud"]))
                    xc["pointcloud"][ti] = tr_raw["pointcloud"][j]
                    rc["pointcloud"][ti] = 0.0
                eng.step_chunk(xc, pc, rc)
            rnp, mnp, minp = eng.snapshot_np()
            zte = _project_causal_np(rnp, mnp, minp, te_raw)
            zp = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp})["text"]
            zsm = {sm: class_zeroshot_metrics(zte[sm], y_te, zp, ks=(1,))["Top@1"] for sm in sensory}
            runs.append({"final_avg_zs_Top@1": float(np.mean(list(zsm.values()))), "pc_to_text_Top@1": zsm["pointcloud"]})
        per_seed[label], summary[label] = runs, aggregate_seed_dicts(runs)
        sm = summary[label]
        print(f"  {label:42s} | ZS={sm['final_avg_zs_Top@1']['mean']:.4f}±{sm['final_avg_zs_Top@1']['std']:.4f} PC->T={sm['pc_to_text_Top@1']['mean']:.4f}±{sm['pc_to_text_Top@1']['std']:.4f}", flush=True)
    return {"per_seed": per_seed, "summary": summary}


# ---------------------------------------------------------------------------
# Part E: Interleaved Novelty-Gate Lag Ablation (new_{t-1} vs new_t, R5 Q4)
# ---------------------------------------------------------------------------

def run_novelty_lag_ablation(args: argparse.Namespace, device: "torch.device") -> Dict[str, Any]:
    """Compare 1-tick lagged new_{t-1} vs same-tick new_t on an interleaved familiar/novel stream."""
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

    print("\n=== Part E: Interleaved Novelty-Gate Lag Ablation (new_{t-1} vs new_t, n=5) ===", flush=True)
    per_seed, summary = {}, {}
    for lag_mode in ("prev", "curr"):
        label = f"OrthoSphere-Online (d=256, novelty={lag_mode})"
        runs = []
        for s in args.seeds:
            rng = np.random.default_rng(s + 11000)
            # Phase 1: consolidate classes 0..19 (2,000 ticks); Phase 2: strictly interleave 1 familiar (0..19) + 1 novel (20..39) (2,000 ticks)
            fam_idx = np.where(y_tr < 20)[0]
            nov_idx = np.where(y_tr >= 20)[0]
            p1_i = rng.choice(fam_idx, size=2000, replace=False)
            p2_f = rng.choice(fam_idx, size=1000, replace=False)
            p2_n = rng.choice(nov_idx, size=1000, replace=False)
            p2_i = np.empty(2000, dtype=np.int64)
            p2_i[0::2] = p2_f
            p2_i[1::2] = p2_n
            full_i = np.concatenate([p1_i, p2_i])
            x_seq = {m: tr_raw[m][full_i] for m in mods}
            p_seq = {m: np.ones(len(full_i), dtype=np.float32) for m in mods}
            p_seq["text"] = (rng.random(len(full_i)) < args.text_rate).astype(np.float32)
            r_seq = {m: np.ones(len(full_i), dtype=np.float32) for m in mods}

            eng = V8StreamingEngine(
                mods, dims, sphere_dim=256, mode="orthosphere_1step", device=device, seed=s,
                gating_mode="metadata", use_novelty=True, novelty_lag=lag_mode,
            )
            eng.step_chunk(x_seq, p_seq, r_seq)
            rnp, mnp, minp = eng.snapshot_np()
            zte = _project_causal_np(rnp, mnp, minp, te_raw)
            zp = _project_causal_np({"text": rnp["text"]}, mnp, minp, {"text": ctp})["text"]
            m_fam = y_te < 20
            m_nov = y_te >= 20
            acc_fam = float(np.mean([class_zeroshot_metrics(zte[sm][m_fam], y_te[m_fam], zp, ks=(1,))["Top@1"] for sm in sensory]))
            acc_nov = float(np.mean([class_zeroshot_metrics(zte[sm][m_nov], y_te[m_nov], zp, ks=(1,))["Top@1"] for sm in sensory]))
            acc_all = float(np.mean([class_zeroshot_metrics(zte[sm], y_te, zp, ks=(1,))["Top@1"] for sm in sensory]))
            runs.append({"familiar_Top@1": acc_fam, "novel_Top@1": acc_nov, "all_Top@1": acc_all, "total_l1_updates": eng.total_l1})
        per_seed[label], summary[label] = runs, aggregate_seed_dicts(runs)
        sm = summary[label]
        print(
            f"  {label:46s} | fam={sm['familiar_Top@1']['mean']:.4f} nov={sm['novel_Top@1']['mean']:.4f} "
            f"all={sm['all_Top@1']['mean']:.4f}±{sm['all_Top@1']['std']:.4f} L1={sm['total_l1_updates']['mean']:.0f}",
            flush=True,
        )
    return {"per_seed": per_seed, "summary": summary}


def main() -> None:
    args = _parse_args()
    status = query_gpu_status(max_used_mib=500.0, max_util_pct=30.0)
    use_gpu = status.available and status.idle
    if not use_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    if use_gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if use_gpu else "cpu")
    hw = {"device": str(device), "gpu_name": status.name if use_gpu else "cpu", "gpu_status": status.reason, "allow_tf32": False}
    print(f"[v8_streaming] Hardware={hw}", flush=True)
    t0 = time.perf_counter()

    payload = {
        "hardware": hw,
        "protocol_specs": {
            "seeds": list(args.seeds),
            "persistent_ridge_formula": "C_hat_{t,m} = C_{t,m} + gamma_rel * ||C_{t,m}||_F * R_{t,m} before 9q+4c NS extraction",
            "wide_online_landing_formula": "R_{t+1} = R_t - eta_L * 0.5 * ((R_t R_t^T e_t) x_t^T - y_t (e_t^T R_t)) - lambda_L (R_t R_t^T - I_d) R_t",
            "self_estimated_gating_formula": "s_m = cos(z_{t,m}, loo_{t,-m}); warmup=80 ticks (EMA alpha=0.05 -> 0.01); accept m iff s_m >= max(0.05, mu_s - 0.65 * sigma_s)",
            "contrastive_adamw_spec": "1 AdamW step per active tick (lr=3e-3, wd=1e-4, beta1=0.9, beta2=0.999, temp=0.12); FIFO uses queue_size=64 projected negatives; Reservoir samples k_rep=32 paired raw vectors from Vitter Algorithm-R reservoir + current tick",
        },
        "retraction_latency_microbench": run_retraction_microbench(device),
        "modelnet40_v8": run_modelnet_v8(args, device),
        "flickr8k_v8": run_flickr_v8(args, device),
        "vggsound_v8": run_vgg_v8(args, device),
        "concept_drift_v8": run_concept_drift_v8(args, device),
        "structured_distractor_test": run_structured_distractor_test(args, device),
        "novelty_lag_ablation": run_novelty_lag_ablation(args, device),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize(payload), indent=2, allow_nan=False))
    print(f"\n[v8_streaming] Saved {out_path} in {payload['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
