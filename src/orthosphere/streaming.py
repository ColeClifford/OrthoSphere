"""Standalone online continual multimodal concept store (zero backprop, zero replay).

Implements an ART-style unit-sphere prototype memory coupled with local leave-one-out
delta rotation and 1-step Newton-Schulz Stiefel retraction, with independent ablation
toggles for three general online streaming hygiene mechanisms:

1. **Stiefel orthogonality retraction** (``use_ortho``): 1-step cubic Newton-Schulz
   preventing low-rank cone collapse under continual rank-1 updates.
2. **Online mean-centering / center-surround hygiene** (``use_centering``): removes
   shared positive-orthant DC bias from ReLU-like encoders before isometric rotation.
3. **Co-localization / reliability gating** (``use_coloc_gating``): decouples full-range
   recognition from cross-modal alignment so spurious distant distractors cannot corrupt
   or churn alignment weights.
4. **Critical-period novelty-gated consolidation** (``use_novelty_consolidation``):
   gates rotation plasticity by previous-tick prototype novelty ``prev_new`` so
   consolidated concepts incur zero synaptic churn and saturated dictionaries cannot leak.

Also provides two zero-replay streaming baselines on the identical tick interface:
* ``OnlineGPAStore`` (streaming EMA cross-covariance + SVD polar retraction),
* ``OnlineContrastiveStore`` (online sliding-window InfoNCE SGD, no replay buffer).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from orthosphere.loss import EPS
from orthosphere.mub import init_modality_rotations


def _norm_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.sqrt(np.dot(v, v) + EPS * EPS))
    return v / n


def _norm_rows(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + EPS * EPS)


@dataclass(frozen=True)
class StreamingConfig:
    """Configuration for the online continual multimodal concept store."""

    sphere_dim: int = 16
    num_prototypes: int = 32
    vigilance: float = 0.80
    proto_lr: float = 0.05
    align_lr: float = 0.12
    anchor_modality: str | None = None
    anchor_lr: float = 0.02
    delta_floor: float = 0.5
    ortho_lr: float = 0.5
    ortho_steps: int = 1
    consolidation_ticks: float = 200.0
    use_ortho: bool = True
    use_centering: bool = True
    centering_ema: float = 0.02
    centered_modalities: tuple[str, ...] | None = None  # None -> center all modalities
    use_coloc_gating: bool = True
    coloc_threshold: float = 0.5
    use_novelty_consolidation: bool = True
    consolidation_mode: str = "prev_new"  # "prev_new" | "naive_exp" | "none"
    init_mode: str = "mub"
    seed: int = 0


class OnlineConceptStore:
    """Zero-backprop continual multimodal concept store on S^{d-1}."""

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        cfg: StreamingConfig = StreamingConfig(),
    ) -> None:
        self.cfg = cfg
        self.sphere_dim = int(cfg.sphere_dim)
        self.modality_dims: dict[str, int] = {k: int(v) for k, v in modality_dims.items()}
        self.modalities: tuple[str, ...] = tuple(self.modality_dims.keys())
        self._centered_set = (
            set(self.modalities)
            if cfg.centered_modalities is None
            else set(cfg.centered_modalities)
        )

        init_rots = init_modality_rotations(
            self.modality_dims, self.sphere_dim, mode=cfg.init_mode, seed=cfg.seed, dtype=np.float32
        )
        self.rotations: dict[str, np.ndarray] = {m: init_rots[m].astype(np.float64) for m in self.modalities}
        self.running_mean: dict[str, np.ndarray] = {
            m: np.zeros((d_m,), dtype=np.float64) for m, d_m in self.modality_dims.items()
        }
        self.mean_initialized: dict[str, bool] = {m: False for m in self.modalities}

        # ART-style unit-sphere prototype dictionary
        self.prototypes = np.zeros((int(cfg.num_prototypes), self.sphere_dim), dtype=np.float64)
        self.occupied = np.zeros((int(cfg.num_prototypes),), dtype=bool)
        self.experience = np.zeros((int(cfg.num_prototypes),), dtype=np.float64)
        self.prev_new: float = 1.0
        self.prev_winner_exp: float = 0.0

        # Exact synaptic update accounting
        self.ticks: int = 0
        self.active_update_ticks: int = 0
        self.total_l1_updates: float = 0.0
        self.total_l2_updates: float = 0.0
        self.per_mod_l1_updates: dict[str, float] = {m: 0.0 for m in self.modalities}

    def _preprocess(
        self,
        m: str,
        x: np.ndarray,
        background_mean: Mapping[str, np.ndarray] | None = None,
        update_stats: bool = False,
    ) -> np.ndarray:
        v = np.asarray(x, dtype=np.float64)
        if self.cfg.use_centering and m in self._centered_set:
            if background_mean is not None and m in background_mean:
                v = v - np.asarray(background_mean[m], dtype=np.float64)
            else:
                if update_stats:
                    if not self.mean_initialized[m]:
                        self.running_mean[m] = v.copy()
                        self.mean_initialized[m] = True
                    else:
                        a = float(self.cfg.centering_ema)
                        self.running_mean[m] = (1.0 - a) * self.running_mean[m] + a * v
                if self.mean_initialized[m]:
                    v = v - self.running_mean[m]
        return v

    def step(
        self,
        obs: Mapping[str, np.ndarray],
        present_mask: Mapping[str, float] | None = None,
        reliability_mask: Mapping[str, float] | None = None,
        background_mean: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, float | int]:
        """Process one streaming multimodal tick (1 sample, zero backprop, zero replay)."""
        self.ticks += 1
        active: list[str] = []
        x_unit: dict[str, np.ndarray] = {}
        y_raw: dict[str, np.ndarray] = {}
        z_unit: dict[str, np.ndarray] = {}

        for m in self.modalities:
            if m not in obs:
                continue
            pres = 1.0 if present_mask is None else float(present_mask.get(m, 0.0))
            if pres <= 0.5:
                continue
            v = self._preprocess(m, obs[m], background_mean=background_mean, update_stats=True)
            v_norm = float(np.sqrt(np.dot(v, v)))
            if v_norm < 1e-6:
                continue
            xu = v / v_norm
            y = self.rotations[m] @ xu
            zu = _norm_vec(y)
            active.append(m)
            x_unit[m] = xu
            y_raw[m] = y
            z_unit[m] = zu

        if not active:
            self.prev_new = 0.0
            self.prev_winner_exp = 0.0
            return {"winner": -1, "plastic": 0.0, "tick_l1": 0.0}

        # 1) Full-range multimodal consensus for recognition / ART prototype resonance
        consensus = _norm_vec(sum(z_unit[m] for m in active))

        # Determine plasticity gate from previous tick BEFORE updating prototypes
        if not self.cfg.use_novelty_consolidation or self.cfg.consolidation_mode == "none":
            plastic = 1.0
        elif self.cfg.consolidation_mode == "prev_new":
            plastic = float(np.clip(self.prev_new, 0.0, 1.0))
        elif self.cfg.consolidation_mode == "naive_exp":
            # Demonstrates the saturated-dictionary churn trap: when unmatched (winner=-1),
            # prev_winner_exp == 0 -> 1 - 0 == 1.0 leaks full plasticity!
            plastic = float(np.clip(1.0 - self.prev_winner_exp, 0.0, 1.0))
        else:
            raise ValueError(f"Unknown consolidation_mode {self.cfg.consolidation_mode!r}")

        # 2) ART prototype matching, allocation, and consolidation
        occ_idx = np.where(self.occupied)[0]
        winner = -1
        if len(occ_idx) > 0:
            scores = self.prototypes[occ_idx] @ consensus
            best_pos = int(np.argmax(scores))
            if float(scores[best_pos]) >= float(self.cfg.vigilance):
                winner = int(occ_idx[best_pos])

        if winner >= 0:
            w_exp = float(self.experience[winner])
            novelty = max(0.0, 1.0 - w_exp)
            # Consolidated prototypes freeze smoothly as experience -> 1
            p_step = float(self.cfg.proto_lr) * novelty
            if p_step > 0.0:
                self.prototypes[winner] = _norm_vec(
                    self.prototypes[winner] + p_step * (consensus - self.prototypes[winner])
                )
            self.experience[winner] = min(1.0, w_exp + 1.0 / max(float(self.cfg.consolidation_ticks), 1.0))
            curr_winner_exp = float(self.experience[winner])
        else:
            free_idx = np.where(~self.occupied)[0]
            if len(free_idx) > 0:
                winner = int(free_idx[0])
                self.occupied[winner] = True
                self.prototypes[winner] = consensus.copy()
                self.experience[winner] = 1.0 / max(float(self.cfg.consolidation_ticks), 1.0)
                novelty = 1.0
                curr_winner_exp = float(self.experience[winner])
            else:
                # Dictionary saturated & unmatched
                novelty = 0.0
                curr_winner_exp = 0.0

        # 3) Co-localization / reliability gating for cross-modal alignment updates
        eligible: list[str] = []
        for m in active:
            if self.cfg.use_coloc_gating and reliability_mask is not None:
                rel = float(reliability_mask.get(m, 1.0))
                if rel < float(self.cfg.coloc_threshold):
                    continue
            eligible.append(m)

        tick_l1 = 0.0
        tick_l2 = 0.0
        if len(eligible) >= 2 and plastic > 0.02:
            z_elig_sum = sum(z_unit[m] for m in eligible)
            updated_any = False
            for m in eligible:
                loo = z_elig_sum - z_unit[m]
                loo_n = float(np.sqrt(np.dot(loo, loo)))
                if loo_n < 1e-6:
                    continue
                target = loo / loo_n
                eta = (
                    float(self.cfg.anchor_lr)
                    if (self.cfg.anchor_modality == m)
                    else float(self.cfg.align_lr)
                )
                xu = x_unit[m]
                denom = float(np.dot(xu, xu)) + float(self.cfg.delta_floor)
                err = target - y_raw[m]
                r_old = self.rotations[m]
                r_new = r_old + (eta * plastic / max(denom, EPS)) * np.outer(err, xu)

                if self.cfg.use_ortho:
                    beta = float(self.cfg.ortho_lr)
                    for _ in range(int(self.cfg.ortho_steps)):
                        r_new = r_new + beta * (r_new - r_new @ (r_new.T @ r_new))

                delta = r_new - r_old
                d_l1 = float(np.sum(np.abs(delta)))
                d_l2 = float(np.sqrt(np.sum(delta * delta)))
                tick_l1 += d_l1
                tick_l2 += d_l2
                self.per_mod_l1_updates[m] += d_l1
                self.rotations[m] = r_new
                updated_any = True

            if updated_any:
                self.active_update_ticks += 1
                self.total_l1_updates += tick_l1
                self.total_l2_updates += tick_l2

        self.prev_new = novelty
        self.prev_winner_exp = curr_winner_exp
        return {"winner": winner, "plastic": plastic, "tick_l1": tick_l1}

    def project(
        self,
        modality: str,
        x: np.ndarray,
        background_mean: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Project batch ``(N, d_m)`` from ``modality`` onto S^{d-1}."""
        arr = np.asarray(x, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if self.cfg.use_centering and modality in self._centered_set:
            if background_mean is not None and modality in background_mean:
                arr = arr - np.asarray(background_mean[modality], dtype=np.float64)[None, :]
            elif self.mean_initialized[modality]:
                arr = arr - self.running_mean[modality][None, :]
        arr_u = _norm_rows(arr)
        y = arr_u @ self.rotations[modality].T
        z = _norm_rows(y).astype(np.float32)
        return z[0] if single else z

    def orthogonality_error(self, modalities: Iterable[str] | None = None) -> float:
        names = self.modalities if modalities is None else tuple(modalities)
        errs = []
        for m in names:
            r = self.rotations[m]
            diff = r.T @ r - np.eye(self.modality_dims[m], dtype=np.float64)
            errs.append(float(np.sum(diff * diff)))
        return float(np.mean(errs)) if errs else 0.0

    def prototype_diagnostics(self) -> dict[str, float | int]:
        occ = np.where(self.occupied)[0]
        n_occ = int(len(occ))
        if n_occ < 2:
            return {"active_prototypes": n_occ, "mean_proto_cosine": 1.0 if n_occ == 1 else 0.0}
        p = self.prototypes[occ]
        sim = p @ p.T
        mask = ~np.eye(n_occ, dtype=bool)
        return {
            "active_prototypes": n_occ,
            "mean_proto_cosine": float(np.mean(sim[mask])),
        }


class OnlineGPAStore:
    """Streaming Generalized Orthogonal Procrustes baseline (EMA cross-covariance + SVD)."""

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        sphere_dim: int = 16,
        ema: float = 0.02,
        use_centering: bool = True,
        centering_ema: float = 0.02,
        use_coloc_gating: bool = True,
        coloc_threshold: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.sphere_dim = int(sphere_dim)
        self.ema = float(ema)
        self.use_centering = bool(use_centering)
        self.centering_ema = float(centering_ema)
        self.use_coloc_gating = bool(use_coloc_gating)
        self.coloc_threshold = float(coloc_threshold)
        self.modality_dims = {k: int(v) for k, v in modality_dims.items()}
        self.modalities = tuple(self.modality_dims.keys())

        init_rots = init_modality_rotations(
            self.modality_dims, self.sphere_dim, mode="mub", seed=seed, dtype=np.float32
        )
        self.rotations = {m: init_rots[m].astype(np.float64) for m in self.modalities}
        self.cross_cov = {m: self.rotations[m].copy() for m in self.modalities}
        self.running_mean = {m: np.zeros((dm,), dtype=np.float64) for m, dm in self.modality_dims.items()}
        self.mean_initialized = {m: False for m in self.modalities}

        self.ticks = 0
        self.active_update_ticks = 0
        self.total_l1_updates = 0.0
        self.total_l2_updates = 0.0

    def step(
        self,
        obs: Mapping[str, np.ndarray],
        present_mask: Mapping[str, float] | None = None,
        reliability_mask: Mapping[str, float] | None = None,
        background_mean: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, float]:
        self.ticks += 1
        eligible: list[str] = []
        x_u: dict[str, np.ndarray] = {}
        z_u: dict[str, np.ndarray] = {}

        for m in self.modalities:
            if m not in obs:
                continue
            if present_mask is not None and float(present_mask.get(m, 0.0)) <= 0.5:
                continue
            if self.use_coloc_gating and reliability_mask is not None:
                if float(reliability_mask.get(m, 1.0)) < self.coloc_threshold:
                    continue
            v = np.asarray(obs[m], dtype=np.float64)
            if self.use_centering:
                if background_mean is not None and m in background_mean:
                    v = v - np.asarray(background_mean[m], dtype=np.float64)
                else:
                    if not self.mean_initialized[m]:
                        self.running_mean[m] = v.copy()
                        self.mean_initialized[m] = True
                    else:
                        self.running_mean[m] = (1.0 - self.centering_ema) * self.running_mean[m] + self.centering_ema * v
                    v = v - self.running_mean[m]
            vn = float(np.sqrt(np.dot(v, v)))
            if vn < 1e-6:
                continue
            xu = v / vn
            eligible.append(m)
            x_u[m] = xu
            z_u[m] = _norm_vec(self.rotations[m] @ xu)

        tick_l1 = 0.0
        if len(eligible) >= 2:
            z_sum = sum(z_u[m] for m in eligible)
            for m in eligible:
                loo = z_sum - z_u[m]
                ln = float(np.sqrt(np.dot(loo, loo)))
                if ln < 1e-6:
                    continue
                target = loo / ln
                self.cross_cov[m] = (1.0 - self.ema) * self.cross_cov[m] + self.ema * np.outer(target, x_u[m])
                u, _, vt = np.linalg.svd(self.cross_cov[m], full_matrices=False)
                r_new = u @ vt
                delta = r_new - self.rotations[m]
                tick_l1 += float(np.sum(np.abs(delta)))
                self.total_l2_updates += float(np.sqrt(np.sum(delta * delta)))
                self.rotations[m] = r_new
            self.total_l1_updates += tick_l1
            self.active_update_ticks += 1
        return {"tick_l1": tick_l1}

    def project(
        self,
        modality: str,
        x: np.ndarray,
        background_mean: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if self.use_centering:
            if background_mean is not None and modality in background_mean:
                arr = arr - np.asarray(background_mean[modality], dtype=np.float64)[None, :]
            elif self.mean_initialized[modality]:
                arr = arr - self.running_mean[modality][None, :]
        z = _norm_rows(_norm_rows(arr) @ self.rotations[modality].T).astype(np.float32)
        return z[0] if single else z

    def orthogonality_error(self) -> float:
        errs = [
            float(np.sum((self.rotations[m].T @ self.rotations[m] - np.eye(self.modality_dims[m])) ** 2))
            for m in self.modalities
        ]
        return float(np.mean(errs))


class OnlineContrastiveStore:
    """Streaming online InfoNCE SGD baseline with short recency queue (zero class replay)."""

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        sphere_dim: int = 16,
        lr: float = 0.04,
        temperature: float = 0.15,
        queue_size: int = 16,
        use_centering: bool = True,
        centering_ema: float = 0.02,
        use_coloc_gating: bool = True,
        coloc_threshold: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.sphere_dim = int(sphere_dim)
        self.lr = float(lr)
        self.inv_temp = 1.0 / float(temperature)
        self.queue_size = int(queue_size)
        self.use_centering = bool(use_centering)
        self.centering_ema = float(centering_ema)
        self.use_coloc_gating = bool(use_coloc_gating)
        self.coloc_threshold = float(coloc_threshold)
        self.modality_dims = {k: int(v) for k, v in modality_dims.items()}
        self.modalities = tuple(self.modality_dims.keys())

        init_rots = init_modality_rotations(
            self.modality_dims, self.sphere_dim, mode="mub", seed=seed, dtype=np.float32
        )
        self.weights = {m: init_rots[m].astype(np.float64) for m in self.modalities}
        self.running_mean = {m: np.zeros((dm,), dtype=np.float64) for m, dm in self.modality_dims.items()}
        self.mean_initialized = {m: False for m in self.modalities}
        self.queue: dict[str, list[np.ndarray]] = {m: [] for m in self.modalities}

        self.ticks = 0
        self.active_update_ticks = 0
        self.total_l1_updates = 0.0
        self.total_l2_updates = 0.0

    def step(
        self,
        obs: Mapping[str, np.ndarray],
        present_mask: Mapping[str, float] | None = None,
        reliability_mask: Mapping[str, float] | None = None,
        background_mean: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, float]:
        self.ticks += 1
        eligible: list[str] = []
        x_u: dict[str, np.ndarray] = {}
        y_raw: dict[str, np.ndarray] = {}
        y_norm: dict[str, float] = {}
        z_u: dict[str, np.ndarray] = {}

        for m in self.modalities:
            if m not in obs:
                continue
            if present_mask is not None and float(present_mask.get(m, 0.0)) <= 0.5:
                continue
            if self.use_coloc_gating and reliability_mask is not None:
                if float(reliability_mask.get(m, 1.0)) < self.coloc_threshold:
                    continue
            v = np.asarray(obs[m], dtype=np.float64)
            if self.use_centering:
                if background_mean is not None and m in background_mean:
                    v = v - np.asarray(background_mean[m], dtype=np.float64)
                else:
                    if not self.mean_initialized[m]:
                        self.running_mean[m] = v.copy()
                        self.mean_initialized[m] = True
                    else:
                        self.running_mean[m] = (1.0 - self.centering_ema) * self.running_mean[m] + self.centering_ema * v
                    v = v - self.running_mean[m]
            vn = float(np.sqrt(np.dot(v, v)))
            if vn < 1e-6:
                continue
            xu = v / vn
            y = self.weights[m] @ xu
            yn = float(np.sqrt(np.dot(y, y) + EPS * EPS))
            eligible.append(m)
            x_u[m] = xu
            y_raw[m] = y
            y_norm[m] = yn
            z_u[m] = y / yn

        tick_l1 = 0.0
        if len(eligible) >= 2:
            # Analytic gradient of 1-sample InfoNCE against the recency queue (no replay!)
            grads = {m: np.zeros_like(self.weights[m]) for m in eligible}
            n_pairs = 0
            for i in range(len(eligible)):
                for j in range(i + 1, len(eligible)):
                    mi, mj = eligible[i], eligible[j]
                    n_pairs += 1
                    for src, dst in ((mi, mj), (mj, mi)):
                        negs = self.queue[dst]
                        keys = np.vstack([z_u[dst][None, :]] + ([np.stack(negs, axis=0)] if negs else []))
                        logits = self.inv_temp * (keys @ z_u[src])
                        logits -= np.max(logits)
                        probs = np.exp(logits)
                        probs /= np.sum(probs)
                        # dL / dz_src = inv_temp * (sum_k p_k k - k_0)
                        grad_z = self.inv_temp * (probs @ keys - keys[0])
                        # Chain through L2 normalization: dL/dy = (grad_z - (grad_z . z) z) / ||y||
                        grad_y = (grad_z - float(np.dot(grad_z, z_u[src])) * z_u[src]) / y_norm[src]
                        grads[src] += np.outer(grad_y, x_u[src])

            scale = self.lr / float(max(n_pairs, 1))
            for m in eligible:
                delta = -scale * grads[m]
                self.weights[m] = self.weights[m] + delta
                tick_l1 += float(np.sum(np.abs(delta)))
                self.total_l2_updates += float(np.sqrt(np.sum(delta * delta)))
            self.total_l1_updates += tick_l1
            self.active_update_ticks += 1

            # Push current projections to short recency queue
            for m in eligible:
                self.queue[m].append(z_u[m].copy())
                if len(self.queue[m]) > self.queue_size:
                    self.queue[m].pop(0)

        return {"tick_l1": tick_l1}

    def project(
        self,
        modality: str,
        x: np.ndarray,
        background_mean: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if self.use_centering:
            if background_mean is not None and modality in background_mean:
                arr = arr - np.asarray(background_mean[modality], dtype=np.float64)[None, :]
            elif self.mean_initialized[modality]:
                arr = arr - self.running_mean[modality][None, :]
        z = _norm_rows(_norm_rows(arr) @ self.weights[modality].T).astype(np.float32)
        return z[0] if single else z

    def orthogonality_error(self) -> float:
        errs = [
            float(np.sum((self.weights[m].T @ self.weights[m] - np.eye(self.modality_dims[m])) ** 2))
            for m in self.modalities
        ]
        return float(np.mean(errs))
