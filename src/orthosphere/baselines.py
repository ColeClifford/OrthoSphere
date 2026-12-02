"""Competing multimodal alignment baselines on identical inputs.

Implements six standard baselines with a unified interface (``fit``, ``project``,
``project_all``, ``parameter_count``, ``add_modality``):
1. ``PairwiseCLIPAligner``: Pairwise symmetric InfoNCE (both pairwise-head O(M^2)
   and shared-head O(M)-param / O(M^2)-loss variants).
2. ``AnchorCLIPAligner``: Fixed-anchor InfoNCE (ImageBind / LanguageBind style).
3. ``SymileAligner``: Multilinear total-correlation contrastive loss (Saporta et al., 2024).
4. ``GRAMAligner``: Gramian parallelotope volume minimization (Cicchetti et al., 2025).
5. ``GPAAligner``: Generalized Orthogonal Procrustes Analysis (Gower, 1975).
6. ``UnconstrainedMLPAligner``: Unconstrained 2-layer nonlinear MLP projector.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from orthosphere.loss import EPS, l2_normalize, multimodal_invariance_loss, susreg_loss, uniform_sphere_quantiles
from orthosphere.mub import haar_orthonormal


@dataclass(frozen=True)
class BaselineConfig:
    """Shared training configuration for gradient-based baselines."""

    steps: int = 400
    lr: float = 2e-2
    batch_size: int | None = 64
    init_logit_scale: float = float(np.log(10.0))
    max_logit_scale: float = float(np.log(100.0))
    weight_decay: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-8
    seed: int = 0


def _adam_optimize(
    loss_fn,
    init_params: dict,
    x_data: dict[str, jax.Array],
    mask_data: dict[str, jax.Array],
    n_total: int,
    cfg: BaselineConfig,
) -> tuple[dict, list[float]]:
    """Pure-JAX Adam loop shared across all gradient baselines for fair comparison."""
    batch_size = n_total if cfg.batch_size is None else min(int(cfg.batch_size), n_total)
    grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    m_state = jax.tree.map(jnp.zeros_like, init_params)
    v_state = jax.tree.map(jnp.zeros_like, init_params)
    beta1, beta2, eps = float(cfg.beta1), float(cfg.beta2), float(cfg.adam_eps)
    lr = float(cfg.lr)
    wd = float(cfg.weight_decay)

    @jax.jit
    def step_fn(params, ms, vs, grads, step_idx):
        t = step_idx + 1.0
        ms = jax.tree.map(lambda m_, g_: beta1 * m_ + (1.0 - beta1) * g_, ms, grads)
        vs = jax.tree.map(lambda v_, g_: beta2 * v_ + (1.0 - beta2) * (g_ * g_), vs, grads)
        bc1 = 1.0 - beta1 ** t
        bc2 = 1.0 - beta2 ** t
        params = jax.tree.map(
            lambda p_, m_, v_: p_ - lr * ((m_ / bc1) / (jnp.sqrt(v_ / bc2) + eps) + wd * p_),
            params,
            ms,
            vs,
        )
        return params, ms, vs

    params = init_params
    losses: list[float] = []
    key = jax.random.PRNGKey(cfg.seed)
    present = tuple(x_data.keys())

    for step in range(int(cfg.steps)):
        key, k_batch, k_step = jax.random.split(key, 3)
        if batch_size < n_total:
            idx = jax.random.choice(k_batch, n_total, shape=(batch_size,), replace=False)
            bx = {m: x_data[m][idx] for m in present}
            bm = {m: mask_data[m][idx] for m in present}
        else:
            bx, bm = x_data, mask_data

        loss_val, grads = grad_fn(params, bx, bm, k_step)
        params, m_state, v_state = step_fn(
            params, m_state, v_state, grads, jnp.asarray(step, dtype=jnp.float32)
        )
        losses.append(float(loss_val))
    return params, losses


def _masked_symmetric_infonce(
    zi: jax.Array,
    zj: jax.Array,
    both_mask: jax.Array,
    logit_scale: jax.Array,
) -> jax.Array:
    """Symmetric InfoNCE between unit embeddings ``zi``, ``zj`` masked to active rows."""
    n = int(zi.shape[0])
    scale = jnp.exp(logit_scale)
    logits = scale * (zi @ zj.T)  # (N, N)
    valid = both_mask > 0.5
    # Exclude inactive samples from the denominator of every valid row/column
    logits_ij = jnp.where(valid[None, :], logits, -1e9)
    logits_ji = jnp.where(valid[None, :], logits.T, -1e9)

    log_p_ij = jax.nn.log_softmax(logits_ij, axis=-1)
    log_p_ji = jax.nn.log_softmax(logits_ji, axis=-1)

    diag_ij = jnp.diag(log_p_ij)
    diag_ji = jnp.diag(log_p_ji)
    w = valid.astype(zi.dtype)
    count = jnp.maximum(jnp.sum(w), 1.0)
    has_pair = (jnp.sum(w) >= 2.0).astype(zi.dtype)
    loss = -0.5 * (jnp.sum(w * diag_ij) + jnp.sum(w * diag_ji)) / count
    return has_pair * loss


def _prep_inputs(
    modalities: tuple[str, ...],
    data: Mapping[str, np.ndarray | jax.Array],
    active_mask: Mapping[str, np.ndarray | jax.Array] | None,
    normalize_inputs: bool,
) -> tuple[tuple[str, ...], dict[str, jax.Array], dict[str, jax.Array], int]:
    present = tuple(m for m in modalities if m in data)
    x_data: dict[str, jax.Array] = {}
    for m in present:
        arr = jnp.asarray(data[m], dtype=jnp.float32)
        if normalize_inputs:
            arr = l2_normalize(arr, axis=-1)
        x_data[m] = arr
    n_total = int(x_data[present[0]].shape[0])
    if active_mask is None:
        mask_data = {m: jnp.ones((n_total,), dtype=jnp.float32) for m in present}
    else:
        mask_data = {
            m: jnp.asarray(active_mask[m], dtype=jnp.float32)
            if m in active_mask
            else jnp.ones((n_total,), dtype=jnp.float32)
            for m in present
        }
    return present, x_data, mask_data, n_total


class PairwiseCLIPAligner:
    """Pairwise CLIP InfoNCE baseline (both pairwise-head O(M^2) and shared-head variants)."""

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        sphere_dim: int = 16,
        shared_head: bool = False,
        normalize_inputs: bool = True,
        seed: int = 0,
    ) -> None:
        self.sphere_dim = int(sphere_dim)
        self.shared_head = bool(shared_head)
        self.normalize_inputs = bool(normalize_inputs)
        self.modality_dims: dict[str, int] = {}
        self.weights: dict = {}
        self.log_scale: jax.Array = jnp.asarray(np.log(10.0), dtype=jnp.float32)
        self._rng = np.random.default_rng(seed)

        for name, dim in modality_dims.items():
            self.add_modality(name, dim)

    @property
    def modalities(self) -> tuple[str, ...]:
        return tuple(self.modality_dims.keys())

    def _init_w(self, d_m: int) -> jax.Array:
        if d_m <= self.sphere_dim:
            return jnp.asarray(haar_orthonormal(self._rng, self.sphere_dim, d_m), dtype=jnp.float32)
        w = self._rng.normal(scale=1.0 / np.sqrt(d_m), size=(self.sphere_dim, d_m))
        return jnp.asarray(w, dtype=jnp.float32)

    def add_modality(self, name: str, input_dim: int) -> None:
        if name in self.modality_dims:
            raise ValueError(f"Modality {name!r} already registered")
        d_m = int(input_dim)
        existing = list(self.modality_dims.keys())
        self.modality_dims[name] = d_m
        if self.shared_head:
            self.weights[name] = self._init_w(d_m)
        else:
            for other in existing:
                self.weights[(name, other)] = self._init_w(d_m)
                self.weights[(other, name)] = self._init_w(self.modality_dims[other])

    def parameter_count(self) -> int:
        if self.shared_head:
            return int(sum(self.sphere_dim * dm for dm in self.modality_dims.values()) + 1)
        total = sum(int(w.size) for w in self.weights.values())
        return int(total + 1)

    def project_pair(self, src: str, dst: str, x: np.ndarray | jax.Array) -> jax.Array:
        """Project ``src`` into the ``(src, dst)`` alignment space."""
        x_arr = jnp.asarray(x, dtype=jnp.float32)
        if self.normalize_inputs:
            x_arr = l2_normalize(x_arr, axis=-1)
        w = self.weights[src] if self.shared_head else self.weights[(src, dst)]
        return l2_normalize(x_arr @ w.T, axis=-1)

    def project(self, modality: str, x: np.ndarray | jax.Array) -> jax.Array:
        x_arr = jnp.asarray(x, dtype=jnp.float32)
        if self.normalize_inputs:
            x_arr = l2_normalize(x_arr, axis=-1)
        if self.shared_head:
            return l2_normalize(x_arr @ self.weights[modality].T, axis=-1)
        # Fallback representative projection for pairwise-head diagnostics
        partner = next(m for m in self.modalities if m != modality)
        return l2_normalize(x_arr @ self.weights[(modality, partner)].T, axis=-1)

    def project_all(self, batch: Mapping[str, np.ndarray | jax.Array]) -> dict[str, jax.Array]:
        return {m: self.project(m, x) for m, x in batch.items()}

    def fit(
        self,
        data: Mapping[str, np.ndarray | jax.Array],
        active_mask: Mapping[str, np.ndarray | jax.Array] | None = None,
        frozen_modalities: Iterable[str] = (),
        cfg: BaselineConfig = BaselineConfig(),
    ) -> list[float]:
        present, x_data, mask_data, n_total = _prep_inputs(
            self.modalities, data, active_mask, self.normalize_inputs
        )
        frozen = set(frozen_modalities)
        pairs = [(present[i], present[j]) for i in range(len(present)) for j in range(i + 1, len(present))]
        max_ls = float(cfg.max_logit_scale)

        if self.shared_head:
            trainable_keys = tuple(m for m in present if m not in frozen)
            frozen_w = {m: self.weights[m] for m in present if m in frozen}
            init_params = {
                "w": {m: self.weights[m] for m in trainable_keys},
                "log_scale": jnp.asarray(cfg.init_logit_scale, dtype=jnp.float32),
            }
            n_mod = len(present)
            tri_i, tri_j = np.triu_indices(n_mod, k=1)
            tri_i_arr = jnp.asarray(tri_i, dtype=jnp.int32)
            tri_j_arr = jnp.asarray(tri_j, dtype=jnp.int32)

            def loss_fn(params, bx, bm, _key):
                ls = jnp.clip(params["log_scale"], -2.0, max_ls)
                z_stack = jnp.stack(
                    [
                        l2_normalize(
                            bx[m] @ (params["w"][m] if m in trainable_keys else frozen_w[m]).T,
                            axis=-1,
                        )
                        for m in present
                    ],
                    axis=0,
                )  # (M, B, d)
                m_stack = jnp.stack([bm[m] for m in present], axis=0)  # (M, B)

                def pair_loss(i_idx, j_idx):
                    return _masked_symmetric_infonce(
                        z_stack[i_idx], z_stack[j_idx], m_stack[i_idx] * m_stack[j_idx], ls
                    )

                pair_losses = jax.vmap(pair_loss)(tri_i_arr, tri_j_arr)
                return jnp.mean(pair_losses)

            params, losses = _adam_optimize(loss_fn, init_params, x_data, mask_data, n_total, cfg)
            for m in trainable_keys:
                self.weights[m] = params["w"][m]
            self.log_scale = params["log_scale"]
            return losses

        # Pairwise-head O(M^2) variant
        trainable_pairs = [
            (mi, mj) for (mi, mj) in pairs if (mi not in frozen or mj not in frozen)
        ]
        # Fast vectorized path when all modalities have identical input_dim and none are frozen
        all_same_dim = len({self.modality_dims[m] for m in present}) == 1
        if all_same_dim and not frozen and len(trainable_pairs) > 0:
            mod_to_idx = {m: idx for idx, m in enumerate(present)}
            p_src_idx = jnp.asarray([mod_to_idx[mi] for mi, _ in trainable_pairs], dtype=jnp.int32)
            p_dst_idx = jnp.asarray([mod_to_idx[mj] for _, mj in trainable_pairs], dtype=jnp.int32)
            w_src_init = jnp.stack([self.weights[(mi, mj)] for mi, mj in trainable_pairs], axis=0)
            w_dst_init = jnp.stack([self.weights[(mj, mi)] for mi, mj in trainable_pairs], axis=0)
            init_params = {
                "w_src": w_src_init,
                "w_dst": w_dst_init,
                "log_scale": jnp.asarray(cfg.init_logit_scale, dtype=jnp.float32),
            }

            def loss_fn_pw_vec(params, bx, bm, _key):
                ls = jnp.clip(params["log_scale"], -2.0, max_ls)
                x_stack = jnp.stack([bx[m] for m in present], axis=0)  # (M, B, d_m)
                m_stack = jnp.stack([bm[m] for m in present], axis=0)  # (M, B)

                def one_pair(i_idx, j_idx, wi, wj):
                    zi = l2_normalize(x_stack[i_idx] @ wi.T, axis=-1)
                    zj = l2_normalize(x_stack[j_idx] @ wj.T, axis=-1)
                    return _masked_symmetric_infonce(zi, zj, m_stack[i_idx] * m_stack[j_idx], ls)

                losses_p = jax.vmap(one_pair)(p_src_idx, p_dst_idx, params["w_src"], params["w_dst"])
                return jnp.mean(losses_p)

            params, losses = _adam_optimize(loss_fn_pw_vec, init_params, x_data, mask_data, n_total, cfg)
            for idx_p, (mi, mj) in enumerate(trainable_pairs):
                self.weights[(mi, mj)] = params["w_src"][idx_p]
                self.weights[(mj, mi)] = params["w_dst"][idx_p]
            self.log_scale = params["log_scale"]
            return losses

        init_w = {}
        frozen_w = {}
        for mi, mj in trainable_pairs:
            for a, b in ((mi, mj), (mj, mi)):
                if a in frozen:
                    frozen_w[(a, b)] = self.weights[(a, b)]
                else:
                    init_w[(a, b)] = self.weights[(a, b)]

        init_params = {
            "w": init_w,
            "log_scale": jnp.asarray(cfg.init_logit_scale, dtype=jnp.float32),
        }

        def loss_fn_pw(params, bx, bm, _key):
            ls = jnp.clip(params["log_scale"], -2.0, max_ls)
            total = jnp.asarray(0.0, dtype=jnp.float32)
            for mi, mj in trainable_pairs:
                wi = params["w"][(mi, mj)] if (mi, mj) in params["w"] else frozen_w[(mi, mj)]
                wj = params["w"][(mj, mi)] if (mj, mi) in params["w"] else frozen_w[(mj, mi)]
                zi = l2_normalize(bx[mi] @ wi.T, axis=-1)
                zj = l2_normalize(bx[mj] @ wj.T, axis=-1)
                both = bm[mi] * bm[mj]
                total = total + _masked_symmetric_infonce(zi, zj, both, ls)
            return total / float(max(len(trainable_pairs), 1))

        params, losses = _adam_optimize(loss_fn_pw, init_params, x_data, mask_data, n_total, cfg)
        for k, v in params["w"].items():
            self.weights[k] = v
        self.log_scale = params["log_scale"]
        return losses


class AnchorCLIPAligner:
    """Fixed-anchor InfoNCE baseline (ImageBind / LanguageBind style)."""

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        sphere_dim: int = 16,
        anchor_modality: str | None = None,
        normalize_inputs: bool = True,
        seed: int = 0,
    ) -> None:
        self.sphere_dim = int(sphere_dim)
        self.normalize_inputs = bool(normalize_inputs)
        self.modality_dims: dict[str, int] = {}
        self.weights: dict[str, jax.Array] = {}
        self.log_scale: jax.Array = jnp.asarray(np.log(10.0), dtype=jnp.float32)
        self._rng = np.random.default_rng(seed)
        self.anchor_modality: str | None = anchor_modality

        for name, dim in modality_dims.items():
            self.add_modality(name, dim)
        if self.anchor_modality is None and self.modality_dims:
            self.anchor_modality = next(iter(self.modality_dims.keys()))

    @property
    def modalities(self) -> tuple[str, ...]:
        return tuple(self.modality_dims.keys())

    def add_modality(self, name: str, input_dim: int) -> None:
        if name in self.modality_dims:
            raise ValueError(f"Modality {name!r} already registered")
        d_m = int(input_dim)
        self.modality_dims[name] = d_m
        if d_m <= self.sphere_dim:
            w = haar_orthonormal(self._rng, self.sphere_dim, d_m)
        else:
            w = self._rng.normal(scale=1.0 / np.sqrt(d_m), size=(self.sphere_dim, d_m))
        self.weights[name] = jnp.asarray(w, dtype=jnp.float32)

    def parameter_count(self) -> int:
        # Anchor projection is frozen; count all alignment projection matrices
        return int(sum(self.sphere_dim * dm for dm in self.modality_dims.values()) + 1)

    def project(self, modality: str, x: np.ndarray | jax.Array) -> jax.Array:
        x_arr = jnp.asarray(x, dtype=jnp.float32)
        if self.normalize_inputs:
            x_arr = l2_normalize(x_arr, axis=-1)
        return l2_normalize(x_arr @ self.weights[modality].T, axis=-1)

    def project_all(self, batch: Mapping[str, np.ndarray | jax.Array]) -> dict[str, jax.Array]:
        return {m: self.project(m, x) for m, x in batch.items()}

    def fit(
        self,
        data: Mapping[str, np.ndarray | jax.Array],
        active_mask: Mapping[str, np.ndarray | jax.Array] | None = None,
        frozen_modalities: Iterable[str] = (),
        cfg: BaselineConfig = BaselineConfig(),
    ) -> list[float]:
        present, x_data, mask_data, n_total = _prep_inputs(
            self.modalities, data, active_mask, self.normalize_inputs
        )
        anchor = self.anchor_modality
        if anchor is None or anchor not in present:
            raise ValueError(f"Anchor modality {anchor!r} must be present in data")

        frozen = set(frozen_modalities) | {anchor}
        trainable = tuple(m for m in present if m not in frozen)
        if not trainable:
            return []

        anchor_w = self.weights[anchor]
        max_ls = float(cfg.max_logit_scale)
        init_params = {
            "w": {m: self.weights[m] for m in trainable},
            "log_scale": jnp.asarray(cfg.init_logit_scale, dtype=jnp.float32),
        }

        def loss_fn(params, bx, bm, _key):
            ls = jnp.clip(params["log_scale"], -2.0, max_ls)
            z_a = l2_normalize(bx[anchor] @ anchor_w.T, axis=-1)
            total = jnp.asarray(0.0, dtype=jnp.float32)
            for m in trainable:
                z_m = l2_normalize(bx[m] @ params["w"][m].T, axis=-1)
                both = bm[anchor] * bm[m]
                total = total + _masked_symmetric_infonce(z_m, z_a, both, ls)
            return total / float(len(trainable))

        params, losses = _adam_optimize(loss_fn, init_params, x_data, mask_data, n_total, cfg)
        for m in trainable:
            self.weights[m] = params["w"][m]
        self.log_scale = params["log_scale"]
        return losses


class SymileAligner:
    """Symile multilinear inner-product (MIP) total-correlation baseline (Saporta et al., 2024).

    When ``missing_drop_prob > 0`` and ``M >= 3``, applies Symile's dynamic missing-modality
    masking during training (replacing dropped modalities by 1 in the Hadamard product while
    preserving >= 2 active modalities), which breaks the M-way sign-flip gauge symmetry and
    enables strong 2-way zero-shot retrieval alongside full M-way MIP retrieval.
    """

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        sphere_dim: int = 16,
        missing_drop_prob: float = 0.35,
        normalize_inputs: bool = True,
        seed: int = 0,
    ) -> None:
        self.sphere_dim = int(sphere_dim)
        self.missing_drop_prob = float(missing_drop_prob)
        self.normalize_inputs = bool(normalize_inputs)
        self.modality_dims: dict[str, int] = {}
        self.weights: dict[str, jax.Array] = {}
        self.log_scale: jax.Array = jnp.asarray(np.log(10.0), dtype=jnp.float32)
        self._rng = np.random.default_rng(seed)

        for name, dim in modality_dims.items():
            self.add_modality(name, dim)

    @property
    def modalities(self) -> tuple[str, ...]:
        return tuple(self.modality_dims.keys())

    def add_modality(self, name: str, input_dim: int) -> None:
        if name in self.modality_dims:
            raise ValueError(f"Modality {name!r} already registered")
        d_m = int(input_dim)
        self.modality_dims[name] = d_m
        w = (
            haar_orthonormal(self._rng, self.sphere_dim, d_m)
            if d_m <= self.sphere_dim
            else self._rng.normal(scale=1.0 / np.sqrt(d_m), size=(self.sphere_dim, d_m))
        )
        self.weights[name] = jnp.asarray(w, dtype=jnp.float32)

    def parameter_count(self) -> int:
        return int(sum(self.sphere_dim * dm for dm in self.modality_dims.values()) + 1)

    def project(self, modality: str, x: np.ndarray | jax.Array) -> jax.Array:
        x_arr = jnp.asarray(x, dtype=jnp.float32)
        if self.normalize_inputs:
            x_arr = l2_normalize(x_arr, axis=-1)
        return l2_normalize(x_arr @ self.weights[modality].T, axis=-1)

    def project_all(self, batch: Mapping[str, np.ndarray | jax.Array]) -> dict[str, jax.Array]:
        return {m: self.project(m, x) for m, x in batch.items()}

    def fit(
        self,
        data: Mapping[str, np.ndarray | jax.Array],
        active_mask: Mapping[str, np.ndarray | jax.Array] | None = None,
        frozen_modalities: Iterable[str] = (),
        cfg: BaselineConfig = BaselineConfig(),
    ) -> list[float]:
        present, x_data, mask_data, n_total = _prep_inputs(
            self.modalities, data, active_mask, self.normalize_inputs
        )
        frozen = set(frozen_modalities)
        trainable = tuple(m for m in present if m not in frozen)
        frozen_w = {m: self.weights[m] for m in present if m in frozen}
        max_ls = float(cfg.max_logit_scale)
        sqrt_d = float(np.sqrt(self.sphere_dim))
        drop_p = float(self.missing_drop_prob) if len(present) >= 3 else 0.0

        init_params = {
            "w": {m: self.weights[m] for m in trainable},
            "log_scale": jnp.asarray(cfg.init_logit_scale, dtype=jnp.float32),
        }

        def loss_fn(params, bx, bm, step_key):
            ls = jnp.clip(params["log_scale"], -2.0, max_ls)
            scale = jnp.exp(ls)
            zs = []
            ms = []
            for m in present:
                wm = params["w"][m] if m in trainable else frozen_w[m]
                zs.append(l2_normalize(bx[m] @ wm.T, axis=-1))
                ms.append(bm[m])

            n_mod = len(present)
            if drop_p > 0.0:
                # Dynamic per-sample missing-modality masking (Symile-M):
                # randomly drop modalities with probability drop_p, reverting any sample
                # that would fall below 2 active modalities back to its original mask.
                orig_m = jnp.stack(ms, axis=1)  # (B, M)
                keep = (jax.random.uniform(step_key, orig_m.shape) >= drop_p).astype(jnp.float32)
                cand_m = orig_m * keep
                cand_cnt = jnp.sum(cand_m, axis=1, keepdims=True)
                eff_m = jnp.where(cand_cnt >= 2.0, cand_m, orig_m)
                ms = [eff_m[:, i] for i in range(n_mod)]

            active_counts = sum(ms)
            total = jnp.asarray(0.0, dtype=jnp.float32)
            for idx_m in range(n_mod):
                prod = jnp.ones_like(zs[idx_m])
                other_count = jnp.zeros_like(ms[idx_m])
                for idx_o in range(n_mod):
                    if idx_o == idx_m:
                        continue
                    active_o = (ms[idx_o] > 0.5)[:, None]
                    factor = jnp.where(active_o, zs[idx_o] * sqrt_d, 1.0)
                    prod = prod * factor
                    other_count = other_count + ms[idx_o]
                prod_norm = l2_normalize(prod, axis=-1)
                valid = (ms[idx_m] > 0.5) & (other_count >= 1.0) & (active_counts >= 2.0)
                logits = scale * (zs[idx_m] @ prod_norm.T)
                logits = jnp.where(valid[None, :], logits, -1e9)
                log_p = jax.nn.log_softmax(logits, axis=-1)
                w = valid.astype(jnp.float32)
                has_pair = (jnp.sum(w) >= 2.0).astype(jnp.float32)
                total = total + has_pair * (-jnp.sum(w * jnp.diag(log_p)) / jnp.maximum(jnp.sum(w), 1.0))
            return total / float(n_mod)

        params, losses = _adam_optimize(loss_fn, init_params, x_data, mask_data, n_total, cfg)
        for m in trainable:
            self.weights[m] = params["w"][m]
        self.log_scale = params["log_scale"]
        return losses


class GRAMAligner:
    """Gramian parallelotope volume minimization baseline (Cicchetti et al., ICLR 2025)."""

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        sphere_dim: int = 16,
        normalize_inputs: bool = True,
        seed: int = 0,
    ) -> None:
        self.sphere_dim = int(sphere_dim)
        self.normalize_inputs = bool(normalize_inputs)
        self.modality_dims: dict[str, int] = {}
        self.weights: dict[str, jax.Array] = {}
        self.log_scale: jax.Array = jnp.asarray(np.log(10.0), dtype=jnp.float32)
        self._rng = np.random.default_rng(seed)

        for name, dim in modality_dims.items():
            self.add_modality(name, dim)

    @property
    def modalities(self) -> tuple[str, ...]:
        return tuple(self.modality_dims.keys())

    def add_modality(self, name: str, input_dim: int) -> None:
        if name in self.modality_dims:
            raise ValueError(f"Modality {name!r} already registered")
        d_m = int(input_dim)
        self.modality_dims[name] = d_m
        w = (
            haar_orthonormal(self._rng, self.sphere_dim, d_m)
            if d_m <= self.sphere_dim
            else self._rng.normal(scale=1.0 / np.sqrt(d_m), size=(self.sphere_dim, d_m))
        )
        self.weights[name] = jnp.asarray(w, dtype=jnp.float32)

    def parameter_count(self) -> int:
        return int(sum(self.sphere_dim * dm for dm in self.modality_dims.values()) + 1)

    def project(self, modality: str, x: np.ndarray | jax.Array) -> jax.Array:
        x_arr = jnp.asarray(x, dtype=jnp.float32)
        if self.normalize_inputs:
            x_arr = l2_normalize(x_arr, axis=-1)
        return l2_normalize(x_arr @ self.weights[modality].T, axis=-1)

    def project_all(self, batch: Mapping[str, np.ndarray | jax.Array]) -> dict[str, jax.Array]:
        return {m: self.project(m, x) for m, x in batch.items()}

    def fit(
        self,
        data: Mapping[str, np.ndarray | jax.Array],
        active_mask: Mapping[str, np.ndarray | jax.Array] | None = None,
        frozen_modalities: Iterable[str] = (),
        cfg: BaselineConfig = BaselineConfig(),
    ) -> list[float]:
        present, x_data, mask_data, n_total = _prep_inputs(
            self.modalities, data, active_mask, self.normalize_inputs
        )
        frozen = set(frozen_modalities)
        trainable = tuple(m for m in present if m not in frozen)
        frozen_w = {m: self.weights[m] for m in present if m in frozen}
        max_ls = float(cfg.max_logit_scale)
        n_mod = len(present)
        eye_m = jnp.eye(n_mod, dtype=jnp.float32)
        jitter = 1e-4 * eye_m

        init_params = {
            "w": {m: self.weights[m] for m in trainable},
            "log_scale": jnp.asarray(cfg.init_logit_scale, dtype=jnp.float32),
        }

        def loss_fn(params, bx, bm, _key):
            ls = jnp.clip(params["log_scale"], -2.0, max_ls)
            scale = jnp.exp(ls)
            # Stack Z: (B, M, d) and A: (B, M)
            z_list = []
            m_list = []
            for m in present:
                wm = params["w"][m] if m in trainable else frozen_w[m]
                z_list.append(l2_normalize(bx[m] @ wm.T, axis=-1))
                m_list.append(bm[m])
            z_all = jnp.stack(z_list, axis=1)  # (B, M, d)
            a_all = jnp.stack(m_list, axis=1)  # (B, M)

            # Anchor modality 0 against tuple (1..M-1) across all (i, j) pairs:
            # G_{ij} is the M x M Gram matrix of (z_{i,0}, z_{j,1}, ..., z_{j,M-1}).
            # Missing modalities get zeroed off-diagonals and 1 on diagonal so det(G)
            # equals the exact determinant of the active submatrix.
            z0 = z_all[:, 0, :]                     # (B, d)
            z_rest = z_all[:, 1:, :]                # (B, M-1, d)
            a0 = a_all[:, 0]                        # (B,)
            a_rest = a_all[:, 1:]                   # (B, M-1)

            # Inner products between z_{i,0} and z_{j, 1..M-1}: (B, B, M-1)
            c0 = jnp.einsum("id,jkd->ijk", z0, z_rest)
            mask0 = a0[:, None, None] * a_rest[None, :, :]
            c0 = c0 * mask0

            # Inner products among z_{j, 1..M-1}: (B, M-1, M-1)
            g_rest = jnp.einsum("jkd,jld->jkl", z_rest, z_rest)
            mask_rest = a_rest[:, :, None] * a_rest[:, None, :]
            eye_r = jnp.eye(n_mod - 1, dtype=jnp.float32)
            g_rest = g_rest * mask_rest * (1.0 - eye_r[None, :, :]) + eye_r[None, :, :]

            b = z0.shape[0]
            # Assemble (B, B, M, M) Gram tensor
            g_mat = jnp.broadcast_to(eye_m, (b, b, n_mod, n_mod)).copy()
            g_mat = g_mat.at[:, :, 0, 1:].set(c0)
            g_mat = g_mat.at[:, :, 1:, 0].set(c0)
            g_mat = g_mat.at[:, :, 1:, 1:].set(jnp.broadcast_to(g_rest[None, :, :, :], (b, b, n_mod - 1, n_mod - 1)))

            # Exact parallelotope volume V = sqrt(det(G + jitter * I))
            _, logabsdet = jnp.linalg.slogdet(g_mat + jitter)
            vol = jnp.exp(0.5 * jnp.clip(logabsdet, -20.0, 20.0))  # (B, B)

            # Valid samples require anchor 0 active AND at least 1 other modality active
            valid = (a0 > 0.5) & (jnp.sum(a_rest, axis=1) >= 1.0)
            logits = -scale * vol
            logits_ij = jnp.where(valid[None, :], logits, -1e9)
            logits_ji = jnp.where(valid[None, :], logits.T, -1e9)
            log_p_ij = jax.nn.log_softmax(logits_ij, axis=-1)
            log_p_ji = jax.nn.log_softmax(logits_ji, axis=-1)
            w = valid.astype(jnp.float32)
            has_pair = (jnp.sum(w) >= 2.0).astype(jnp.float32)
            return has_pair * (-0.5 * (jnp.sum(w * jnp.diag(log_p_ij)) + jnp.sum(w * jnp.diag(log_p_ji))) / jnp.maximum(jnp.sum(w), 1.0))

        params, losses = _adam_optimize(loss_fn, init_params, x_data, mask_data, n_total, cfg)
        for m in trainable:
            self.weights[m] = params["w"][m]
        self.log_scale = params["log_scale"]
        return losses


class GPAAligner:
    """Generalized Orthogonal Procrustes Analysis (Gower, 1975) via iterative SVD."""

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        sphere_dim: int = 16,
        normalize_inputs: bool = True,
        seed: int = 0,
    ) -> None:
        self.sphere_dim = int(sphere_dim)
        self.normalize_inputs = bool(normalize_inputs)
        self.modality_dims: dict[str, int] = {}
        self.rotations: dict[str, np.ndarray] = {}
        self._rng = np.random.default_rng(seed)

        for name, dim in modality_dims.items():
            self.add_modality(name, dim)

    @property
    def modalities(self) -> tuple[str, ...]:
        return tuple(self.modality_dims.keys())

    def add_modality(self, name: str, input_dim: int) -> None:
        if name in self.modality_dims:
            raise ValueError(f"Modality {name!r} already registered")
        d_m = int(input_dim)
        if d_m > self.sphere_dim:
            raise ValueError(f"GPA requires d_m <= sphere_dim ({self.sphere_dim}), got {d_m}")
        self.modality_dims[name] = d_m
        self.rotations[name] = haar_orthonormal(self._rng, self.sphere_dim, d_m).astype(np.float32)

    def parameter_count(self) -> int:
        return int(sum(self.sphere_dim * dm for dm in self.modality_dims.values()))

    def project(self, modality: str, x: np.ndarray | jax.Array) -> jax.Array:
        arr = np.asarray(x, dtype=np.float32)
        if self.normalize_inputs:
            arr = arr / np.sqrt(np.sum(arr * arr, axis=-1, keepdims=True) + EPS * EPS)
        y = arr @ self.rotations[modality].T
        y = y / np.sqrt(np.sum(y * y, axis=-1, keepdims=True) + EPS * EPS)
        return jnp.asarray(y, dtype=jnp.float32)

    def project_all(self, batch: Mapping[str, np.ndarray | jax.Array]) -> dict[str, jax.Array]:
        return {m: self.project(m, x) for m, x in batch.items()}

    def orthogonality_error(self, modalities: Iterable[str] | None = None) -> float:
        names = self.modalities if modalities is None else tuple(modalities)
        errs = []
        for m in names:
            r = self.rotations[m].astype(np.float64)
            diff = r.T @ r - np.eye(self.modality_dims[m])
            errs.append(float(np.sum(diff * diff)))
        return float(np.mean(errs)) if errs else 0.0

    def fit(
        self,
        data: Mapping[str, np.ndarray | jax.Array],
        active_mask: Mapping[str, np.ndarray | jax.Array] | None = None,
        frozen_modalities: Iterable[str] = (),
        max_iters: int = 30,
        tol: float = 1e-5,
    ) -> list[float]:
        """Iterative Gower (1975) GPA: alternate shared consensus and exact SVD polar updates."""
        present = tuple(m for m in self.modalities if m in data)
        frozen = set(frozen_modalities)
        trainable = tuple(m for m in present if m not in frozen)
        if not trainable:
            return []

        x_np: dict[str, np.ndarray] = {}
        for m in present:
            arr = np.asarray(data[m], dtype=np.float64)
            if self.normalize_inputs:
                arr = arr / np.sqrt(np.sum(arr * arr, axis=-1, keepdims=True) + EPS * EPS)
            x_np[m] = arr

        n_total = len(x_np[present[0]])
        if active_mask is None:
            m_np = {m: np.ones((n_total,), dtype=np.float64) for m in present}
        else:
            m_np = {
                m: np.asarray(active_mask[m], dtype=np.float64)
                if m in active_mask
                else np.ones((n_total,), dtype=np.float64)
                for m in present
            }

        counts = sum(m_np.values())
        valid = (counts >= 2.0).astype(np.float64)
        rots = {m: self.rotations[m].astype(np.float64).copy() for m in present}

        # Maintain running sum of active projected modalities for Gauss-Seidel updates
        # (Gower 1975 sequential coordinate descent prevents Jacobi 2-cycle oscillation on bipartite graphs)
        proj = {m: x_np[m] @ rots[m].T for m in present}
        total_sum = np.zeros((n_total, self.sphere_dim), dtype=np.float64)
        for m in present:
            total_sum += (m_np[m] * valid)[:, None] * proj[m]

        history: list[float] = []
        for _ in range(int(max_iters)):
            max_delta = 0.0
            for m in trainable:
                w_m = (m_np[m] * valid)[:, None]
                loo_sum = total_sum - w_m * proj[m]
                cross = (w_m * loo_sum).T @ x_np[m]  # (d, d_m)
                u, _, vt = np.linalg.svd(cross, full_matrices=False)
                new_r = u @ vt
                delta = float(np.linalg.norm(new_r - rots[m], ord="fro"))
                if delta > max_delta:
                    max_delta = delta
                new_proj = x_np[m] @ new_r.T
                total_sum = loo_sum + w_m * new_proj
                rots[m] = new_r
                proj[m] = new_proj

            # Track mean squared error to consensus
            consensus = total_sum / np.maximum(counts, 1.0)[:, None]
            err = 0.0
            denom = max(float(np.sum(valid)), 1.0)
            for m in present:
                diff = proj[m] - consensus
                err += float(np.sum((m_np[m] * valid) * np.sum(diff * diff, axis=-1)))
            history.append(err / (denom * float(len(present))))

            if max_delta < tol:
                break

        for m in trainable:
            self.rotations[m] = rots[m].astype(np.float32)
        return history


class UnconstrainedMLPAligner:
    """Unconstrained 2-layer nonlinear MLP projector baseline (InfoNCE or centroid+SUSReg)."""

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        sphere_dim: int = 16,
        hidden_mult: float = 2.0,
        loss_type: str = "infonce",
        normalize_inputs: bool = True,
        seed: int = 0,
    ) -> None:
        if loss_type not in ("infonce", "centroid_susreg"):
            raise ValueError(f"Unknown loss_type {loss_type!r}")
        self.sphere_dim = int(sphere_dim)
        self.hidden_mult = float(hidden_mult)
        self.loss_type = loss_type
        self.normalize_inputs = bool(normalize_inputs)
        self.modality_dims: dict[str, int] = {}
        self.params: dict[str, dict[str, jax.Array]] = {}
        self.log_scale: jax.Array = jnp.asarray(np.log(10.0), dtype=jnp.float32)
        self._key = jax.random.PRNGKey(seed)

        for name, dim in modality_dims.items():
            self.add_modality(name, dim)

    @property
    def modalities(self) -> tuple[str, ...]:
        return tuple(self.modality_dims.keys())

    def add_modality(self, name: str, input_dim: int) -> None:
        if name in self.modality_dims:
            raise ValueError(f"Modality {name!r} already registered")
        d_m = int(input_dim)
        hidden = max(16, int(round(self.hidden_mult * max(d_m, self.sphere_dim))))
        self._key, k1, k2 = jax.random.split(self._key, 3)
        w1 = jax.random.normal(k1, (hidden, d_m), dtype=jnp.float32) / jnp.sqrt(float(d_m))
        b1 = jnp.zeros((hidden,), dtype=jnp.float32)
        w2 = jax.random.normal(k2, (self.sphere_dim, hidden), dtype=jnp.float32) / jnp.sqrt(float(hidden))
        b2 = jnp.zeros((self.sphere_dim,), dtype=jnp.float32)
        self.modality_dims[name] = d_m
        self.params[name] = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}

    def parameter_count(self) -> int:
        total = sum(
            int(p["w1"].size + p["b1"].size + p["w2"].size + p["b2"].size)
            for p in self.params.values()
        )
        return int(total + (1 if self.loss_type == "infonce" else 0))

    @staticmethod
    def _forward_mlp(p: dict[str, jax.Array], x: jax.Array) -> jax.Array:
        h = jax.nn.gelu(x @ p["w1"].T + p["b1"])
        y = h @ p["w2"].T + p["b2"]
        return l2_normalize(y, axis=-1)

    def project(self, modality: str, x: np.ndarray | jax.Array) -> jax.Array:
        x_arr = jnp.asarray(x, dtype=jnp.float32)
        if self.normalize_inputs:
            x_arr = l2_normalize(x_arr, axis=-1)
        return self._forward_mlp(self.params[modality], x_arr)

    def project_all(self, batch: Mapping[str, np.ndarray | jax.Array]) -> dict[str, jax.Array]:
        return {m: self.project(m, x) for m, x in batch.items()}

    def fit(
        self,
        data: Mapping[str, np.ndarray | jax.Array],
        active_mask: Mapping[str, np.ndarray | jax.Array] | None = None,
        frozen_modalities: Iterable[str] = (),
        cfg: BaselineConfig = BaselineConfig(),
    ) -> list[float]:
        present, x_data, mask_data, n_total = _prep_inputs(
            self.modalities, data, active_mask, self.normalize_inputs
        )
        frozen = set(frozen_modalities)
        trainable = tuple(m for m in present if m not in frozen)
        frozen_p = {m: self.params[m] for m in present if m in frozen}
        pairs = [(present[i], present[j]) for i in range(len(present)) for j in range(i + 1, len(present))]
        max_ls = float(cfg.max_logit_scale)
        batch_size = n_total if cfg.batch_size is None else min(int(cfg.batch_size), n_total)
        quantiles = uniform_sphere_quantiles(batch_size, self.sphere_dim, dtype=jnp.float32)

        init_params = {
            "mlp": {m: self.params[m] for m in trainable},
            "log_scale": jnp.asarray(cfg.init_logit_scale, dtype=jnp.float32),
        }

        def loss_fn(params, bx, bm, step_key):
            zs = {}
            for m in present:
                pm = params["mlp"][m] if m in trainable else frozen_p[m]
                zs[m] = self._forward_mlp(pm, bx[m])

            if self.loss_type == "infonce":
                ls = jnp.clip(params["log_scale"], -2.0, max_ls)
                total = jnp.asarray(0.0, dtype=jnp.float32)
                for mi, mj in pairs:
                    total = total + _masked_symmetric_infonce(zs[mi], zs[mj], bm[mi] * bm[mj], ls)
                return total / float(max(len(pairs), 1))

            l_inv = multimodal_invariance_loss(zs, active_mask=bm)
            keys = jax.random.split(step_key, len(trainable))
            l_sus = sum(
                float(self.sphere_dim) * susreg_loss(zs[m], keys[i], num_slices=32, target_quantiles=quantiles)
                for i, m in enumerate(trainable)
            ) / float(max(len(trainable), 1))
            return 0.65 * l_inv + 0.35 * l_sus

        params, losses = _adam_optimize(loss_fn, init_params, x_data, mask_data, n_total, cfg)
        for m in trainable:
            self.params[m] = params["mlp"][m]
        self.log_scale = params["log_scale"]
        return losses


class CentroBindAligner:
    """CentroBind anchor-free dynamic hyperspherical centroid InfoNCE baseline (Jeong et al., 2024).

    Maps each modality m via an unconstrained linear head W_m onto S^{d-1} (O(M) params),
    forms the dynamic leave-one-out hyperspherical centroid mu_{n,-m} over active modalities,
    and optimizes symmetric InfoNCE between z_{n,m} and mu_{j,-m} (O(M N^2 d) loss).
    """

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        sphere_dim: int = 16,
        normalize_inputs: bool = True,
        seed: int = 0,
    ) -> None:
        self.sphere_dim = int(sphere_dim)
        self.normalize_inputs = bool(normalize_inputs)
        self.modality_dims: dict[str, int] = {}
        self.weights: dict[str, jax.Array] = {}
        self.log_scale: jax.Array = jnp.asarray(np.log(10.0), dtype=jnp.float32)
        self._rng = np.random.default_rng(seed)

        for name, dim in modality_dims.items():
            self.add_modality(name, dim)

    @property
    def modalities(self) -> tuple[str, ...]:
        return tuple(self.modality_dims.keys())

    def add_modality(self, name: str, input_dim: int) -> None:
        if name in self.modality_dims:
            raise ValueError(f"Modality {name!r} already registered")
        d_m = int(input_dim)
        self.modality_dims[name] = d_m
        w = (
            haar_orthonormal(self._rng, self.sphere_dim, d_m)
            if d_m <= self.sphere_dim
            else self._rng.normal(scale=1.0 / np.sqrt(d_m), size=(self.sphere_dim, d_m))
        )
        self.weights[name] = jnp.asarray(w, dtype=jnp.float32)

    def parameter_count(self) -> int:
        return int(sum(self.sphere_dim * dm for dm in self.modality_dims.values()) + 1)

    def project(self, modality: str, x: np.ndarray | jax.Array) -> jax.Array:
        x_arr = jnp.asarray(x, dtype=jnp.float32)
        if self.normalize_inputs:
            x_arr = l2_normalize(x_arr, axis=-1)
        return l2_normalize(x_arr @ self.weights[modality].T, axis=-1)

    def project_all(self, batch: Mapping[str, np.ndarray | jax.Array]) -> dict[str, jax.Array]:
        return {m: self.project(m, x) for m, x in batch.items()}

    def fit(
        self,
        data: Mapping[str, np.ndarray | jax.Array],
        active_mask: Mapping[str, np.ndarray | jax.Array] | None = None,
        frozen_modalities: Iterable[str] = (),
        cfg: BaselineConfig = BaselineConfig(),
    ) -> list[float]:
        present, x_data, mask_data, n_total = _prep_inputs(
            self.modalities, data, active_mask, self.normalize_inputs
        )
        frozen = set(frozen_modalities)
        trainable = tuple(m for m in present if m not in frozen)
        frozen_w = {m: self.weights[m] for m in present if m in frozen}
        max_ls = float(cfg.max_logit_scale)

        init_params = {
            "w": {m: self.weights[m] for m in trainable},
            "log_scale": jnp.asarray(cfg.init_logit_scale, dtype=jnp.float32),
        }

        def loss_fn(params, bx, bm, _key):
            ls = jnp.clip(params["log_scale"], -2.0, max_ls)
            z_list = []
            m_list = []
            for m in present:
                wm = params["w"][m] if m in trainable else frozen_w[m]
                z_list.append(l2_normalize(bx[m] @ wm.T, axis=-1))
                m_list.append(bm[m])

            z_sum = sum(a[:, None] * z for z, a in zip(z_list, m_list))
            a_sum = sum(m_list)
            total = jnp.asarray(0.0, dtype=jnp.float32)
            for z_m, a_m in zip(z_list, m_list):
                loo = l2_normalize(z_sum - a_m[:, None] * z_m, axis=-1)
                valid = ((a_m > 0.5) & ((a_sum - a_m) >= 1.0)).astype(jnp.float32)
                total = total + _masked_symmetric_infonce(z_m, loo, valid, ls)
            return total / float(len(present))

        params, losses = _adam_optimize(loss_fn, init_params, x_data, mask_data, n_total, cfg)
        for m in trainable:
            self.weights[m] = params["w"][m]
        self.log_scale = params["log_scale"]
        return losses

