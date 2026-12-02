"""Per-modality orthogonal spherical alignment (OrthoSphere & OrthoSphere-Res).

Maps each modality m in {1..M} with dimension d_m <= d onto one shared unit
hypersphere S^{d-1} via a column-orthonormal Stiefel frame R_m in St(d_m, d)
(R_m^T R_m = I_{d_m}):

    z_m = norm(R_m x_m) in S^{d-1}.

Provides:
* **SphericalAligner**:
  - Offline O(M) gradient alignment with selectable Stiefel parameterizations
    (``soft``, ``row_norm``, ``col_norm``, ``qr``, ``cayley``) and selectable
    uniformity regularizers (``susreg``, ``wang_isola``, ``sigreg``, ``none``).
  - Zero-backprop online local alignment: normalized leave-one-out delta rotation
    followed by k-step cubic Newton-Schulz Stiefel retraction (or streaming SVD
    Procrustes).
  - Exact zero-drift dynamic hot-plugging via ``add_modality`` + ``frozen_modalities``.
* **OrthoSphereRes**:
  - Spectral-normed, tanh-activated residual adapter (exact Lipschitz bound <= alpha)
    preceding a rigid Stiefel rotation R_m in St(d_m, d), handling non-isomorphic
    modality warps while preserving near-isometry and exact zero-drift hot-plugging.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from orthosphere.loss import (
    EPS,
    cayley_orthogonal,
    l2_normalize,
    mean_pairwise_cosine,
    multimodal_invariance_loss,
    orthogonality_loss,
    project_orthogonal_qr,
    sigreg_gaussian_loss,
    susreg_loss,
    uniform_sphere_quantiles,
    wang_isola_uniformity_loss,
)
from orthosphere.mub import init_modality_rotations


@dataclass(frozen=True)
class OrthoSphereConfig:
    """Hyperparameters for offline O(M) gradient alignment."""

    steps: int = 400
    lr: float = 3e-2
    uniformity_type: str = "susreg"     # "susreg" | "wang_isola" | "sigreg" | "none"
    uniformity_weight: float = 0.45     # lambda in (1 - lambda) L_inv + lambda * L_unif
    susreg_dim_scale: bool = True       # Multiply SUSReg by sphere_dim d for dim invariance
    ortho_weight: float = 0.5           # gamma on ||R_m^T R_m - I||_F^2 (soft mode)
    num_slices: int = 64                # Cramer-Wold random slices K (susreg / sigreg)
    wang_isola_t: float = 2.0           # Temperature t in Wang-Isola Gaussian potential
    batch_size: int | None = None       # None -> full-batch each step
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-8
    use_bias: bool = False
    stop_grad_centroid: bool = False
    modality_weights: Mapping[str, float] | None = None
    seed: int = 0


@dataclass(frozen=True)
class OnlineLocalConfig:
    """Hyperparameters for zero-backprop online local rotation."""

    epochs: int = 40
    lr: float = 0.08                    # Local delta-rotation step size eta
    ortho_lr: float = 0.5               # Newton-Schulz step size beta (0.5 = polar quadratic)
    ortho_steps: int = 1                # Newton-Schulz substeps per active update
    delta_floor: float = 0.5            # Normalization floor phi in (||x_m||^2 + phi)
    rule: str = "delta"                 # "delta" (LOO delta + NS), "cum_ns" (zero-SVD CumNS), or "procrustes" (SVD)
    procrustes_ema: float = 0.2         # EMA decay for streaming cross-covariance (procrustes rule)
    cum_ns_period: int = 32             # Retraction cadence K_per for "cum_ns"
    cum_ns_ridge_rel: float = 1e-3      # Scale-adaptive persistent ridge gamma_rel for "cum_ns"
    cum_ns_ema: float = 0.0             # Optional active-tick EMA decay (0.0 = exact cumulative sum)
    anchor_modality: str | None = None  # Optional soft slow-rate anchor modality
    anchor_lr: float | None = None      # Learning rate for anchor_modality if set
    modality_weights: Mapping[str, float] | None = None
    shuffle: bool = True
    record_every: int = 1               # Epoch stride for diagnostic history
    seed: int = 0


@dataclass(frozen=True)
class OrthoSphereResConfig:
    """Hyperparameters for OrthoSphere-Res (Lipschitz residual adapter + Stiefel rotation)."""

    steps: int = 500
    lr: float = 2e-2
    hidden_mult: float = 2.0            # Hidden width = int(hidden_mult * d_m)
    max_alpha: float = 0.5              # Hard Lipschitz cap on residual adapter
    res_reg: float = 0.05               # L2 penalty on residual displacement ||alpha * f(x)||^2
    uniformity_weight: float = 0.35
    susreg_dim_scale: bool = True
    num_slices: int = 64
    batch_size: int | None = None
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-8
    seed: int = 0


@dataclass
class TrainHistory:
    """Recorded loss/diagnostic curves from training."""

    total: list[float] = field(default_factory=list)
    inv: list[float] = field(default_factory=list)
    unif: list[float] = field(default_factory=list)
    ortho: list[float] = field(default_factory=list)


def _materialize_rotation(
    raw: jax.Array,
    input_dim: int,
    parameterization: str,
) -> jax.Array:
    """Map raw parameters for a modality to its (sphere_dim, input_dim) projection matrix."""
    if parameterization == "soft":
        return raw
    if parameterization == "row_norm":
        return l2_normalize(raw, axis=1)
    if parameterization == "col_norm":
        return l2_normalize(raw, axis=0)
    if parameterization == "qr":
        return project_orthogonal_qr(raw)
    if parameterization == "cayley":
        return cayley_orthogonal(raw, out_cols=input_dim)
    raise ValueError(
        f"Unknown parameterization {parameterization!r}; "
        "expected 'soft', 'row_norm', 'col_norm', 'qr', or 'cayley'"
    )


def _compute_uniformity(
    z: jax.Array,
    key: jax.Array,
    uniformity_type: str,
    num_slices: int,
    target_quantiles: jax.Array | None,
    wang_isola_t: float,
    sphere_dim: int,
    susreg_dim_scale: bool,
) -> jax.Array:
    """Dispatch uniformity loss across supported regularizers."""
    if uniformity_type == "none":
        return jnp.asarray(0.0, dtype=z.dtype)
    if uniformity_type == "susreg":
        scale = float(sphere_dim) if susreg_dim_scale else 1.0
        return scale * susreg_loss(z, key, num_slices=num_slices, target_quantiles=target_quantiles)
    if uniformity_type == "wang_isola":
        return wang_isola_uniformity_loss(z, t=wang_isola_t)
    if uniformity_type == "sigreg":
        return sigreg_gaussian_loss(z, key, num_slices=num_slices)
    raise ValueError(
        f"Unknown uniformity_type {uniformity_type!r}; "
        "expected 'susreg', 'wang_isola', 'sigreg', or 'none'"
    )


class SphericalAligner:
    """Per-modality orthogonal aligner onto one shared unit hypersphere S^{d-1}.

    Parameters scale strictly linearly in M: sum_m d * d_m.
    """

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        sphere_dim: int = 16,
        parameterization: str = "qr",
        init_mode: str = "mub",
        normalize_inputs: bool = True,
        use_bias: bool = False,
        seed: int = 0,
    ) -> None:
        if sphere_dim < 2:
            raise ValueError(f"sphere_dim must be >= 2, got {sphere_dim}")
        if parameterization not in ("soft", "row_norm", "col_norm", "qr", "cayley"):
            raise ValueError(f"Unknown parameterization {parameterization!r}")
        if init_mode not in ("mub", "haar"):
            raise ValueError(f"Unknown init_mode {init_mode!r}")

        self.sphere_dim: int = int(sphere_dim)
        self.parameterization: str = parameterization
        self.init_mode: str = init_mode
        self.normalize_inputs: bool = bool(normalize_inputs)
        self.use_bias: bool = bool(use_bias)
        self.modality_dims: dict[str, int] = {}
        self.raw_params: dict[str, jax.Array] = {}
        self.biases: dict[str, jax.Array] = {}

        if modality_dims:
            init_mats = (
                init_modality_rotations(modality_dims, self.sphere_dim, mode=init_mode, seed=seed)
                if parameterization != "cayley"
                else None
            )
            key = jax.random.PRNGKey(seed)
            for name, dim in modality_dims.items():
                key, sub = jax.random.split(key)
                mat = None if init_mats is None else init_mats[name]
                self.add_modality(name, dim, key=sub, init_matrix=mat)

    @property
    def modalities(self) -> tuple[str, ...]:
        """Ordered tuple of registered modality names."""
        return tuple(self.modality_dims.keys())

    def parameter_count(self) -> int:
        """Effective per-modality linear alignment parameters: sum_m d * d_m (+ biases)."""
        total = sum(self.sphere_dim * d_m for d_m in self.modality_dims.values())
        if self.use_bias:
            total += len(self.modality_dims) * self.sphere_dim
        return int(total)

    def add_modality(
        self,
        name: str,
        input_dim: int,
        key: jax.Array | None = None,
        init_matrix: np.ndarray | jax.Array | None = None,
    ) -> None:
        """Dynamically register a new modality without modifying any existing modality."""
        if name in self.modality_dims:
            raise ValueError(f"Modality {name!r} already registered")
        d_m = int(input_dim)
        if d_m < 1:
            raise ValueError(f"input_dim must be >= 1, got {d_m}")
        if self.parameterization == "cayley" and d_m > self.sphere_dim:
            raise ValueError(f"Cayley parameterization requires d_m <= sphere_dim ({self.sphere_dim}), got {d_m}")

        if key is None:
            key = jax.random.PRNGKey(len(self.modality_dims) + 101)

        if self.parameterization == "cayley":
            if init_matrix is not None:
                raise ValueError("init_matrix is not supported with 'cayley' parameterization")
            raw = 0.25 * jax.random.normal(key, (self.sphere_dim, self.sphere_dim), dtype=jnp.float32)
        else:
            if init_matrix is not None:
                raw = jnp.asarray(init_matrix, dtype=jnp.float32)
                if raw.shape != (self.sphere_dim, d_m):
                    raise ValueError(f"init_matrix shape {raw.shape} != {(self.sphere_dim, d_m)}")
            else:
                raw = project_orthogonal_qr(
                    jax.random.normal(key, (self.sphere_dim, d_m), dtype=jnp.float32)
                )

        self.modality_dims[name] = d_m
        self.raw_params[name] = raw
        self.biases[name] = jnp.zeros((self.sphere_dim,), dtype=jnp.float32)

    def rotation_matrix(self, modality: str) -> jax.Array:
        """Return the effective ``(sphere_dim, d_m)`` projection matrix ``R_m``."""
        return _materialize_rotation(
            self.raw_params[modality],
            self.modality_dims[modality],
            self.parameterization,
        )

    def all_rotations(self) -> dict[str, jax.Array]:
        """Return ``{modality: R_m}`` for all registered modalities."""
        return {m: self.rotation_matrix(m) for m in self.modalities}

    def project(self, modality: str, x: np.ndarray | jax.Array) -> jax.Array:
        """Project inputs ``x`` of shape ``(..., d_m)`` from ``modality`` onto ``S^{d-1}``."""
        x_arr = jnp.asarray(x, dtype=jnp.float32)
        if self.normalize_inputs:
            x_arr = l2_normalize(x_arr, axis=-1)
        r_m = self.rotation_matrix(modality)
        y = x_arr @ r_m.T
        if self.use_bias:
            y = y + self.biases[modality]
        return l2_normalize(y, axis=-1)

    def project_all(self, batch: Mapping[str, np.ndarray | jax.Array]) -> dict[str, jax.Array]:
        """Project every modality present in ``batch`` onto ``S^{d-1}``."""
        return {m: self.project(m, x) for m, x in batch.items()}

    def orthogonality_error(self, modalities: Iterable[str] | None = None) -> float:
        """Mean Frobenius squared orthogonality error ``||R_m^T R_m - I_{d_m}||_F^2``."""
        names = self.modalities if modalities is None else tuple(modalities)
        mats = [self.rotation_matrix(m) for m in names]
        return float(orthogonality_loss(mats))

    def fit_offline(
        self,
        data: Mapping[str, np.ndarray | jax.Array],
        active_mask: Mapping[str, np.ndarray | jax.Array] | None = None,
        frozen_modalities: Iterable[str] = (),
        cfg: OrthoSphereConfig = OrthoSphereConfig(),
    ) -> TrainHistory:
        """Train per-modality Stiefel rotations with offline O(M) gradient optimization.

        Frozen modalities stay bit-for-bit unchanged and act as fixed spherical anchors.
        """
        present = tuple(m for m in self.modalities if m in data)
        if len(present) < 2:
            raise ValueError(f"Need at least 2 modalities in data to align, got {present}")
        frozen = set(frozen_modalities)
        trainable = tuple(m for m in present if m not in frozen)
        if not trainable:
            raise ValueError("All modalities in data are frozen; nothing to train")

        use_bias = bool(self.use_bias or cfg.use_bias)
        self.use_bias = use_bias

        x_data: dict[str, jax.Array] = {}
        for m in present:
            arr = jnp.asarray(data[m], dtype=jnp.float32)
            if self.normalize_inputs:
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

        batch_size = n_total if cfg.batch_size is None else min(int(cfg.batch_size), n_total)
        quantiles = (
            uniform_sphere_quantiles(batch_size, self.sphere_dim, dtype=jnp.float32)
            if cfg.uniformity_type == "susreg"
            else None
        )

        frozen_raw = {m: self.raw_params[m] for m in present if m in frozen}
        frozen_bias = {m: self.biases[m] for m in present if m in frozen}
        train_params: dict[str, dict[str, jax.Array]] = {
            "raw": {m: self.raw_params[m] for m in trainable},
        }
        if use_bias:
            train_params["bias"] = {m: self.biases[m] for m in trainable}

        param_mode = self.parameterization
        dims = dict(self.modality_dims)
        lam = float(cfg.uniformity_weight) if cfg.uniformity_type != "none" else 0.0
        gamma = float(cfg.ortho_weight)
        num_slices = int(cfg.num_slices)
        unif_type = str(cfg.uniformity_type)
        wi_t = float(cfg.wang_isola_t)
        s_dim = int(self.sphere_dim)
        dim_scale = bool(cfg.susreg_dim_scale)
        stop_grad_centroid = bool(cfg.stop_grad_centroid)
        mod_weights = (
            {m: float(cfg.modality_weights.get(m, 1.0)) for m in present}
            if cfg.modality_weights is not None
            else None
        )

        def loss_fn(tp: dict, batch_x: dict[str, jax.Array], batch_m: dict[str, jax.Array], step_key: jax.Array):
            rots: dict[str, jax.Array] = {}
            zs: dict[str, jax.Array] = {}
            for m in present:
                raw_m = tp["raw"][m] if m in trainable else frozen_raw[m]
                r_m = _materialize_rotation(raw_m, dims[m], param_mode)
                rots[m] = r_m
                y_m = batch_x[m] @ r_m.T
                if use_bias:
                    b_m = tp["bias"][m] if m in trainable else frozen_bias[m]
                    y_m = y_m + b_m
                zs[m] = l2_normalize(y_m, axis=-1)

            l_inv = multimodal_invariance_loss(
                zs,
                active_mask=batch_m,
                stop_grad_centroid=stop_grad_centroid,
                weights=mod_weights,
            )

            if lam > 0.0:
                # For exact Stiefel parameterizations (qr/cayley) on frozen inputs,
                # per-modality uniformity is rotationally invariant; uniformity acts
                # strictly on the joint multimodal centroid mu_bar. For unconstrained /
                # soft parameterizations, apply uniformity to both modalities and centroid.
                if param_mode in ("qr", "cayley"):
                    centroid_sum = jnp.zeros_like(zs[present[0]])
                    for m in present:
                        w_m = 1.0 if mod_weights is None else mod_weights[m]
                        centroid_sum = centroid_sum + (w_m * batch_m[m])[:, None] * zs[m]
                    centroid = l2_normalize(centroid_sum, axis=-1)
                    l_unif = _compute_uniformity(
                        centroid,
                        step_key,
                        unif_type,
                        num_slices,
                        quantiles,
                        wi_t,
                        s_dim,
                        dim_scale,
                    )
                else:
                    keys = jax.random.split(step_key, len(trainable) + 1)
                    per_mod_u = jnp.asarray(0.0, dtype=jnp.float32)
                    for idx_m, m in enumerate(trainable):
                        per_mod_u = per_mod_u + _compute_uniformity(
                            zs[m],
                            keys[idx_m],
                            unif_type,
                            num_slices,
                            quantiles,
                            wi_t,
                            s_dim,
                            dim_scale,
                        )
                    per_mod_u = per_mod_u / float(len(trainable))

                    if not frozen:
                        centroid_sum = jnp.zeros_like(zs[present[0]])
                        for m in present:
                            w_m = 1.0 if mod_weights is None else mod_weights[m]
                            centroid_sum = centroid_sum + (w_m * batch_m[m])[:, None] * zs[m]
                        centroid = l2_normalize(centroid_sum, axis=-1)
                        cent_u = _compute_uniformity(
                            centroid,
                            keys[-1],
                            unif_type,
                            num_slices,
                            quantiles,
                            wi_t,
                            s_dim,
                            dim_scale,
                        )
                        l_unif = 0.5 * per_mod_u + 0.5 * cent_u
                    else:
                        l_unif = per_mod_u
            else:
                l_unif = jnp.asarray(0.0, dtype=jnp.float32)

            l_ortho = (
                orthogonality_loss([rots[m] for m in trainable])
                if (gamma > 0.0 and param_mode in ("soft", "row_norm", "col_norm"))
                else jnp.asarray(0.0, dtype=jnp.float32)
            )
            total = (1.0 - lam) * l_inv + lam * l_unif + gamma * l_ortho
            return total, (l_inv, l_unif, l_ortho)

        grad_fn = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))

        m_state = jax.tree.map(jnp.zeros_like, train_params)
        v_state = jax.tree.map(jnp.zeros_like, train_params)
        beta1, beta2, adam_eps = float(cfg.beta1), float(cfg.beta2), float(cfg.adam_eps)
        lr = float(cfg.lr)

        @jax.jit
        def adam_step(tp, ms, vs, grads, step_idx):
            t = step_idx + 1.0
            ms = jax.tree.map(lambda m_, g_: beta1 * m_ + (1.0 - beta1) * g_, ms, grads)
            vs = jax.tree.map(lambda v_, g_: beta2 * v_ + (1.0 - beta2) * (g_ * g_), vs, grads)
            bc1 = 1.0 - beta1 ** t
            bc2 = 1.0 - beta2 ** t
            tp = jax.tree.map(
                lambda p_, m_, v_: p_ - lr * (m_ / bc1) / (jnp.sqrt(v_ / bc2) + adam_eps),
                tp,
                ms,
                vs,
            )
            return tp, ms, vs

        history = TrainHistory()
        key = jax.random.PRNGKey(cfg.seed)
        for step in range(int(cfg.steps)):
            key, k_batch, k_slice = jax.random.split(key, 3)
            if batch_size < n_total:
                idx = jax.random.choice(k_batch, n_total, shape=(batch_size,), replace=False)
                bx = {m: x_data[m][idx] for m in present}
                bm = {m: mask_data[m][idx] for m in present}
            else:
                bx, bm = x_data, mask_data

            (tot, (li, lu, lo)), grads = grad_fn(train_params, bx, bm, k_slice)
            train_params, m_state, v_state = adam_step(
                train_params,
                m_state,
                v_state,
                grads,
                jnp.asarray(step, dtype=jnp.float32),
            )
            history.total.append(float(tot))
            history.inv.append(float(li))
            history.unif.append(float(lu))
            history.ortho.append(float(lo))

        for m in trainable:
            self.raw_params[m] = train_params["raw"][m]
            if use_bias:
                self.biases[m] = train_params["bias"][m]
        return history

    # Convenient alias
    fit = fit_offline

    def fit_online_local(
        self,
        data: Mapping[str, np.ndarray | jax.Array],
        active_mask: Mapping[str, np.ndarray | jax.Array] | None = None,
        frozen_modalities: Iterable[str] = (),
        cfg: OnlineLocalConfig = OnlineLocalConfig(),
    ) -> TrainHistory:
        """Train per-modality rotations with ZERO backprop via online local updates.

        * ``cfg.rule == "delta"``: normalized local outer-product delta-rotation toward
          the leave-one-out cross-modal centroid ``mu_{-m}``:
              Delta R_m = eta_m * (mu_{-m} - R_m x_m) x_m^T / (||x_m||^2 + phi),
          followed by ``ortho_steps`` local cubic Newton-Schulz Stiefel retraction steps:
              R_m <- R_m + beta * (R_m - R_m (R_m^T R_m)).
        * ``cfg.rule == "procrustes"``: streaming EMA cross-covariance
          ``C_m <- (1 - ema) C_m + ema * mu_{-m} x_m^T`` retracted via exact SVD ``U V^T``.
        """
        if cfg.rule not in ("delta", "cum_ns", "procrustes"):
            raise ValueError(f"Unknown online rule {cfg.rule!r}; expected 'delta', 'cum_ns', or 'procrustes'")
        if self.parameterization == "cayley":
            raise ValueError("fit_online_local operates directly on R_m; use parameterization='soft' or 'qr'")

        present = tuple(m for m in self.modalities if m in data)
        if len(present) < 2:
            raise ValueError(f"Need at least 2 modalities in data to align, got {present}")
        frozen = set(frozen_modalities)
        trainable = tuple(m for m in present if m not in frozen)
        if not trainable:
            raise ValueError("All modalities in data are frozen; nothing to train")

        x_np: dict[str, np.ndarray] = {}
        for m in present:
            arr = np.asarray(data[m], dtype=np.float32)
            if self.normalize_inputs:
                norms = np.sqrt(np.sum(arr * arr, axis=-1, keepdims=True) + EPS * EPS)
                arr = arr / norms
            x_np[m] = arr

        n_total = int(x_np[present[0]].shape[0])
        if active_mask is None:
            mask_np = {m: np.ones((n_total,), dtype=np.float32) for m in present}
        else:
            mask_np = {
                m: np.asarray(active_mask[m], dtype=np.float32)
                if m in active_mask
                else np.ones((n_total,), dtype=np.float32)
                for m in present
            }

        rots = {m: np.asarray(self.rotation_matrix(m), dtype=np.float32).copy() for m in present}
        cross_cov = {
            m: (1e-2 * rots[m].copy() if cfg.rule == "cum_ns" else rots[m].copy())
            for m in trainable
        }
        active_ticks = {m: 0 for m in trainable}

        rng = np.random.default_rng(cfg.seed)
        history = TrainHistory()
        base_lr = float(cfg.lr)
        ortho_lr = float(cfg.ortho_lr)
        ortho_steps = int(cfg.ortho_steps)
        floor = float(cfg.delta_floor)
        ema = float(cfg.procrustes_ema)
        cum_period = max(1, int(cfg.cum_ns_period))
        cum_ridge = float(cfg.cum_ns_ridge_rel)
        cum_ema = float(cfg.cum_ns_ema)

        def _polar_cum_ns_np(c_mat: np.ndarray, anchor: np.ndarray) -> np.ndarray:
            c64 = c_mat.astype(np.float64)
            if cum_ridge > 0.0:
                c64 = c64 + cum_ridge * float(np.linalg.norm(c64, ord="fro")) * anchor.astype(np.float64)
            y = c64 / max(float(np.linalg.norm(c64, ord="fro")), EPS)
            r_rows, r_cols = y.shape
            a_q, b_q, c_q = 3.4445, -4.7750, 2.0315
            for _ in range(9):
                if r_rows >= r_cols:
                    g = y.T @ y
                    y = a_q * y + y @ (b_q * g + c_q * (g @ g))
                else:
                    g = y @ y.T
                    y = a_q * y + (b_q * g + c_q * (g @ g)) @ y
            for _ in range(4):
                if r_rows >= r_cols:
                    y = 1.5 * y - 0.5 * (y @ (y.T @ y))
                else:
                    y = 1.5 * y - 0.5 * ((y @ y.T) @ y)
            return y.astype(np.float32)
        mod_w = (
            {m: float(cfg.modality_weights.get(m, 1.0)) for m in present}
            if cfg.modality_weights is not None
            else {m: 1.0 for m in present}
        )
        mod_lr = {
            m: (float(cfg.anchor_lr) if (cfg.anchor_modality == m and cfg.anchor_lr is not None) else base_lr)
            for m in trainable
        }

        for epoch in range(int(cfg.epochs)):
            order = rng.permutation(n_total) if cfg.shuffle else np.arange(n_total)
            for idx in order:
                active = [m for m in present if mask_np[m][idx] > 0.5]
                if len(active) < 2:
                    continue

                raw_proj: dict[str, np.ndarray] = {}
                z_tick: dict[str, np.ndarray] = {}
                z_sum = np.zeros((self.sphere_dim,), dtype=np.float32)
                for m in active:
                    y_m = rots[m] @ x_np[m][idx]
                    raw_proj[m] = y_m
                    z_m = y_m / float(np.sqrt(np.dot(y_m, y_m) + EPS * EPS))
                    z_tick[m] = z_m
                    z_sum += mod_w[m] * z_m

                for m in active:
                    if m in frozen:
                        continue
                    loo = z_sum - mod_w[m] * z_tick[m]
                    loo_norm = float(np.sqrt(np.dot(loo, loo) + EPS * EPS))
                    if loo_norm < 1e-6:
                        continue
                    target = loo / loo_norm
                    x_m = x_np[m][idx]

                    if cfg.rule == "delta":
                        err = target - raw_proj[m]
                        denom = float(np.dot(x_m, x_m)) + floor
                        step_scale = mod_lr[m] / max(denom, EPS)
                        r_m = rots[m] + step_scale * np.outer(err, x_m)
                        r_rows, r_cols = r_m.shape
                        for _ in range(ortho_steps):
                            if r_rows >= r_cols:
                                r_m = r_m + ortho_lr * (r_m - r_m @ (r_m.T @ r_m))
                            else:
                                r_m = r_m + ortho_lr * (r_m - (r_m @ r_m.T) @ r_m)
                        rots[m] = r_m
                    elif cfg.rule == "cum_ns":
                        outer = np.outer(target, x_m)
                        if cum_ema > 0.0:
                            cross_cov[m] = (1.0 - cum_ema) * cross_cov[m] + cum_ema * outer
                        else:
                            cross_cov[m] = cross_cov[m] + outer
                        active_ticks[m] += 1
                        if active_ticks[m] % cum_period == 0:
                            rots[m] = _polar_cum_ns_np(cross_cov[m], rots[m])
                    else:
                        cross_cov[m] = (1.0 - ema) * cross_cov[m] + ema * np.outer(target, x_m)
                        u, _, vt = np.linalg.svd(cross_cov[m], full_matrices=False)
                        rots[m] = (u @ vt).astype(np.float32)

            if cfg.rule == "cum_ns":
                for m in trainable:
                    if active_ticks[m] > 0:
                        rots[m] = _polar_cum_ns_np(cross_cov[m], rots[m])

            if cfg.record_every > 0 and ((epoch + 1) % cfg.record_every == 0 or epoch == cfg.epochs - 1):
                zs_eval = {m: l2_normalize(jnp.asarray(x_np[m] @ rots[m].T)) for m in present}
                li = float(multimodal_invariance_loss(zs_eval, active_mask=mask_np))
                lo = float(orthogonality_loss([jnp.asarray(rots[m]) for m in trainable]))
                history.inv.append(li)
                history.ortho.append(lo)
                history.unif.append(0.0)
                history.total.append(li)

        for m in trainable:
            self.raw_params[m] = jnp.asarray(rots[m], dtype=jnp.float32)
        return history


def _spectral_norm_matrix(w: jax.Array, eps: float = 1e-8) -> jax.Array:
    """Scale matrix ``w`` so its spectral norm ``||w||_2 <= 1`` (exact via SVD)."""
    s_max = jnp.linalg.svd(w, compute_uv=False)[0]
    return w / jnp.maximum(s_max, 1.0 + eps)


class OrthoSphereRes:
    """Residual Isometric Adapter preceding rigid Stiefel alignment.

    Maps each modality m via:
        u_m = norm(x_m + alpha_m * MLP_m(x_m)),     ||MLP_m||_Lip <= 1,  alpha_m <= max_alpha
        z_m = norm(R_m u_m),                        R_m in St(d_m, d).

    Corrects smooth non-isomorphic modality warps while maintaining bounded Lipschitz
    distortion and exact zero-drift hot-plugging of new modalities onto frozen anchors.
    """

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        sphere_dim: int = 16,
        parameterization: str = "qr",
        hidden_mult: float = 2.0,
        max_alpha: float = 0.5,
        normalize_inputs: bool = True,
        seed: int = 0,
    ) -> None:
        if parameterization not in ("qr", "cayley"):
            raise ValueError("OrthoSphereRes requires exact Stiefel parameterization 'qr' or 'cayley'")
        self.sphere_dim = int(sphere_dim)
        self.parameterization = parameterization
        self.hidden_mult = float(hidden_mult)
        self.max_alpha = float(max_alpha)
        self.normalize_inputs = bool(normalize_inputs)
        self.modality_dims: dict[str, int] = {}
        self.params: dict[str, dict[str, jax.Array]] = {}

        key = jax.random.PRNGKey(seed)
        init_mats = (
            init_modality_rotations(modality_dims, self.sphere_dim, mode="mub", seed=seed)
            if (modality_dims and parameterization == "qr")
            else None
        )
        for name, dim in modality_dims.items():
            key, sub = jax.random.split(key)
            mat = None if init_mats is None else init_mats[name]
            self.add_modality(name, dim, key=sub, init_matrix=mat)

    @property
    def modalities(self) -> tuple[str, ...]:
        return tuple(self.modality_dims.keys())

    def parameter_count(self) -> int:
        total = 0
        for m, p in self.params.items():
            d_m = self.modality_dims[m]
            total += self.sphere_dim * d_m
            total += int(p["w1"].size + p["b1"].size + p["w2"].size + p["b2"].size + 1)
        return int(total)

    def add_modality(
        self,
        name: str,
        input_dim: int,
        key: jax.Array | None = None,
        init_matrix: np.ndarray | jax.Array | None = None,
    ) -> None:
        if name in self.modality_dims:
            raise ValueError(f"Modality {name!r} already registered")
        d_m = int(input_dim)
        if d_m < 1:
            raise ValueError(f"input_dim must be >= 1, got {d_m}")
        if self.parameterization == "cayley" and d_m > self.sphere_dim:
            raise ValueError(f"Cayley parameterization requires d_m <= sphere_dim ({self.sphere_dim}), got {d_m}")

        if key is None:
            key = jax.random.PRNGKey(len(self.modality_dims) + 307)
        k_rot, k1, k2 = jax.random.split(key, 3)

        if self.parameterization == "cayley":
            raw_rot = 0.25 * jax.random.normal(k_rot, (self.sphere_dim, self.sphere_dim), dtype=jnp.float32)
        elif init_matrix is not None:
            raw_rot = jnp.asarray(init_matrix, dtype=jnp.float32)
        else:
            raw_rot = project_orthogonal_qr(
                jax.random.normal(k_rot, (self.sphere_dim, d_m), dtype=jnp.float32)
            )

        hidden = max(4, int(round(self.hidden_mult * d_m)))
        w1 = jax.random.normal(k1, (hidden, d_m), dtype=jnp.float32) / jnp.sqrt(float(d_m))
        b1 = jnp.zeros((hidden,), dtype=jnp.float32)
        # Small near-zero output layer so adapter initializes near exact identity
        w2 = 0.05 * jax.random.normal(k2, (d_m, hidden), dtype=jnp.float32) / jnp.sqrt(float(hidden))
        b2 = jnp.zeros((d_m,), dtype=jnp.float32)
        alpha_raw = jnp.asarray(-2.0, dtype=jnp.float32)  # sigmoid(-2) ~ 0.12

        self.modality_dims[name] = d_m
        self.params[name] = {
            "raw_rot": raw_rot,
            "w1": w1,
            "b1": b1,
            "w2": w2,
            "b2": b2,
            "alpha_raw": alpha_raw,
        }

    def _forward_mod(self, p: dict[str, jax.Array], d_m: int, x_unit: jax.Array) -> tuple[jax.Array, jax.Array]:
        w1_sn = _spectral_norm_matrix(p["w1"])
        w2_sn = _spectral_norm_matrix(p["w2"])
        # tanh has exact Lipschitz constant 1.0 -> ||MLP||_Lip <= 1.0
        h = jnp.tanh(x_unit @ w1_sn.T + p["b1"])
        delta = h @ w2_sn.T + p["b2"]
        alpha = self.max_alpha * jax.nn.sigmoid(p["alpha_raw"])
        res = alpha * delta
        u = l2_normalize(x_unit + res, axis=-1)
        r_m = _materialize_rotation(p["raw_rot"], d_m, self.parameterization)
        z = l2_normalize(u @ r_m.T, axis=-1)
        return z, res

    def rotation_matrix(self, modality: str) -> jax.Array:
        return _materialize_rotation(
            self.params[modality]["raw_rot"],
            self.modality_dims[modality],
            self.parameterization,
        )

    def orthogonality_error(self, modalities: Iterable[str] | None = None) -> float:
        names = self.modalities if modalities is None else tuple(modalities)
        mats = [self.rotation_matrix(m) for m in names]
        return float(orthogonality_loss(mats))

    def project(self, modality: str, x: np.ndarray | jax.Array) -> jax.Array:
        x_arr = jnp.asarray(x, dtype=jnp.float32)
        if self.normalize_inputs:
            x_arr = l2_normalize(x_arr, axis=-1)
        z, _ = self._forward_mod(self.params[modality], self.modality_dims[modality], x_arr)
        return z

    def project_all(self, batch: Mapping[str, np.ndarray | jax.Array]) -> dict[str, jax.Array]:
        return {m: self.project(m, x) for m, x in batch.items()}

    def fit_offline(
        self,
        data: Mapping[str, np.ndarray | jax.Array],
        active_mask: Mapping[str, np.ndarray | jax.Array] | None = None,
        frozen_modalities: Iterable[str] = (),
        cfg: OrthoSphereResConfig = OrthoSphereResConfig(),
    ) -> TrainHistory:
        """Train spectral-normed residual adapters + Stiefel rotations with O(M) SUSReg loss."""
        present = tuple(m for m in self.modalities if m in data)
        if len(present) < 2:
            raise ValueError(f"Need at least 2 modalities in data to align, got {present}")
        frozen = set(frozen_modalities)
        trainable = tuple(m for m in present if m not in frozen)
        if not trainable:
            raise ValueError("All modalities in data are frozen; nothing to train")

        x_data: dict[str, jax.Array] = {}
        for m in present:
            arr = jnp.asarray(data[m], dtype=jnp.float32)
            if self.normalize_inputs:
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

        batch_size = n_total if cfg.batch_size is None else min(int(cfg.batch_size), n_total)
        quantiles = uniform_sphere_quantiles(batch_size, self.sphere_dim, dtype=jnp.float32)

        frozen_params = {m: self.params[m] for m in present if m in frozen}
        train_params = {m: self.params[m] for m in trainable}

        dims = dict(self.modality_dims)
        lam = float(cfg.uniformity_weight)
        sus_scale = float(self.sphere_dim) if cfg.susreg_dim_scale else 1.0
        res_reg = float(cfg.res_reg)
        num_slices = int(cfg.num_slices)

        def loss_fn(tp: dict, bx: dict[str, jax.Array], bm: dict[str, jax.Array], step_key: jax.Array):
            zs: dict[str, jax.Array] = {}
            res_pen = jnp.asarray(0.0, dtype=jnp.float32)
            for m in present:
                p_m = tp[m] if m in trainable else frozen_params[m]
                z_m, res_m = self._forward_mod(p_m, dims[m], bx[m])
                zs[m] = z_m
                if m in trainable:
                    res_pen = res_pen + jnp.mean(jnp.sum(res_m * res_m, axis=-1))
            res_pen = res_pen / float(len(trainable))

            l_inv = multimodal_invariance_loss(zs, active_mask=bm)

            if lam > 0.0:
                keys = jax.random.split(step_key, len(trainable) + 1)
                per_mod_u = jnp.asarray(0.0, dtype=jnp.float32)
                for idx_m, m in enumerate(trainable):
                    per_mod_u = per_mod_u + sus_scale * susreg_loss(
                        zs[m], keys[idx_m], num_slices=num_slices, target_quantiles=quantiles
                    )
                per_mod_u = per_mod_u / float(len(trainable))
                if not frozen:
                    csum = jnp.zeros_like(zs[present[0]])
                    for m in present:
                        csum = csum + bm[m][:, None] * zs[m]
                    cent = l2_normalize(csum, axis=-1)
                    cent_u = sus_scale * susreg_loss(
                        cent, keys[-1], num_slices=num_slices, target_quantiles=quantiles
                    )
                    l_unif = 0.5 * per_mod_u + 0.5 * cent_u
                else:
                    l_unif = per_mod_u
            else:
                l_unif = jnp.asarray(0.0, dtype=jnp.float32)

            total = (1.0 - lam) * l_inv + lam * l_unif + res_reg * res_pen
            return total, (l_inv, l_unif, res_pen)

        grad_fn = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))
        m_state = jax.tree.map(jnp.zeros_like, train_params)
        v_state = jax.tree.map(jnp.zeros_like, train_params)
        beta1, beta2, adam_eps = float(cfg.beta1), float(cfg.beta2), float(cfg.adam_eps)
        lr = float(cfg.lr)

        @jax.jit
        def adam_step(tp, ms, vs, grads, step_idx):
            t = step_idx + 1.0
            ms = jax.tree.map(lambda m_, g_: beta1 * m_ + (1.0 - beta1) * g_, ms, grads)
            vs = jax.tree.map(lambda v_, g_: beta2 * v_ + (1.0 - beta2) * (g_ * g_), vs, grads)
            bc1 = 1.0 - beta1 ** t
            bc2 = 1.0 - beta2 ** t
            tp = jax.tree.map(
                lambda p_, m_, v_: p_ - lr * (m_ / bc1) / (jnp.sqrt(v_ / bc2) + adam_eps),
                tp,
                ms,
                vs,
            )
            return tp, ms, vs

        history = TrainHistory()
        key = jax.random.PRNGKey(cfg.seed)
        for step in range(int(cfg.steps)):
            key, k_batch, k_slice = jax.random.split(key, 3)
            if batch_size < n_total:
                idx = jax.random.choice(k_batch, n_total, shape=(batch_size,), replace=False)
                bx = {m: x_data[m][idx] for m in present}
                bm = {m: mask_data[m][idx] for m in present}
            else:
                bx, bm = x_data, mask_data

            (tot, (li, lu, rp)), grads = grad_fn(train_params, bx, bm, k_slice)
            train_params, m_state, v_state = adam_step(
                train_params, m_state, v_state, grads, jnp.asarray(step, dtype=jnp.float32)
            )
            history.total.append(float(tot))
            history.inv.append(float(li))
            history.unif.append(float(lu))
            history.ortho.append(float(rp))

        for m in trainable:
            self.params[m] = train_params[m]
        return history

    fit = fit_offline


def parameter_scaling(
    modality_dims: Mapping[str, int],
    sphere_dim: int = 16,
) -> dict[str, int | float]:
    """Compare parameter count of O(M) SphericalAligner vs pairwise-head O(M^2) CLIP."""
    dims = [int(v) for v in modality_dims.values()]
    m = len(dims)
    d = int(sphere_dim)
    linear_params = sum(d * dm for dm in dims)
    pairwise_pairs = m * (m - 1) // 2
    pairwise_params = (m - 1) * linear_params if m > 1 else linear_params
    ratio = float(pairwise_params) / float(max(linear_params, 1))
    return {
        "num_modalities": m,
        "sphere_dim": d,
        "orthosphere_params": linear_params,
        "pairwise_clip_params": pairwise_params,
        "pairwise_tower_pairs": pairwise_pairs,
        "savings_factor": ratio,
    }


def sphere_uniformity_diagnostics(
    z: np.ndarray | jax.Array,
    seed: int = 0,
    num_slices: int = 128,
) -> dict[str, float]:
    """Compute hyperspherical uniformity diagnostics for embeddings ``z`` on ``S^{d-1}``."""
    z_arr = jnp.asarray(z, dtype=jnp.float32)
    key = jax.random.PRNGKey(seed)
    return {
        "susreg_w2": float(susreg_loss(z_arr, key, num_slices=num_slices)),
        "mean_pairwise_cosine": float(mean_pairwise_cosine(z_arr)),
    }
