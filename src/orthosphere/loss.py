"""Hyperspherical uniformity, O(M) multimodal invariance, and Stiefel manifold losses.

Implements:
* **SUSReg (Sliced Uniformity on the Sphere Regularizer)**: Cramer-Wold 1D random-slice
  squared Wasserstein-2 discrepancy between projected unit embeddings and the exact
  analytical uniform-sphere marginal on S^{d-1},
      rho_d(v) proportional to (1 - v^2)^{(d - 3) / 2},   v in [-1, 1],
  whose exact quantiles follow from t = (v + 1) / 2 ~ Beta((d - 1) / 2, (d - 1) / 2).
* **Wang-Isola Gaussian potential uniformity loss** on S^{d-1} (O(N^2) baseline).
* **SIGReg Gaussianity regularizer**: Cramer-Wold 1D Epps-Pulley characteristic-function
  test against N(0, 1) on variance-normalized projections sqrt(d) * (u^T z).
* **Shared-centroid O(M) multimodal invariance loss** with partial active-modality masks:
      L_inv = (1 / |M_n|) sum_{m in M_n} ||z_{n,m} - mu_n||_2^2,
  strictly linear in the number of modalities M.
* **Stiefel manifold regularizers and exact retractions**: Frobenius deviation
  ||R_m^T R_m - I_{d_m}||_F^2, differentiable QR, exact Cayley transform, and
  1-step Newton-Schulz polar retraction.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import betaincinv

EPS = 1e-8


def l2_normalize(x: jax.Array, axis: int = -1, eps: float = EPS) -> jax.Array:
    """Project vectors onto the unit hypersphere with safe zero-norm handling."""
    norm = jnp.sqrt(jnp.sum(x * x, axis=axis, keepdims=True) + eps * eps)
    return x / norm


@lru_cache(maxsize=512)
def _cached_uniform_sphere_quantiles(n: int, dim: int) -> tuple[float, ...]:
    """Exact midpoint quantiles of the 1D marginal of Unif(S^{dim-1}) on [-1, 1].

    For z ~ Unif(S^{d-1}) and any fixed unit direction u, v = u^T z has density
    proportional to (1 - v^2)^{(d-3)/2} on [-1, 1]. Substituting t = (v + 1) / 2 gives
    t ~ Beta((d - 1) / 2, (d - 1) / 2), so v = 2 * betaincinv(a, a, q) - 1.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if dim < 2:
        raise ValueError(f"dim must be >= 2 for S^{{d-1}}, got {dim}")
    alpha = 0.5 * (dim - 1)
    q = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    t = betaincinv(alpha, alpha, q)
    v = 2.0 * t - 1.0
    return tuple(float(x) for x in v)


def uniform_sphere_quantiles(n: int, dim: int, dtype=jnp.float32) -> jax.Array:
    """Return exact sorted 1D marginal quantiles (shape ``(n,)``) of ``Unif(S^{dim-1})``."""
    return jnp.asarray(_cached_uniform_sphere_quantiles(int(n), int(dim)), dtype=dtype)


def susreg_loss(
    z: jax.Array,
    key: jax.Array,
    num_slices: int = 64,
    target_quantiles: jax.Array | None = None,
    eps: float = EPS,
) -> jax.Array:
    """Cramer-Wold 1D sliced Wasserstein-2^2 hyperspherical uniformity loss (SUSReg).

    Args:
        z: Embeddings of shape ``(N, d)`` (normalized internally to ``S^{d-1}``).
        key: JAX PRNG key used to draw ``num_slices`` random unit directions on ``S^{d-1}``.
        num_slices: Number of random 1D slices ``K``.
        target_quantiles: Optional precomputed exact target quantiles of shape ``(N,)``.
            If omitted, computed analytically from ``Beta((d-1)/2, (d-1)/2)``.
        eps: Numerical floor for unit normalization.

    Returns:
        Scalar mean squared 1D Wasserstein-2 discrepancy across the ``K`` random slices.
    """
    if z.ndim != 2:
        raise ValueError(f"z must have shape (N, d), got {z.shape}")
    n, dim = int(z.shape[0]), int(z.shape[1])
    z_unit = l2_normalize(z, axis=-1, eps=eps)

    directions = jax.random.normal(key, (dim, num_slices), dtype=z_unit.dtype)
    directions = l2_normalize(directions, axis=0, eps=eps)

    projections = z_unit @ directions
    sorted_proj = jnp.sort(projections, axis=0)

    if target_quantiles is None:
        target = uniform_sphere_quantiles(n, dim, dtype=z_unit.dtype)
    else:
        target = jnp.asarray(target_quantiles, dtype=z_unit.dtype)

    diff = sorted_proj - target[:, None]
    return jnp.mean(diff * diff)


def wang_isola_uniformity_loss(
    z: jax.Array,
    t: float = 2.0,
    eps: float = EPS,
) -> jax.Array:
    """Wang & Isola (2020) pairwise Gaussian potential uniformity loss on S^{d-1}.

    Computes:
        L_unif(Z; t) = log( (1 / (N * (N - 1))) sum_{i != j} exp(-t ||z_i - z_j||_2^2) ).
    Complexity: O(N^2 d).
    """
    if z.ndim != 2:
        raise ValueError(f"z must have shape (N, d), got {z.shape}")
    n = int(z.shape[0])
    if n < 2:
        return jnp.asarray(0.0, dtype=z.dtype)
    z_unit = l2_normalize(z, axis=-1, eps=eps)
    # ||z_i - z_j||^2 = 2 - 2 z_i^T z_j for unit vectors
    sim = z_unit @ z_unit.T
    sq_dist = jnp.maximum(2.0 - 2.0 * sim, 0.0)
    logits = -float(t) * sq_dist
    mask = jnp.eye(n, dtype=jnp.bool_)
    logits = jnp.where(mask, -jnp.inf, logits)
    return jax.scipy.special.logsumexp(logits) - jnp.log(float(n * (n - 1)))


def sigreg_gaussian_loss(
    z: jax.Array,
    key: jax.Array,
    num_slices: int = 64,
    num_knots: int = 17,
    t_max: float = 3.0,
    eps: float = EPS,
) -> jax.Array:
    """Sliced Isotropic Gaussian Regularizer (SIGReg, Epps-Pulley CF test).

    Projects unit embeddings onto K random unit directions u_k ~ Unif(S^{d-1}),
    rescales by sqrt(d) so isotropic sphere projections have unit variance, and
    integrates the squared characteristic-function discrepancy against N(0, 1):
        (1/K) sum_k int_{-t_max}^{t_max} |phi_hat_k(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt.
    """
    if z.ndim != 2:
        raise ValueError(f"z must have shape (N, d), got {z.shape}")
    _, dim = int(z.shape[0]), int(z.shape[1])
    z_unit = l2_normalize(z, axis=-1, eps=eps)

    directions = jax.random.normal(key, (dim, num_slices), dtype=z_unit.dtype)
    directions = l2_normalize(directions, axis=0, eps=eps)

    # Rescale by sqrt(d) so isotropic vectors on S^{d-1} have marginal variance 1.0
    proj = (z_unit @ directions) * jnp.sqrt(float(dim))  # (N, K)

    # Symmetric trapezoidal quadrature grid on [0, t_max] (even integrand in t)
    t_grid = jnp.linspace(0.0, float(t_max), int(num_knots), dtype=z_unit.dtype)  # (T,)
    dt = float(t_max) / float(max(int(num_knots) - 1, 1))
    trap_w = jnp.ones((int(num_knots),), dtype=z_unit.dtype) * (2.0 * dt)
    trap_w = trap_w.at[0].set(dt)
    trap_w = trap_w.at[-1].set(dt)

    # Empirical characteristic function: Re = mean(cos(t * proj)), Im = mean(sin(t * proj))
    angles = proj[:, :, None] * t_grid[None, None, :]  # (N, K, T)
    ecf_cos = jnp.mean(jnp.cos(angles), axis=0)        # (K, T)
    ecf_sin = jnp.mean(jnp.sin(angles), axis=0)        # (K, T)

    target_cf = jnp.exp(-0.5 * t_grid * t_grid)        # (T,)
    weight_fn = target_cf                              # Gaussian integration weight exp(-t^2/2)

    sq_err = (ecf_cos - target_cf[None, :]) ** 2 + ecf_sin ** 2  # (K, T)
    integral = jnp.sum(sq_err * (weight_fn * trap_w)[None, :], axis=-1)  # (K,)
    return jnp.mean(integral)


def multimodal_invariance_loss(
    embeddings: Mapping[str, jax.Array] | Sequence[jax.Array],
    active_mask: Mapping[str, jax.Array] | Sequence[jax.Array] | None = None,
    stop_grad_centroid: bool = False,
    weights: Mapping[str, float] | Sequence[float] | None = None,
    eps: float = EPS,
) -> jax.Array:
    """Strictly O(M) shared-centroid multimodal invariance loss on S^{d-1}.

    For each sample n with active modalities M_n:
        mu_n = norm(sum_{m in M_n} w_m z_{n,m})
        L_inv(n) = (1 / |M_n|) sum_{m in M_n} ||z_{n,m} - mu_n||_2^2

    Never constructs an M x M pairwise similarity matrix: cost is O(M * N * d).
    """
    if isinstance(embeddings, Mapping):
        names = tuple(embeddings.keys())
        if not names:
            raise ValueError("embeddings must be non-empty")
        z_list = [l2_normalize(embeddings[m], axis=-1, eps=eps) for m in names]
        n = int(z_list[0].shape[0])
        dtype = z_list[0].dtype
        if active_mask is None:
            m_list = [jnp.ones((n,), dtype=dtype) for _ in names]
        else:
            m_list = [jnp.asarray(active_mask[m], dtype=dtype) for m in names]
        if weights is None:
            w_list = [1.0 for _ in names]
        else:
            w_list = [float(weights[m]) for m in names]
    else:
        z_list = [l2_normalize(z, axis=-1, eps=eps) for z in embeddings]
        if not z_list:
            raise ValueError("embeddings must be non-empty")
        n = int(z_list[0].shape[0])
        dtype = z_list[0].dtype
        if active_mask is None:
            m_list = [jnp.ones((n,), dtype=dtype) for _ in z_list]
        else:
            m_list = [jnp.asarray(mask, dtype=dtype) for mask in active_mask]
        if weights is None:
            w_list = [1.0 for _ in z_list]
        else:
            w_list = [float(w) for w in weights]

    centroid_sum = jnp.zeros_like(z_list[0])
    active_count = jnp.zeros((n,), dtype=dtype)
    for z_m, a_m, w_m in zip(z_list, m_list, w_list):
        centroid_sum = centroid_sum + (w_m * a_m)[:, None] * z_m
        active_count = active_count + a_m

    centroid = l2_normalize(centroid_sum, axis=-1, eps=eps)
    if stop_grad_centroid:
        centroid = jax.lax.stop_gradient(centroid)

    sq_dist_sum = jnp.zeros((n,), dtype=dtype)
    for z_m, a_m in zip(z_list, m_list):
        diff = z_m - centroid
        sq_dist_sum = sq_dist_sum + a_m * jnp.sum(diff * diff, axis=-1)

    valid = (active_count >= 2.0).astype(dtype)
    per_sample = sq_dist_sum / jnp.maximum(active_count, 1.0)
    return jnp.sum(valid * per_sample) / jnp.maximum(jnp.sum(valid), 1.0)


def orthogonality_loss(rotations: Mapping[str, jax.Array] | Sequence[jax.Array]) -> jax.Array:
    """Mean Frobenius squared Stiefel error across modalities (tall/square and wide).

    For tall/square ``R_m`` of shape ``(d, d_m)`` (``d >= d_m``): ``||R_m^T R_m - I_{d_m}||_F^2``.
    For wide ``R_m`` of shape ``(d, d_m)`` (``d < d_m``):         ``||R_m R_m^T - I_d||_F^2``.
    """
    mats = list(rotations.values()) if isinstance(rotations, Mapping) else list(rotations)
    if not mats:
        return jnp.asarray(0.0, dtype=jnp.float32)
    total = jnp.asarray(0.0, dtype=mats[0].dtype)
    for r_m in mats:
        d, d_m = int(r_m.shape[0]), int(r_m.shape[1])
        if d >= d_m:
            gram = r_m.T @ r_m
            eye = jnp.eye(d_m, dtype=r_m.dtype)
        else:
            gram = r_m @ r_m.T
            eye = jnp.eye(d, dtype=r_m.dtype)
        diff = gram - eye
        total = total + jnp.sum(diff * diff)
    return total / float(len(mats))


def project_orthogonal_qr(raw: jax.Array) -> jax.Array:
    """Differentiable QR retraction onto the Stiefel manifold (tall/square and wide).

    * Tall/square (``d >= d_m``): column-orthonormal ``R^T R = I_{d_m}``.
    * Wide (``d < d_m``):         row-orthonormal ``R R^T = I_d``.
    """
    d, d_m = int(raw.shape[0]), int(raw.shape[1])
    if d >= d_m:
        q, r = jnp.linalg.qr(raw, mode="reduced")
        signs = jnp.where(jnp.diag(r) >= 0.0, 1.0, -1.0).astype(raw.dtype)
        return q * signs[None, :]
    q, r = jnp.linalg.qr(raw.T, mode="reduced")
    signs = jnp.where(jnp.diag(r) >= 0.0, 1.0, -1.0).astype(raw.dtype)
    return (q * signs[None, :]).T


def cayley_orthogonal(skew_raw: jax.Array, out_cols: int | None = None) -> jax.Array:
    """Exact orthogonal matrix via the Cayley transform ``Q = (I + A)^{-1}(I - A)``.

    Given a square parameter matrix ``skew_raw`` of shape ``(d, d)``, constructs the
    skew-symmetric matrix ``A = 0.5 * (skew_raw - skew_raw^T)`` and returns the first
    ``out_cols`` columns of ``Q``, guaranteeing ``R^T R = I_{out_cols}`` to machine precision.
    """
    d = int(skew_raw.shape[0])
    if skew_raw.shape != (d, d):
        raise ValueError(f"cayley_orthogonal expects a square (d, d) matrix, got {skew_raw.shape}")
    a = 0.5 * (skew_raw - skew_raw.T)
    eye = jnp.eye(d, dtype=skew_raw.dtype)
    q = jnp.linalg.solve(eye + a, eye - a)
    cols = d if out_cols is None else int(out_cols)
    if cols > d:
        raise ValueError(f"out_cols ({cols}) cannot exceed d ({d})")
    return q[:, :cols]


def newton_schulz_step(w: jax.Array, beta: float = 0.5) -> jax.Array:
    """Single local cubic Newton-Schulz Stiefel retraction step.

    For tall/square ``(d, d_m)`` (``d >= d_m``): ``W <- (1 + beta) W - beta W (W^T W)``.
    For wide ``(d, d_m)`` (``d < d_m``):         ``W <- (1 + beta) W - beta (W W^T) W``.
    At ``beta = 0.5`` this is the quadratically convergent polar factor iteration
    ``1.5 W - 0.5 W W^T W`` with attraction basin ``sigma_k in (0, sqrt(3))``.
    """
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if rows >= cols:
        return w + beta * (w - w @ (w.T @ w))
    return w + beta * (w - (w @ w.T) @ w)


def polar_cum_ns(
    mat: jax.Array,
    anchor: jax.Array | None = None,
    ridge_rel: float = 1e-3,
    quintic_steps: int = 9,
    cubic_steps: int = 4,
    eps: float = EPS,
) -> jax.Array:
    """Zero-SVD persistent-ridge quintic-cubic polar retraction (OrthoSphere-CumNS).

    Applies optional scale-adaptive persistent ridge ``C_hat = C + ridge_rel * ||C||_F * anchor``,
    Frobenius normalization ``Y^(0) = C_hat / (||C_hat||_F + eps)``, ``quintic_steps``
    Muon-quintic Newton-Schulz iterations (``a=3.4445, b=-4.7750, c=2.0315``), and
    ``cubic_steps`` quadratic cubic polish steps (``beta = 0.5``). Handles tall, square,
    and wide shapes with zero SVD calls.
    """
    c_mat = mat
    if anchor is not None and ridge_rel > 0.0:
        c_norm = jnp.sqrt(jnp.sum(c_mat * c_mat) + eps * eps)
        c_mat = c_mat + float(ridge_rel) * c_norm * anchor
    y = c_mat / (jnp.sqrt(jnp.sum(c_mat * c_mat) + eps * eps))
    rows, cols = int(y.shape[0]), int(y.shape[1])
    a_q, b_q, c_q = 3.4445, -4.7750, 2.0315
    for _ in range(int(quintic_steps)):
        if rows >= cols:
            g = y.T @ y
            y = a_q * y + y @ (b_q * g + c_q * (g @ g))
        else:
            g = y @ y.T
            y = a_q * y + (b_q * g + c_q * (g @ g)) @ y
    for _ in range(int(cubic_steps)):
        y = newton_schulz_step(y, beta=0.5)
    return y


def mean_pairwise_cosine(z: jax.Array, eps: float = EPS) -> jax.Array:
    """Mean off-diagonal pairwise cosine similarity of embeddings ``z`` on ``S^{d-1}``."""
    n = int(z.shape[0])
    if n < 2:
        return jnp.asarray(0.0, dtype=z.dtype)
    z_unit = l2_normalize(z, axis=-1, eps=eps)
    sim = z_unit @ z_unit.T
    mask = 1.0 - jnp.eye(n, dtype=z_unit.dtype)
    return jnp.sum(sim * mask) / float(n * (n - 1))


def effective_rank(z: jax.Array, eps: float = 1e-12) -> jax.Array:
    """Roy-Vetterli (2007) SVD-entropy effective rank of embedding matrix ``z``."""
    s = jnp.linalg.svd(z, compute_uv=False)
    s_sum = jnp.sum(s) + eps
    p = s / s_sum
    entropy = -jnp.sum(jnp.where(p > eps, p * jnp.log(jnp.maximum(p, eps)), 0.0))
    return jnp.exp(entropy)
