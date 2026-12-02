"""Deterministic real Mutually Unbiased Bases (MUB) and Haar-QR Stiefel initialization.

For any even power of two ``d = 2^{2k}`` (``k >= 1``: ``d in {4, 16, 64, 256, 1024, ...}``),
constructs three exact real mutually unbiased bases in ``R^d`` via the Sylvester
Walsh-Hadamard matrix ``H_d`` and the quadratic bent-function sign diagonal ``D``:
    B_0 = I_d
    B_1 = H_d / sqrt(d)
    B_2 = D H_d / sqrt(d),   D_{ii} = (-1)^{f(i)},   f(i) = XOR_{j=0}^{k-1} (b_{2j} AND b_{2j+1}).

Properties:
1. Exact orthonormality: ``B_a^T B_a = I_d`` to machine precision.
2. Exact Welch-optimal cross-coherence: ``|(B_a^T B_b)_{ij}| = 1 / sqrt(d)`` for all ``a != b``.
3. Exact dyadic binary entries in ``{0, 1, +-2^{-k}}`` (bit-for-bit identical in float32 & float64).

For arbitrary dimensions ``d`` (or when more than 3 full-width modality frames are requested),
falls back cleanly to Haar-random QR orthonormal matrices with ``O(1 / sqrt(d))`` expected
cross-coherence.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np


def is_even_power_of_two(d: int) -> bool:
    """Return True iff ``d = 2^{2k}`` for an integer ``k >= 1`` (4, 16, 64, 256, ...)."""
    d = int(d)
    if d < 4 or (d & (d - 1)) != 0:
        return False
    bits = d.bit_length() - 1
    return (bits % 2) == 0


def walsh_hadamard_matrix(d: int) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard matrix ``H_d / sqrt(d)`` for power-of-two ``d``."""
    d = int(d)
    if d < 1 or (d & (d - 1)) != 0:
        raise ValueError(f"d must be a positive power of two, got {d}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(d))


def bent_sign_diagonal(d: int) -> np.ndarray:
    """Quadratic bent-function sign vector ``(-1)^{f(i)}`` on ``F_2^{2k}`` for ``d = 2^{2k}``.

    Uses the standard Maiorana-McFarland quadratic bent function
        f(i) = (i_0 AND i_1) XOR (i_2 AND i_3) XOR ... XOR (i_{2k-2} AND i_{2k-1}),
    whose Walsh-Hadamard spectrum has constant magnitude ``sqrt(d)`` everywhere.
    """
    d = int(d)
    if not is_even_power_of_two(d):
        raise ValueError(f"Bent-function MUB requires d = 2^(2k) >= 4, got {d}")
    num_bits = d.bit_length() - 1
    k = num_bits // 2
    idx = np.arange(d, dtype=np.int64)
    parity = np.zeros(d, dtype=np.int64)
    for j in range(k):
        b0 = (idx >> (2 * j)) & 1
        b1 = (idx >> (2 * j + 1)) & 1
        parity ^= b0 & b1
    return np.where(parity == 0, 1.0, -1.0).astype(np.float64)


def real_mub_bases(d: int) -> list[np.ndarray]:
    """Return 3 exact real mutually unbiased bases ``[I_d, H_d, D H_d]`` in ``R^d`` for ``d = 2^{2k}``."""
    if not is_even_power_of_two(d):
        raise ValueError(f"Exact real MUB triplet requires d = 2^(2k) >= 4, got {d}")
    h = walsh_hadamard_matrix(d)
    diag = bent_sign_diagonal(d)
    return [
        np.eye(d, dtype=np.float64),
        h,
        diag[:, None] * h,
    ]


def haar_orthonormal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Sample a Haar-distributed column-orthonormal matrix in ``St(cols, rows)`` via QR."""
    if cols > rows:
        raise ValueError(f"Expected cols <= rows for Stiefel matrix, got ({rows}, {cols})")
    q, r = np.linalg.qr(rng.normal(size=(rows, cols)))
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return (q * signs[None, :]).astype(np.float64)


def init_modality_rotations(
    modality_dims: Mapping[str, int],
    sphere_dim: int,
    mode: str = "mub",
    seed: int = 0,
    dtype=np.float32,
) -> dict[str, np.ndarray]:
    """Initialize per-modality Stiefel frames ``R_m in St(d_m, sphere_dim)``.

    Args:
        modality_dims: Mapping ``{modality_name: d_m}`` with ``1 <= d_m <= sphere_dim``.
        sphere_dim: Shared hypersphere ambient dimension ``d``.
        mode: ``"mub"`` (exact real MUB triplet packing when ``d = 2^{2k}``, with Haar-QR
            fallback for overflow frames or non-``2^{2k}`` dimensions) or ``"haar"``.
        seed: Random seed used for Haar-QR draws.
        dtype: Output numpy dtype (default ``np.float32``).
    """
    if mode not in ("mub", "haar"):
        raise ValueError(f"Unknown init mode {mode!r}; expected 'mub' or 'haar'")
    d = int(sphere_dim)
    rng = np.random.default_rng(seed)

    result: dict[str, np.ndarray] = {}
    if mode == "mub" and is_even_power_of_two(d):
        bases = real_mub_bases(d)
        # Track column cursor within each of the 3 exact MUB frames so narrow modalities
        # (e.g. two d_m = d/2 modalities) pack cleanly into one frame with zero overlap.
        cursors = [0, 0, 0]
        for name, raw_dm in modality_dims.items():
            d_m = int(raw_dm)
            if d_m < 1:
                raise ValueError(f"Modality {name!r} dim {d_m} must be >= 1")
            if d_m > d:
                # Wide Stiefel (d < d_m): row-orthonormal R R^T = I_d
                result[name] = haar_orthonormal(rng, d_m, d).T.astype(dtype)
                continue
            placed = False
            for b_idx in range(len(bases)):
                if cursors[b_idx] + d_m <= d:
                    start = cursors[b_idx]
                    result[name] = bases[b_idx][:, start : start + d_m].copy().astype(dtype)
                    cursors[b_idx] += d_m
                    placed = True
                    break
            if not placed:
                result[name] = haar_orthonormal(rng, d, d_m).astype(dtype)
        return result

    for name, raw_dm in modality_dims.items():
        d_m = int(raw_dm)
        if d_m < 1:
            raise ValueError(f"Modality {name!r} dim {d_m} must be >= 1")
        if d_m > d:
            result[name] = haar_orthonormal(rng, d_m, d).T.astype(dtype)
        else:
            result[name] = haar_orthonormal(rng, d, d_m).astype(dtype)
    return result


def max_cross_coherence(rotations: Mapping[str, np.ndarray]) -> float:
    """Maximum absolute inner product ``max_{a != b, i, j} |(R_a^T R_b)_{ij}|`` across frames."""
    mats = [np.asarray(v, dtype=np.float64) for v in rotations.values()]
    if len(mats) < 2:
        return 0.0
    max_val = 0.0
    for i in range(len(mats)):
        for j in range(i + 1, len(mats)):
            c = float(np.max(np.abs(mats[i].T @ mats[j])))
            if c > max_val:
                max_val = c
    return max_val
