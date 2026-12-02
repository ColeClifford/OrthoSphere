#!/usr/bin/env python3
"""Independent numerical verification of ALL v9 theoretical results for OrthoSphere:
  - Theorem 1 (Tall, Square, and Wide Stiefel infinite-horizon basin, a in (0, 1/9])
  - Remark 1(ii) (Attenuated inputs ||x_t||_2 <= 1, ||mu_t||_2 <= 1, phi >= 8/19)
  - Corollary 1 (First-order Riemannian alignment descent: tall/square AND wide,
                 plus iterates inside Theorem 1's O(a^2) basin & transposed wide Landing
                 incl. non-unit ||x_t|| general inner-product identity)
  - Proposition 1 (OrthoSphere-CumNS: Part 1 exact/fp64 matrix polar error <= 8.5e-6,
                   1D fp32 scalar <= 8.6e-6, AND full fp32 matrix polar vs. orthogonality
                   audit at s_min in {1e-5, 1e-3}; Part 2 exact max(0, r-2t) multiplicity
                   via ker(Delta^T R_0) + persistent ridge Weyl & PSD-aligned floor;
                   Part 3 fixed-anchor LLN consistency for tall, square opp-det, and wide)
  - Lemma 1 (Unified tall/square & wide isometry + SHARP near-isometry bound
             |<z, z'> - <x, x'>| <= 2*delta / (1 + sqrt(1 - delta^2)))
  - Proposition 2 (Finite-N Chebyshev SUSReg tall-wide dichotomy for all d < d_m,
                   exact collapsed expectation -> 2/d, per-sample resultant equiv.)
  - Appendix Remark (Dyadic real MUBs for d in {4, 16, 64, 256})

Also exports `results/verify_theory_adversarial.json` (strict RFC JSON) containing
the exact adversarial antipodal sharpness sweep across a = 1/9 and the CumNS 9+4
spectral contraction curve for plotting.

Zero external dependencies beyond numpy and scipy.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.special import betaincinv


EPS = 1e-8
REPO_ROOT = Path(__file__).resolve().parent.parent


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = EPS) -> np.ndarray:
    norm = np.sqrt(np.sum(x * x, axis=axis, keepdims=True) + eps * eps)
    return x / norm


def project_stiefel_qr(raw: np.ndarray) -> np.ndarray:
    """Unified QR retraction: R^T R = I_{d_m} for d >= d_m, R R^T = I_d for d < d_m."""
    d, dm = raw.shape
    if d >= dm:
        q, r = np.linalg.qr(raw, mode="reduced")
        signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
        return q * signs[None, :]
    q, r = np.linalg.qr(raw.T, mode="reduced")
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return (q * signs[None, :]).T


def uniform_sphere_quantiles(n: int, dim: int) -> np.ndarray:
    alpha = 0.5 * (dim - 1)
    q = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    return 2.0 * betaincinv(alpha, alpha, q) - 1.0


def build_real_mubs(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct three exact real MUBs {I_d, H_d, D_d H_d} in R^d for d = 2^{2k}."""
    d = 1 << (2 * k)
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    h = h / math.sqrt(float(d))

    f_vals = np.zeros(d, dtype=np.int64)
    for i in range(d):
        parity = 0
        for j in range(k):
            b0 = (i >> (2 * j)) & 1
            b1 = (i >> (2 * j + 1)) & 1
            parity ^= (b0 & b1)
        f_vals[i] = parity
    diag = np.where(f_vals == 0, 1.0, -1.0)
    return np.eye(d, dtype=np.float64), h, diag[:, None] * h, f_vals


def ns_step(r: np.ndarray, beta: float = 0.5) -> np.ndarray:
    d, dm = r.shape
    if d >= dm:
        return (1.0 + beta) * r - beta * (r @ (r.T @ r))
    return (1.0 + beta) * r - beta * ((r @ r.T) @ r)


def p5_scalar(s: np.ndarray | float) -> np.ndarray | float:
    return 3.4445 * s - 4.7750 * (s ** 3) + 2.0315 * (s ** 5)


def f_half_scalar(s: np.ndarray | float) -> np.ndarray | float:
    return 1.5 * s - 0.5 * (s ** 3)


def cumns_polar_9_4(c_mat: np.ndarray) -> np.ndarray:
    """Exact OrthoSphere-CumNS zero-SVD polar extractor: Frobenius scaling + 9 quintic + 4 cubic."""
    d, dm = c_mat.shape
    frob = float(np.linalg.norm(c_mat, ord="fro"))
    y = c_mat / (frob + EPS)
    if d >= dm:
        for _ in range(9):
            g = y.T @ y
            y = 3.4445 * y - 4.7750 * (y @ g) + 2.0315 * (y @ (g @ g))
        for _ in range(4):
            y = 1.5 * y - 0.5 * (y @ (y.T @ y))
    else:
        for _ in range(9):
            g = y @ y.T
            y = 3.4445 * y - 4.7750 * (g @ y) + 2.0315 * ((g @ g) @ y)
        for _ in range(4):
            y = 1.5 * y - 0.5 * ((y @ y.T) @ y)
    return y


def exact_eps_star(a: float) -> tuple[float, float]:
    assert 0.0 < a <= 1.0 / 9.0 + 1e-15
    disc = max(0.0, (1.0 - 9.0 * a) / (1.0 - a))
    delta_star = 0.5 * (1.0 - math.sqrt(disc))
    eps_star = 0.5 * (delta_star ** 2) * (3.0 - delta_star)
    return delta_star, eps_star


def verify_lemma1_isometry(rng: np.random.Generator) -> None:
    print("=== Lemma 1: Unified Tall/Square & Wide Isometry + Sharp Near-Isometry ===")
    max_dot_err = 0.0
    max_geo_err = 0.0
    for d, dm in [(4, 4), (16, 8), (16, 16), (64, 32), (128, 64)]:
        x = rng.standard_normal((200, dm))
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        r = project_stiefel_qr(rng.standard_normal((d, dm)))
        assert float(np.max(np.abs(r.T @ r - np.eye(dm)))) < 1e-13
        z = x @ r.T
        max_dot_err = max(max_dot_err, float(np.max(np.abs(z @ z.T - x @ x.T))))
        i1 = rng.integers(0, len(x), size=500)
        i2 = rng.integers(0, len(x), size=500)
        geo_x = 2.0 * np.arctan2(np.linalg.norm(x[i1] - x[i2], axis=-1), np.linalg.norm(x[i1] + x[i2], axis=-1))
        geo_z = 2.0 * np.arctan2(np.linalg.norm(z[i1] - z[i2], axis=-1), np.linalg.norm(z[i1] + z[i2], axis=-1))
        max_geo_err = max(max_geo_err, float(np.max(np.abs(geo_z - geo_x))))
    assert max_dot_err < 1e-13 and max_geo_err < 1e-12
    print(f"  Tall/Square exact isometry PASS: dot={max_dot_err:.2e}, geo={max_geo_err:.2e}")

    # Wide Stiefel exact subspace isometry
    max_proj_err = 0.0
    max_sub_err = 0.0
    max_null_err = 0.0
    for d, dm in [(8, 16), (16, 64), (32, 128)]:
        r = project_stiefel_qr(rng.standard_normal((d, dm)))
        assert float(np.max(np.abs(r @ r.T - np.eye(d)))) < 1e-13
        p = r.T @ r
        max_proj_err = max(max_proj_err, float(np.max(np.abs(p @ p - p))))
        x = rng.standard_normal((100, dm))
        max_sub_err = max(max_sub_err, float(np.max(np.abs((x @ r.T) @ (x @ r.T).T - (x @ p.T) @ (x @ p.T).T))))
        coeffs = rng.standard_normal((100, d))
        coeffs /= np.linalg.norm(coeffs, axis=-1, keepdims=True)
        x_in = coeffs @ r
        z_in = x_in @ r.T
        max_sub_err = max(max_sub_err, float(np.max(np.abs(z_in @ z_in.T - x_in @ x_in.T))))
        x_null = x @ (np.eye(dm) - p).T
        max_null_err = max(max_null_err, float(np.max(np.abs(x_null @ r.T))))
    assert max_proj_err < 1e-13 and max_sub_err < 1e-12 and max_null_err < 1e-13
    print(
        f"  Wide Stiefel exact subspace isometry PASS: "
        f"proj_idemp={max_proj_err:.2e}, sub_dot={max_sub_err:.2e}, ker_annih={max_null_err:.2e}"
    )

    # SHARP near-isometry bound:
    #   |<z, z'> - <x, x'>| <= 2*delta / (1 + sqrt(1 - delta^2))
    #   |d_S(z, z') - d_S(x, x')| <= 2 * arcsin(delta / (1 + sqrt(1 - delta^2)))
    for shape, label in [((32, 16), "tall"), ((16, 32), "wide")]:
        d, dm = shape
        k = min(d, dm)
        for delta in [1e-4, 1e-2, 0.1, 0.3, 0.5]:
            rho = delta / (1.0 + math.sqrt(1.0 - delta * delta))
            cos_bound = 2.0 * rho
            geo_bound = 2.0 * math.asin(rho)
            worst_cos_ratio = 0.0
            worst_geo_ratio = 0.0
            for _ in range(300):
                u, _, vt = np.linalg.svd(rng.standard_normal((d, dm)), full_matrices=False)
                s = np.sqrt(rng.uniform(1.0 - delta, 1.0 + delta, size=k))
                s[0] = math.sqrt(1.0 + delta)
                s[-1] = math.sqrt(1.0 - delta)
                r = (u * s[None, :]) @ vt
                if d >= dm:
                    x = rng.standard_normal((24, dm))
                    x /= np.linalg.norm(x, axis=-1, keepdims=True)
                else:
                    c = rng.standard_normal((24, d))
                    c /= np.linalg.norm(c, axis=-1, keepdims=True)
                    x = c @ vt
                y = x @ r.T
                z = y / np.linalg.norm(y, axis=-1, keepdims=True)
                cos_err = float(np.max(np.abs(z @ z.T - x @ x.T)))
                assert cos_err <= cos_bound + 1e-12
                worst_cos_ratio = max(worst_cos_ratio, cos_err / cos_bound)
                gx = np.arccos(np.clip(x @ x.T, -1.0, 1.0))
                gz = np.arccos(np.clip(z @ z.T, -1.0, 1.0))
                geo_err = float(np.max(np.abs(gz - gx)))
                assert geo_err <= geo_bound + 1e-11
                worst_geo_ratio = max(worst_geo_ratio, geo_err / geo_bound)
        # Verify exact tightness on worst-case 2D plane: attained to 1e-14!
        delta_t = 0.3
        rho_t = delta_t / (1.0 + math.sqrt(1.0 - delta_t * delta_t))
        alpha_opt = 0.5 * math.acos(-rho_t)
        s_diag = np.diag([math.sqrt(1.0 + delta_t), math.sqrt(1.0 - delta_t)])
        x1 = np.array([math.cos(alpha_opt), math.sin(alpha_opt)])
        x2 = np.array([math.cos(alpha_opt), -math.sin(alpha_opt)])
        z1 = (s_diag @ x1) / np.linalg.norm(s_diag @ x1)
        z2 = (s_diag @ x2) / np.linalg.norm(s_diag @ x2)
        attained = abs(float(np.dot(z1, z2) - np.dot(x1, x2)))
        assert abs(attained - 2.0 * rho_t) < 1e-14
        print(
            f"  Sharp near-isometry ({label} {d}x{dm}, 2*delta/(1+sqrt(1-delta^2))): "
            f"rand_max_ratio={worst_cos_ratio:.4f} <= 1.0, 2D tightness err={abs(attained-2*rho_t):.2e} PASS"
        )


def verify_theorem1_and_corollary1(rng: np.random.Generator) -> dict:
    print("\n=== Theorem 1 (Tall/Square/Wide) + Remark 1(ii) + Corollary 1 (Tall/Wide + Basin) ===")
    phi = 0.5

    # 1. Exact NS polynomial for tall, square, wide
    for shape in [(16, 8), (16, 16), (8, 16)]:
        u, _, vt = np.linalg.svd(rng.standard_normal(shape), full_matrices=False)
        k = min(shape)
        sigmas = np.linspace(0.15, 1.68, k)
        r = (u * sigmas[None, :]) @ vt
        r_next = ns_step(r, beta=0.5)
        s_next = np.linalg.svd(r_next, compute_uv=False)
        expected = np.sort(f_half_scalar(sigmas))[::-1]
        assert float(np.max(np.abs(s_next - expected))) < 1e-13
        assert np.all(s_next <= 1.0 + 1e-14)
    print("  Exact NS singular-value polynomial (tall/square/wide) PASS")

    # 2. Sharp rank-1 perturbation bounds across TALL, SQUARE, AND WIDE (with ||mu|| <= 1)
    for d, dm in [(16, 16), (16, 8), (32, 12), (8, 16), (12, 32)]:
        k = min(d, dm)
        for _ in range(3000):
            eta = float(rng.uniform(0.01, 0.5))
            g = float(rng.uniform(0.0, 1.0))
            u, _, vt = np.linalg.svd(rng.standard_normal((d, dm)), full_matrices=False)
            s_cur = rng.uniform(0.5, 1.2, size=k)
            r = (u * s_cur[None, :]) @ vt
            s_max, s_min = float(np.max(s_cur)), float(np.min(s_cur))
            x = rng.standard_normal(dm)
            x /= np.linalg.norm(x)
            rx = r @ x
            rx_n = float(np.linalg.norm(rx))
            mode = int(rng.integers(0, 4))
            if mode == 0 or rx_n < 1e-9:
                mu = rng.standard_normal(d)
                mu /= np.linalg.norm(mu)
            elif mode == 1:
                mu = -rx / rx_n
            elif mode == 2:
                mu = rng.standard_normal(d)
                mu = mu / (np.linalg.norm(mu) + 1e-6) * float(rng.uniform(0.5, 1.0))
            else:
                mu = rx / rx_n
            a_eff = eta * g / (1.0 + phi)
            r_tilde = r + a_eff * np.outer(mu - rx, x)
            s_tilde = np.linalg.svd(r_tilde, compute_uv=False)
            assert s_tilde[0] <= s_max + a_eff + 1e-12
            assert s_tilde[-1] >= (1.0 - a_eff) * s_min - a_eff - 1e-12
    print("  Rank-1 perturbation bounds (tall/square/wide, 15,000 rand+adv incl. ||mu||<=1) PASS")

    # 3. 100k random steps across square, tall, wide + square det_sign invariance
    for d, dm, label in [
        (16, 16, "square 16x16"),
        (16, 8, "tall 16x8"),
        (8, 16, "wide 8x16"),
        (64, 32, "tall 64x32"),
        (32, 64, "wide 32x64"),
    ]:
        a = 0.10
        _, eps_star = exact_eps_star(a)
        r = project_stiefel_qr(rng.standard_normal((d, dm)))
        det0 = float(np.sign(np.linalg.det(r))) if d == dm else 0.0
        n_steps = 100_000
        xs = rng.standard_normal((n_steps, dm))
        xs /= np.linalg.norm(xs, axis=-1, keepdims=True)
        mus = rng.standard_normal((n_steps, d))
        mus /= np.linalg.norm(mus, axis=-1, keepdims=True)
        check_every = 2 if max(d, dm) <= 16 else 40
        min_s, max_s = 1.0, 1.0
        for t in range(n_steps):
            r = ns_step(r + a * np.outer(mus[t] - r @ xs[t], xs[t]), beta=0.5)
            if t % check_every == 0 or t >= n_steps - 50:
                sr = np.linalg.svd(r, compute_uv=False)
                min_s = min(min_s, float(sr[-1]))
                max_s = max(max_s, float(sr[0]))
                assert sr[-1] >= 1.0 - eps_star - 1e-12
                assert sr[0] <= 1.0 + 1e-12
                if d == dm:
                    assert float(np.sign(np.linalg.det(r))) == det0
        print(f"  100k random steps ({label}, a=0.10): sigma in [{min_s:.5f}, {max_s:.5f}] PASS")

    # 4. Adversarial antipodal sweep across a = 1/9 (exported for Figure 4!)
    a_sweep_vals = [
        0.02, 0.04, 0.06, 0.08, 0.09, 0.10, 0.105, 0.11, 1.0 / 9.0,
        0.112, 0.113, 0.115, 0.12, 0.13, 0.15, 0.20, 0.30, 0.50,
    ]
    trajectory_a_set = {0.08, 0.10, 1.0 / 9.0, 0.113, 0.115, 0.12}
    sweep_rows = []
    trajectories = {}
    for a_val in a_sweep_vals:
        s = 1.0
        min_s_signed = 1.0
        first_cross = None
        traj = [1.0]
        for t in range(1, 501):
            st = (1.0 - a_val) * s - a_val
            if st < 0.0 and first_cross is None:
                first_cross = t
            s = float(f_half_scalar(st))
            min_s_signed = min(min_s_signed, s)
            if t <= 120:
                traj.append(s)
        # Cross-verify against actual 16x8 tall AND 8x16 wide matrices for 200 steps!
        for d_m_pair in [(16, 8), (8, 16)]:
            dd, dmm = d_m_pair
            r_mat = project_stiefel_qr(rng.standard_normal((dd, dmm)))
            # Choose unit x0 in row(R_0) so ||R_0 x0|| == 1 for both tall and wide
            x0 = r_mat[0].copy() if dd < dmm else np.eye(dmm)[0]
            x0 /= np.linalg.norm(x0)
            u0 = r_mat @ x0
            u0 /= np.linalg.norm(u0)
            s_mat = 1.0
            for t in range(1, 101):
                rx = r_mat @ x0
                r_mat = ns_step(r_mat + a_val * np.outer(-u0 - rx, x0), beta=0.5)
                s_mat = float(np.dot(r_mat @ x0, u0))
                assert abs(s_mat - traj[t]) < 1e-4
        in_basin = a_val <= (1.0 / 9.0 + 1e-15)
        eps_th = exact_eps_star(a_val)[1] if in_basin else None
        floor_th = (1.0 - eps_th) if eps_th is not None else None
        if in_basin:
            assert first_cross is None and min_s_signed >= floor_th - 1e-11
        else:
            assert first_cross is not None
        sweep_rows.append(
            {
                "a": float(a_val),
                "eta_phi05": float(a_val * 1.5),
                "in_theoretical_basin": bool(in_basin),
                "theoretical_eps_star": None if eps_th is None else float(eps_th),
                "theoretical_sigma_floor": None if floor_th is None else float(floor_th),
                "min_signed_s_500": float(min_s_signed),
                "final_signed_s_500": float(s),
                "crossed_zero": first_cross is not None,
                "first_zero_crossing_step": first_cross,
            }
        )
        if any(abs(a_val - target_a) < 1e-9 for target_a in trajectory_a_set):
            key_str = "1/9" if abs(a_val - 1.0 / 9.0) < 1e-9 else f"{a_val:.3f}"
            trajectories[key_str] = {"a": float(a_val), "eta_phi05": float(a_val * 1.5), "signed_s": traj}
    print(f"  Adversarial antipodal sharpness sweep ({len(sweep_rows)} a-values, tall+wide exact match) PASS")

    # 5. Fixed Remark 1(ii): attenuated inputs ||x_t|| <= 1 and ||mu_t|| <= 1, phi >= 8/19
    for phi_test in [8.0 / 19.0, 0.5, 0.75, 1.0, 2.0]:
        for a_test in [0.02, 0.05, 0.10, 1.0 / 9.0]:
            eta_test = a_test * (1.0 + phi_test)
            _, eps_t = exact_eps_star(a_test)
            b_upper = eta_test / (1.0 + phi_test) if phi_test >= 1.0 else eta_test / (2.0 * math.sqrt(phi_test))
            assert 1.0 + b_upper < math.sqrt(3.0)
            assert 0.5 * (b_upper ** 2) * (3.0 + b_upper) <= eps_t + 1e-15
    r_att = project_stiefel_qr(rng.standard_normal((8, 16)))
    eta_att = 1.5 / 9.0
    _, eps_att = exact_eps_star(1.0 / 9.0)
    for t in range(10_000):
        x = rng.standard_normal(16)
        x /= np.linalg.norm(x)
        r_len = math.sqrt(0.5) if (t % 3 == 0) else float(rng.uniform(0.0, 1.0))
        x *= r_len
        mu = rng.standard_normal(8)
        mu = mu / np.linalg.norm(mu) * float(rng.uniform(0.5, 1.0))
        r_att = ns_step(r_att + (eta_att / (r_len * r_len + 0.5)) * np.outer(mu - r_att @ x, x), beta=0.5)
        sr = np.linalg.svd(r_att, compute_uv=False)
        assert sr[-1] >= 1.0 - eps_att - 1e-12 and sr[0] <= 1.0 + 1e-12
    print("  Fixed Remark 1(ii) attenuated inputs (||x||<=1, ||mu||<=1, wide 10k steps) PASS")

    # 6. Corollary 1: exact first-order Riemannian descent (tall/square AND wide + O(a^2) basin + gate g_t)
    for d, dm, mode in [(16, 16, "square"), (16, 8, "tall"), (8, 16, "wide"), (12, 32, "wide")]:
        max_id_err = 0.0
        max_slope_err = 0.0
        max_basin_slope_err = 0.0
        for _ in range(200):
            q_mat = project_stiefel_qr(rng.standard_normal((d, dm)))
            x = rng.standard_normal(dm)
            x /= np.linalg.norm(x)
            mu = rng.standard_normal(d)
            mu /= np.linalg.norm(mu)
            g_gate = float(rng.uniform(0.2, 1.0))
            y = q_mat @ x
            e = y - mu
            g = np.outer(e, x)
            if d >= dm:
                qtg = q_mat.T @ g
                proj = g - 0.5 * q_mat @ (qtg + qtg.T)
                c = float(np.dot(y, mu))
                perp = mu - q_mat @ (q_mat.T @ mu)
                rhs = 0.5 * (1.0 - c * c + float(np.dot(perp, perp)))
            else:
                gqt = g @ q_mat.T
                proj = g - 0.5 * (gqt + gqt.T) @ q_mat
                e2, y2, ye = float(np.dot(e, e)), float(np.dot(y, y)), float(np.dot(y, e))
                rhs = 0.5 * (e2 * (1.0 - y2) + e2 - ye * ye)
            lhs = float(np.sum(proj ** 2))
            max_id_err = max(max_id_err, abs(lhs - rhs))
            assert rhs >= -1e-14

            # Test slope from exact Q_t AND from an iterate R_t inside Theorem 1's O(a^2) basin
            a = 1e-4
            a_t = a * g_gate
            rn_exact = ns_step(q_mat - a_t * g, beta=0.5)
            ell0 = 0.5 * float(np.sum((q_mat @ x - mu) ** 2))
            ell1 = 0.5 * float(np.sum((rn_exact @ x - mu) ** 2))
            max_slope_err = max(max_slope_err, abs((ell1 - ell0) / a_t - (-rhs)))

            # Perturb singular values by 6 * a^2 (inside Theorem 1 basin!)
            u_q, _, vt_q = np.linalg.svd(q_mat, full_matrices=False)
            s_b = 1.0 - rng.uniform(0.0, 6.0 * a * a, size=min(d, dm))
            r_basin = (u_q * s_b[None, :]) @ vt_q
            g_b = np.outer(r_basin @ x - mu, x)
            rn_b = ns_step(r_basin - a_t * g_b, beta=0.5)
            ell0_b = 0.5 * float(np.sum((r_basin @ x - mu) ** 2))
            ell1_b = 0.5 * float(np.sum((rn_b @ x - mu) ** 2))
            max_basin_slope_err = max(max_basin_slope_err, abs((ell1_b - ell0_b) / a_t - (-rhs)))

        assert max_id_err < 1e-14 and max_slope_err < 2e-3 and max_basin_slope_err < 5e-3
        print(
            f"  Corollary 1 ({mode:6s} {d:2d}x{dm:2d}): id_err={max_id_err:.2e}, "
            f"exact_slope={max_slope_err:.2e}, basin_slope={max_basin_slope_err:.2e} PASS"
        )

    # 7. Transposed wide Online-Landing tangent orthogonality & general descent inner product
    for d, dm in [(8, 16), (12, 32)]:
        max_tan_err = 0.0
        max_ip_err = 0.0
        for idx in range(100):
            r_w = project_stiefel_qr(rng.standard_normal((d, dm)))
            x = rng.standard_normal(dm); x /= np.linalg.norm(x)
            if idx >= 50:
                x *= float(rng.uniform(0.3, 1.5))  # Test general non-unit ||x_t|| too!
            mu = rng.standard_normal(d); mu /= np.linalg.norm(mu)
            y = r_w @ x
            e = (y - mu) / (float(np.dot(x, x)) + phi)
            g = np.outer(e, x)
            r_psi = 0.5 * (np.outer(r_w @ (r_w.T @ e), x) - np.outer(y, e @ r_w))
            # Normal-space orthogonality: (R Psi) R^T must be skew-symmetric
            sym_part = r_psi @ r_w.T + r_w @ r_psi.T
            max_tan_err = max(max_tan_err, float(np.max(np.abs(sym_part))))
            # Exact general descent inner product: <G, R Psi> = 0.5 * (||e||^2 ||x||^2 - <y, e>^2) >= 0
            ip_val = float(np.sum(g * r_psi))
            ip_exact = 0.5 * (float(np.dot(e, e)) * float(np.dot(x, x)) - float(np.dot(y, e)) ** 2)
            max_ip_err = max(max_ip_err, abs(ip_val - ip_exact))
            assert ip_val >= -1e-14
            # Verify loss decreases for small step
            eta_l = 1e-3
            r_next = r_w - eta_l * r_psi
            ell0 = 0.5 * float(np.sum((r_w @ x - mu) ** 2))
            ell1 = 0.5 * float(np.sum((r_next @ x - mu) ** 2))
            if ip_exact > 1e-6:
                assert ell1 < ell0
        assert max_tan_err < 1e-14 and max_ip_err < 1e-14
        print(f"  Transposed Wide Online-Landing ({d:2d}x{dm:2d}, unit+general x): tan_err={max_tan_err:.2e}, ip_err={max_ip_err:.2e} PASS")

    return {"adversarial_sweep": sweep_rows, "adversarial_trajectories": trajectories}


def cumns_polar_9_4_f32(c_mat: np.ndarray) -> np.ndarray:
    """Float32 version of OrthoSphere-CumNS zero-SVD polar extractor (matching GPU runs)."""
    y = c_mat.astype(np.float32)
    frob = np.sqrt(np.sum(y * y, dtype=np.float32)) + np.float32(1e-8)
    y = y / frob
    d, dm = y.shape
    a_c, b_c, c_c = np.float32(3.4445), np.float32(-4.7750), np.float32(2.0315)
    h1, h2 = np.float32(1.5), np.float32(-0.5)
    if d >= dm:
        for _ in range(9):
            g = y.T @ y
            yg = y @ g
            y = a_c * y + b_c * yg + c_c * (yg @ g)
        for _ in range(4):
            y = h1 * y + h2 * (y @ (y.T @ y))
    else:
        for _ in range(9):
            g = y @ y.T
            gy = g @ y
            y = a_c * y + b_c * gy + c_c * (g @ gy)
        for _ in range(4):
            y = h1 * y + h2 * ((y @ y.T) @ y)
    return y


def verify_prop1_cumns(rng: np.random.Generator) -> dict:
    print("\n=== Proposition 1: OrthoSphere-CumNS Contraction (fp64/fp32), Persistent Ridge, & Consistency ===")

    # 1. Analytic interval-arithmetic check of p5 and Phi_{9,4} in float64 AND float32
    roots_s2 = np.roots([10.1575, -14.325, 3.4445])
    s_minus, s_plus = sorted(float(math.sqrt(r)) for r in roots_s2)
    assert abs(s_minus - 0.55452879) < 1e-6 and abs(s_plus - 1.05013608) < 1e-6
    p5_max = float(p5_scalar(s_minus))
    p5_min = float(p5_scalar(s_plus))
    assert abs(p5_max - 1.20236861) < 1e-6 and abs(p5_min - 0.68183146) < 1e-6
    # Verify exact p5(1.202369) == 0.946511 (inside invariant box [p5_min, p5_max])
    p5_of_max = float(p5_scalar(p5_max))
    assert abs(p5_of_max - 0.946511) < 1e-5 and p5_min <= p5_of_max <= p5_max
    # Verify 1-step entry of [s_-, 1] into I_inv
    assert p5_min <= float(p5_scalar(1.0)) <= p5_max

    # Dense verification over [1e-5, 1.0] in float64
    s_dense = np.concatenate([np.geomspace(1e-5, 1.0, 100_000), np.linspace(0.05, 1.0, 100_000)])
    y = s_dense.copy()
    for _ in range(9):
        y = p5_scalar(y)
    assert float(y.min()) >= 0.643146 and float(y.max()) <= 1.202369
    for _ in range(4):
        y = f_half_scalar(y)
    max_err_f64 = float(np.max(np.abs(1.0 - y)))
    assert max_err_f64 < 8.5e-6 and float(y.max()) <= 1.0 + 1e-14

    # Dense verification over [1e-5, 1.0] in float32
    y32 = s_dense.astype(np.float32)
    for _ in range(9):
        y32 = np.float32(3.4445) * y32 - np.float32(4.7750) * (y32 ** 3) + np.float32(2.0315) * (y32 ** 5)
    for _ in range(4):
        y32 = np.float32(1.5) * y32 - np.float32(0.5) * (y32 ** 3)
    max_err_f32 = float(np.max(np.abs(1.0 - y32.astype(np.float64))))
    assert max_err_f32 < 8.6e-6 and float(y32.max()) <= 1.0 + 1e-6

    # Check cliff at 1e-6
    v_cliff = 1e-6
    for _ in range(9):
        v_cliff = float(p5_scalar(v_cliff))
    for _ in range(4):
        v_cliff = float(f_half_scalar(v_cliff))
    assert abs(v_cliff - 0.33505956) < 1e-6

    # 1b. Full MATRIX fp64 vs. fp32 polar error & orthogonality audit on spiked spectra (s_min in {1e-5, 1e-3})
    matrix_precision_audit = {}
    for s_min_t in [1e-5, 1e-3]:
        rows_s = {}
        for d, dm in [(16, 16), (64, 64), (256, 256), (64, 128), (128, 64)]:
            r_dim = min(d, dm)
            u_m, _, vt_m = np.linalg.svd(rng.standard_normal((d, dm)), full_matrices=False)
            tail = np.geomspace(0.05 / math.sqrt(r_dim), s_min_t, r_dim - 1)
            tail = np.maximum(tail, s_min_t)
            tail[-1] = s_min_t
            s0 = math.sqrt(1.0 - float(np.sum(tail ** 2)))
            s_vec = np.concatenate([[s0], tail])
            c_sp = (u_m * s_vec[None, :]) @ vt_m
            q_ex = u_m @ vt_m
            r64 = cumns_polar_9_4(c_sp)
            r32 = cumns_polar_9_4_f32(c_sp).astype(np.float64)
            pol64 = float(np.linalg.norm(r64 - q_ex, ord=2))
            pol32 = float(np.linalg.norm(r32 - q_ex, ord=2))
            g64 = r64.T @ r64 if d >= dm else r64 @ r64.T
            g32 = r32.T @ r32 if d >= dm else r32 @ r32.T
            o64 = float(np.linalg.norm(g64 - np.eye(r_dim), ord=2))
            o32 = float(np.linalg.norm(g32 - np.eye(r_dim), ord=2))
            assert pol64 <= 8.5e-6 and o64 <= 1.71e-5
            assert o32 <= 2.5e-5  # Orthogonality stays tight in fp32
            if s_min_t >= 1e-3:
                assert pol32 < 1e-4 and o32 < 5e-6
            rows_s[f"{d}x{dm}"] = {
                "fp64_polar_err": pol64,
                "fp64_ortho_err": o64,
                "fp32_polar_err": pol32,
                "fp32_ortho_err": o32,
            }
        matrix_precision_audit[f"s_min_{s_min_t:.0e}"] = rows_s
    print(
        f"  Part 1b: Full-matrix fp64 vs fp32 audit PASS: "
        f"fp64 polar<=8.5e-6 everywhere; fp32 (256x256) ortho={matrix_precision_audit['s_min_1e-05']['256x256']['fp32_ortho_err']:.2e}, "
        f"polar(1e-5)={matrix_precision_audit['s_min_1e-05']['256x256']['fp32_polar_err']:.2e} -> "
        f"polar(1e-3)={matrix_precision_audit['s_min_1e-03']['256x256']['fp32_polar_err']:.2e}"
    )

    # 2a. Exact initial-ridge multiplicity max(0, r - 2t) + Weyl interlacing + tall ker(Delta^T R_0) check
    # Verify tall subspace ker(Delta^T R_0) on d=3, dm=2 example (R0=[e1,e2], Delta=(e1+e3)e1^T)
    r0_tall_ex = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    delta_tall_ex = np.outer([1.0, 0.0, 1.0], [1.0, 0.0])
    # w = e2 lies in row(R0) cap ker(Delta) cap ker(Delta^T R0)
    w_ex = np.array([0.0, 1.0])
    assert np.allclose(delta_tall_ex @ w_ex, 0.0) and np.allclose((delta_tall_ex.T @ r0_tall_ex) @ w_ex, 0.0)
    # Counterexample 1: r=2, t=1 -> 0 singular values at 1 (matches max(0, 2-2)=0), sigma_1 >= 1 >= sigma_2
    s_ce1 = np.linalg.svd(np.eye(2) + np.outer([1.0, 0.0], [0.0, 1.0]), compute_uv=False)
    assert s_ce1[0] >= 1.0 - 1e-12 and s_ce1[1] <= 1.0 + 1e-12 and abs(s_ce1[0] - 1.61803399) < 1e-6
    # Counterexample 2: r=4, t=2 -> 0 singular values at 1 (matches max(0, 4-4)=0), sigma_2 >= 1 >= sigma_3
    delta4 = np.outer([1, 0, 0, 0], [0, 0, 1, 0]) + np.outer([0, 1, 0, 0], [0, 0, 0, 1])
    s_ce2 = np.linalg.svd(np.eye(4) + delta4, compute_uv=False)
    assert s_ce2[1] >= 1.0 - 1e-12 and s_ce2[2] <= 1.0 + 1e-12
    # General tall/wide check for r=16, t=5 -> at least r - 2t = 6 exact singular values at gamma^t gamma_0
    for d, dm in [(24, 16), (16, 24)]:
        r_dim, t_steps, g0 = 16, 5, 1e-2
        r0 = project_stiefel_qr(rng.standard_normal((d, dm)))
        c_mat = g0 * r0.copy()
        for _ in range(t_steps):
            u_v = rng.standard_normal(d); u_v /= np.linalg.norm(u_v)
            v_v = rng.standard_normal(dm); v_v /= np.linalg.norm(v_v)
            c_mat = c_mat + np.outer(u_v, v_v)
        sv = np.linalg.svd(c_mat, compute_uv=False)
        n_exact = int(np.sum(np.abs(sv - g0) < 1e-12))
        assert n_exact >= max(0, r_dim - 2 * t_steps)
        assert sv[r_dim - t_steps - 1] >= g0 - 1e-12 and sv[t_steps] <= g0 + 1e-12
    print("  Part 2a: Exact max(0, r-2t) multiplicity + Weyl interlacing (incl. r=2,4 edge cases) PASS")

    # 2b. Scale-adaptive persistent ridge C_hat = C + gamma_rel ||C||_F R on rank-deficient fp32 matrices!
    gamma_rel = 1e-3
    pers_summary = {}
    for d, dm, rank in [(768, 768, 40), (256, 768, 40), (1024, 1024, 100)]:
        r_dim = min(d, dm)
        c_low = (rng.standard_normal((d, rank)) @ rng.standard_normal((rank, dm))).astype(np.float32)
        fn_c = float(np.linalg.norm(c_low, ord="fro"))
        # Unconditional Weyl rank-k check with arbitrary random Stiefel R0
        r_rand = project_stiefel_qr(rng.standard_normal((d, dm))).astype(np.float32)
        sv_rand = np.linalg.svd((c_low + np.float32(gamma_rel * fn_c) * r_rand).astype(np.float64), compute_uv=False)
        assert sv_rand[r_dim - rank - 1] >= gamma_rel * fn_c * (1.0 - 1e-5)
        # PSD-aligned check (exact polar equilibrium R = U V^T) + 2-pass CumNS from random R0 in float32!
        u_c, _, vt_c = np.linalg.svd(c_low.astype(np.float64), full_matrices=False)
        r_eq = (u_c @ vt_c).astype(np.float32)
        c_hat_eq = c_low + np.float32(gamma_rel * fn_c) * r_eq
        sv_eq = np.linalg.svd(c_hat_eq.astype(np.float64), compute_uv=False)
        s_min_norm = float(sv_eq[-1] / (np.linalg.norm(c_hat_eq, ord="fro") + EPS))
        floor_bound = gamma_rel / (1.0 + gamma_rel * math.sqrt(r_dim))
        assert s_min_norm >= floor_bound * (1.0 - 1e-5) and floor_bound > 1e-5
        r_ns_eq = cumns_polar_9_4_f32(c_hat_eq)
        g_eq = r_ns_eq.T @ r_ns_eq if d >= dm else r_ns_eq @ r_ns_eq.T
        oerr_eq = float(np.sum((g_eq - np.eye(r_dim, dtype=np.float32)) ** 2))
        assert oerr_eq < 1e-8
        # Also verify 2-pass iterative persistent ridge starting from cold random R0 snaps to < 1e-8!
        r_p1 = cumns_polar_9_4_f32(c_low + np.float32(gamma_rel * fn_c) * r_rand)
        r_p2 = cumns_polar_9_4_f32(c_low + np.float32(gamma_rel * fn_c) * r_p1)
        g_p2 = r_p2.T @ r_p2 if d >= dm else r_p2 @ r_p2.T
        oerr_p2 = float(np.sum((g_p2 - np.eye(r_dim, dtype=np.float32)) ** 2))
        assert oerr_p2 < 1e-8
        pers_summary[f"{d}x{dm}_rank{rank}"] = {
            "s_min_normalized": s_min_norm,
            "theoretical_floor": floor_bound,
            "fp32_oerr_F2_aligned": oerr_eq,
            "fp32_oerr_F2_2pass_from_rand": oerr_p2,
        }
        print(
            f"  Part 2b: Persistent ridge ({d}x{dm}, rank={rank}, fp32): "
            f"s_min/||C_hat||_F={s_min_norm:.2e} >= {floor_bound:.2e}, oErr_F^2={oerr_eq:.2e} PASS"
        )

    # 3. Part 3: Fixed-anchor LLN consistency for tall, square (opposite det!), and wide!
    for label, d, dm in [("tall 12x8", 12, 8), ("square 8x8 (opp det)", 8, 8), ("wide 8x12", 8, 12)]:
        q_star = project_stiefel_qr(rng.standard_normal((d, dm)))
        r0 = project_stiefel_qr(rng.standard_normal((d, dm)))
        if d == dm and np.sign(np.linalg.det(r0)) == np.sign(np.linalg.det(q_star)):
            r0[:, 0] *= -1.0  # Force opposite connected component of O(d)!
            assert np.sign(np.linalg.det(r0)) == -np.sign(np.linalg.det(q_star))
        t_total = 16_000
        xs = rng.standard_normal((t_total, dm))
        xs /= np.linalg.norm(xs, axis=-1, keepdims=True)
        ys = xs @ q_star.T
        mus = ys / np.linalg.norm(ys, axis=-1, keepdims=True)
        c_acc = 1e-2 * r0 + mus.T @ xs
        r_ns = cumns_polar_9_4(c_acc)
        # Persistent ridge iterative retraction from opposite-det R0
        r_pr = r0.copy()
        fn_acc = float(np.linalg.norm(c_acc, ord="fro"))
        for _ in range(5):
            r_pr = cumns_polar_9_4(c_acc + gamma_rel * fn_acc * r_pr)
        err_ns = float(np.linalg.norm(r_ns - q_star, ord=2))
        err_pr = float(np.linalg.norm(r_pr - q_star, ord=2))
        tol = 1e-3 if d >= dm else 0.08
        assert err_ns < tol and err_pr < tol
        print(f"  Part 3: Fixed-anchor consistency ({label:20s}, T={t_total}): ||R_NS - Q*||_2={err_ns:.4e}, pers_ridge={err_pr:.4e} PASS")

    # Export clean contraction curve for plotting/verification
    curve_s0 = np.geomspace(1e-7, 1.0, 141)
    curve_after_9 = curve_s0.copy()
    for _ in range(9):
        curve_after_9 = p5_scalar(curve_after_9)
    curve_after_9_4 = curve_after_9.copy()
    for _ in range(4):
        curve_after_9_4 = f_half_scalar(curve_after_9_4)

    print(
        f"  Part 1: CumNS 9+4 contraction PASS: fp64 max|1-Phi|={max_err_f64:.2e} (<8.5e-6), "
        f"fp32 max|1-Phi|={max_err_f32:.2e} (<8.6e-6); cliff Phi(1e-6)={v_cliff:.4f}"
    )
    return {
        "p5_crit_points": [s_minus, s_plus],
        "p5_invariant_box": [p5_min, p5_max],
        "p5_of_max": p5_of_max,
        "max_error_on_1e-5_to_1": max_err_f64,
        "float32_scalar_max_error_on_1e-5_to_1": max_err_f32,
        "float32_max_error_on_1e-5_to_1": max_err_f32,
        "matrix_fp64_vs_fp32_audit": matrix_precision_audit,
        "cliff_value_at_1e-6": v_cliff,
        "persistent_ridge_verified": pers_summary,
        "contraction_curve": [
            {"s0": float(a), "after_9_quintic": float(b), "after_9_4": float(c)}
            for a, b, c in zip(curve_s0, curve_after_9, curve_after_9_4)
        ],
    }


def verify_prop2_susreg_dichotomy(rng: np.random.Generator) -> None:
    print("\n=== Proposition 2: Finite-N Chebyshev SUSReg Dichotomy, Collapse Scaling, Resultant ===")
    # 1. Verify exact finite-N identity: E[L_SUSReg(Z)] = C_{N,d} - (2/N) sum_i v_i^* E[(Zu)_{(i)}]
    #    at small finite N = 6, d = 4, d_m = 5 (NO N -> infinity needed!)
    n_small, d_s, dm_s = 6, 4, 5
    v_star_s = uniform_sphere_quantiles(n_small, d_s)
    c_nd = 1.0 / d_s + float(np.mean(v_star_s ** 2))
    w_small = rng.standard_normal((n_small, d_s))
    w_small /= np.linalg.norm(w_small, axis=-1, keepdims=True)
    gamma = 20.0
    x_small = np.concatenate([w_small, np.full((n_small, 1), gamma)], axis=1) / math.sqrt(1.0 + gamma * gamma)
    r1 = np.zeros((d_s, dm_s)); r1[:, :d_s] = np.eye(d_s)
    r2 = np.zeros((d_s, dm_s)); r2[:, 1:dm_s] = np.eye(d_s)
    u_mc = rng.standard_normal((d_s, 30_000))
    u_mc /= np.linalg.norm(u_mc, axis=0, keepdims=True)

    z1 = l2_normalize(x_small @ r1.T, eps=0.0)
    z2 = l2_normalize(x_small @ r2.T, eps=0.0)
    p1 = np.sort(z1 @ u_mc, axis=0)
    p2 = np.sort(z2 @ u_mc, axis=0)
    sus1 = float(np.mean((p1 - v_star_s[:, None]) ** 2))
    sus2 = float(np.mean((p2 - v_star_s[:, None]) ** 2))
    # Verify Chebyshev cross-term strictly positive on non-collapsed z1
    cheb_term = float((2.0 / n_small) * np.dot(v_star_s, np.mean(p1, axis=1)))
    assert cheb_term > 0.1
    assert abs((c_nd - cheb_term) - sus1) < 5e-3
    assert sus2 > sus1 + 0.15

    # Tall/square invariance check
    u_mc_16 = rng.standard_normal((16, 20_000))
    u_mc_16 /= np.linalg.norm(u_mc_16, axis=0, keepdims=True)
    v_star_16 = uniform_sphere_quantiles(32, 16)
    x_tall = rng.standard_normal((32, 8))
    x_tall /= np.linalg.norm(x_tall, axis=-1, keepdims=True)
    ra = project_stiefel_qr(rng.standard_normal((16, 8)))
    rb = project_stiefel_qr(rng.standard_normal((16, 8)))
    sus_a = float(np.mean((np.sort((x_tall @ ra.T) @ u_mc_16, axis=0) - v_star_16[:, None]) ** 2))
    sus_b = float(np.mean((np.sort((x_tall @ rb.T) @ u_mc_16, axis=0) - v_star_16[:, None]) ** 2))
    assert abs(sus_a - sus_b) / max(sus_a, 1e-12) < 0.02
    print(
        f"  Finite-N (N=6, d=4, d_m=5) Chebyshev dichotomy PASS: "
        f"E[L(Z1)]={sus1:.4f} == C_Nd - {cheb_term:.4f} < E[L(Z2)]={sus2:.4f}; tall invariant PASS"
    )

    # 2. Collapsed SUSReg -> 2/d and per-sample resultant identity
    for d in [4, 16, 64]:
        v_big = uniform_sphere_quantiles(4096, d)
        assert abs(d * (1.0 / d + float(np.mean(v_big ** 2))) - 2.0) < 1e-3
    z_a = np.array([1.0, 0.0, 0.0, 0.0])
    z_b = np.array([0.0, 1.0, 0.0, 0.0])
    for u_v, v_v, expected in [(z_a, z_a, 0.0), (z_a, z_b, 2.0 - math.sqrt(2.0)), (z_a, -z_a, 1.0)]:
        s_v = u_v + v_v
        mu_v = s_v / math.sqrt(float(np.dot(s_v, s_v)) + EPS * EPS)
        val = 0.5 * (float(np.sum((u_v - mu_v) ** 2)) + float(np.sum((v_v - mu_v) ** 2)))
        assert abs(val - expected) < 1e-12
    print("  Collapsed SUSReg -> 2/d and per-sample resultant identity PASS")


def verify_appendix_mub() -> None:
    print("\n=== Appendix Remark: Real MUB Orthonormality & Coherence (d=4, 16, 64, 256) ===")
    for k in [1, 2, 3, 4]:
        d = 1 << (2 * k)
        inv_sqrt_d = 1.0 / math.sqrt(float(d))
        b0, b1, b2, f_vals = build_real_mubs(k)
        bases = [b0, b1, b2]
        for b in bases:
            assert float(np.max(np.abs(b.T @ b - np.eye(d)))) < 1e-14
            assert np.array_equal(b.astype(np.float32).astype(np.float64), b)
        for a in range(3):
            for b in range(a + 1, 3):
                assert float(np.max(np.abs(np.abs(bases[a].T @ bases[b]) - inv_sqrt_d))) < 1e-14
        idx = np.arange(d, dtype=np.int64)
        expected12 = inv_sqrt_d * np.where(f_vals[idx[:, None] ^ idx[None, :]] == 0, 1.0, -1.0)
        assert float(np.max(np.abs(b1.T @ b2 - expected12))) < 1e-14
        print(f"  d={d:3d} (k={k}): orthonormal<1e-14, |(B_a^T B_b)_ij|={inv_sqrt_d:.6f}, float32==float64 PASS")


def main() -> int:
    rng = np.random.default_rng(20261202)
    verify_lemma1_isometry(rng)
    thm1_data = verify_theorem1_and_corollary1(rng)
    cumns_data = verify_prop1_cumns(rng)
    verify_prop2_susreg_dichotomy(rng)
    verify_appendix_mub()

    out_path = REPO_ROOT / "results" / "verify_theory_adversarial.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "description": "Exact Theorem 1 adversarial antipodal sharpness sweep across a = 1/9 and CumNS 9+4 spectral contraction curve.",
        "critical_a": 1.0 / 9.0,
        "critical_eta_phi05": 1.5 / 9.0,
        "critical_sigma_floor": 11.0 / 16.0,
        "theorem1": thm1_data,
        "cumns_9_4": cumns_data,
    }
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"\nExported strict RFC JSON: {out_path}")
    print("ALL V9 THEORETICAL PROPERTIES VERIFIED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
