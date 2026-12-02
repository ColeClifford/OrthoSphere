"""OrthoSphere 5-second CPU quickstart.

Demonstrates three core capabilities from the paper:
  1. Offline Wide Stiefel alignment (d < d_m, R_m R_m^T = I_d) with zero-drift hot-plugging.
  2. Backprop-free, replay-free, zero-SVD streaming via both:
       - Stateful OrthoSphere-CumNS (persistent-ridge 9-quintic + 4-cubic polar extraction), and
       - Stateless OrthoSphere-Online (local LOO delta + 1-step cubic Newton-Schulz).
  3. Direct numerical verification of Theorem 1's exact adversarial speed limit (a <= 1/9).
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from orthosphere import (
    OnlineLocalConfig,
    OrthoSphereAligner,
    OrthoSphereConfig,
    cross_modal_retrieval,
    haar_orthonormal,
    intra_modal_knn_preservation,
)


def make_demo_data(num_concepts: int = 12, shared_dim: int = 8, seed: int = 0):
    """Create 4 modalities with semantic signals + orthogonal nuisance dimensions."""
    rng = np.random.default_rng(seed)
    dims = {"vision": 24, "audio": 20, "depth": 16, "text": 16}

    # Shared semantic concept coordinates on S^{shared_dim - 1}
    pts = rng.normal(size=(num_concepts, shared_dim)).astype(np.float32)
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    for _ in range(50):
        sim = pts @ pts.T
        np.fill_diagonal(sim, -1.0)
        w = np.exp(4.0 * sim)
        np.fill_diagonal(w, 0.0)
        pts = pts - 0.15 * (w @ pts) / np.maximum(w.sum(axis=1, keepdims=True), 1e-6)
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)

    n_tr, n_te = 10, 6
    tr_labels = np.repeat(np.arange(num_concepts, dtype=np.int32), n_tr)
    te_labels = np.repeat(np.arange(num_concepts, dtype=np.int32), n_te)

    protos, train_x, test_x = {}, {}, {}
    for m, d_m in dims.items():
        q = haar_orthonormal(rng, d_m, shared_dim).astype(np.float32)
        p = pts @ q.T
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        protos[m] = p
        tr = p[tr_labels] + 0.05 * rng.normal(size=(len(tr_labels), d_m)).astype(np.float32)
        te = p[te_labels] + 0.05 * rng.normal(size=(len(te_labels), d_m)).astype(np.float32)
        train_x[m] = tr / np.linalg.norm(tr, axis=1, keepdims=True)
        test_x[m] = te / np.linalg.norm(te, axis=1, keepdims=True)
    return dims, protos, train_x, test_x, te_labels


def verify_theorem1_speed_limit(phi: float = 0.5, steps: int = 200) -> tuple[float, int]:
    """Run worst-case antipodal rank-1 delta + 1-step NS at a = 1/9 vs a = 1/9 + 0.004."""
    def _run(a_val: float) -> tuple[float, int]:
        s = 1.0
        eta = a_val * (1.0 + phi)
        for t in range(1, steps + 1):
            # Worst-case antipodal target mu_t = -R x_t shrinks singular value by (1 - 2a)
            s_tilde = s - (eta / (1.0 + phi)) * (1.0 + s)
            s = 1.5 * s_tilde - 0.5 * (s_tilde ** 3)
            if s <= 0.0:
                return s, t
        return s, -1

    s_safe, _ = _run(1.0 / 9.0)
    _, flip_step = _run(1.0 / 9.0 + 0.004)
    return s_safe, flip_step


def main() -> None:
    t0 = time.perf_counter()
    dims, protos, train_x, test_x, te_labels = make_demo_data()
    base_dims = {k: dims[k] for k in ("vision", "audio", "text")}

    # 1. Offline Wide Stiefel (d = 12 < d_m = 16..24): R_m R_m^T = I_12
    wide = OrthoSphereAligner(base_dims, sphere_dim=12, parameterization="qr", seed=0)
    wide.fit_offline(
        {k: train_x[k] for k in base_dims},
        cfg=OrthoSphereConfig(steps=180, lr=0.04, uniformity_type="susreg", uniformity_weight=0.35, seed=0),
    )
    r_av = cross_modal_retrieval(
        np.asarray(wide.project("audio", test_x["audio"])),
        te_labels,
        np.asarray(wide.project("vision", protos["vision"])),
    )["R@1"]

    # Zero-drift hot-plugging of 4th modality ("depth") onto frozen anchors
    frozen_before = {m: np.asarray(wide.project(m, test_x[m])) for m in base_dims}
    wide.add_modality("depth", dims["depth"])
    wide.fit_offline(
        train_x,
        frozen_modalities=tuple(base_dims.keys()),
        cfg=OrthoSphereConfig(steps=140, lr=0.04, uniformity_weight=0.2, seed=1),
    )
    max_drift = max(
        float(np.max(np.abs(np.asarray(wide.project(m, test_x[m])) - frozen_before[m])))
        for m in base_dims
    )
    r_dv = cross_modal_retrieval(
        np.asarray(wide.project("depth", test_x["depth"])),
        te_labels,
        np.asarray(wide.project("vision", protos["vision"])),
    )["R@1"]

    # 2a. Zero-SVD stateful streaming: OrthoSphere-CumNS (Wide d = 12)
    cumns = OrthoSphereAligner(dims, sphere_dim=12, parameterization="soft", seed=0)
    cumns.fit_online_local(
        train_x,
        cfg=OnlineLocalConfig(epochs=6, rule="cum_ns", cum_ns_period=16, cum_ns_ridge_rel=1e-3, record_every=0, seed=0),
    )
    r_cumns = cross_modal_retrieval(
        np.asarray(cumns.project("audio", test_x["audio"])),
        te_labels,
        np.asarray(cumns.project("vision", protos["vision"])),
    )["R@1"]

    # 2b. Zero-SVD stateless streaming: OrthoSphere-Online (Full Rigid d = 24, 1-step NS)
    online = OrthoSphereAligner(dims, sphere_dim=24, parameterization="soft", seed=0)
    online.fit_online_local(
        train_x,
        cfg=OnlineLocalConfig(epochs=15, rule="delta", lr=0.14, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, record_every=0, seed=0),
    )
    r_online = cross_modal_retrieval(
        np.asarray(online.project("audio", test_x["audio"])),
        te_labels,
        np.asarray(online.project("vision", protos["vision"])),
    )["R@1"]
    knn_online = intra_modal_knn_preservation(
        test_x["vision"], np.asarray(online.project("vision", test_x["vision"])), k=5
    )["knn_recall"]

    # 3. Theorem 1 exact adversarial speed limit (a <= 1/9 vs a = 1/9 + 0.004)
    s_safe, flip_step = verify_theorem1_speed_limit()

    elapsed = time.perf_counter() - t0
    print("=== OrthoSphere Quickstart ===")
    print(f"[1] Offline Wide-QR (d=12 < d_m) | audio->vision R@1={r_av:.3f} | Stiefel err={wide.orthogonality_error():.2e}")
    print(f"    + Hot-Plug 'depth' (frozen)  | depth->vision R@1={r_dv:.3f} | max anchor drift={max_drift:.1e}")
    print(f"[2a] Streaming CumNS (zero-SVD)  | audio->vision R@1={r_cumns:.3f} | Stiefel err={cumns.orthogonality_error():.2e}")
    print(f"[2b] Streaming 1-Step NS (d=24)  | audio->vision R@1={r_online:.3f} | k-NN={knn_online:.3f} | err={online.orthogonality_error():.2e}")
    print(f"[3] Theorem 1 (a <= 1/9 basin)   | s_200(1/9)={s_safe:.4f} >= 11/16=0.6875 | flip at a=1/9+0.004: step {flip_step}")
    print(f"Completed in {elapsed:.2f}s on CPU.")


if __name__ == "__main__":
    main()
