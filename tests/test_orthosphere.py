"""Comprehensive standalone unit tests for the orthosphere package."""
from __future__ import annotations

import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from orthosphere import (
    AnchorCLIPAligner,
    BaselineConfig,
    CentroBindAligner,
    GPAAligner,
    GRAMAligner,
    OnlineConceptStore,
    OnlineContrastiveStore,
    OnlineGPAStore,
    OnlineLocalConfig,
    OrthoSphereAligner,
    OrthoSphereConfig,
    OrthoSphereRes,
    OrthoSphereResConfig,
    PairwiseCLIPAligner,
    SphericalAligner,
    StreamingConfig,
    SymileAligner,
    UnconstrainedMLPAligner,
    bent_sign_diagonal,
    cayley_orthogonal,
    concept_separation_margin,
    cross_modal_retrieval,
    effective_rank,
    haar_orthonormal,
    init_modality_rotations,
    intra_modal_knn_preservation,
    is_even_power_of_two,
    l2_normalize,
    max_cross_coherence,
    mean_pairwise_cosine,
    multimodal_invariance_loss,
    newton_schulz_step,
    orthogonality_loss,
    parameter_scaling,
    polar_cum_ns,
    project_orthogonal_qr,
    real_mub_bases,
    sigreg_gaussian_loss,
    susreg_loss,
    uniform_sphere_quantiles,
    uniformity_diagnostics,
    walsh_hadamard_matrix,
    wang_isola_uniformity_loss,
)


def _make_toy_multimodal(
    num_concepts: int = 10,
    sphere_dim: int = 16,
    dims: dict[str, int] | None = None,
    samples_per_concept: int = 10,
    noise_std: float = 0.05,
    seed: int = 0,
):
    """Minimal self-contained synthetic isometric dataset for unit tests."""
    if dims is None:
        dims = {"m0": 16, "m1": 16, "m2": 8, "m3": 8}
    rng = np.random.default_rng(seed)
    shared = min(min(dims.values()), sphere_dim)
    # Well-separated semantic vectors via QR or Thomson repulsion
    if num_concepts <= shared:
        sem = haar_orthonormal(rng, shared, num_concepts).T.astype(np.float32)
    else:
        pts = rng.normal(size=(num_concepts, shared)).astype(np.float32)
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        for _ in range(60):
            sim = pts @ pts.T
            np.fill_diagonal(sim, -1.0)
            w = np.exp(4.0 * sim)
            np.fill_diagonal(w, 0.0)
            pts = pts - 0.15 * (w @ pts) / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-6)
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        sem = pts

    labels = np.repeat(np.arange(num_concepts, dtype=np.int32), samples_per_concept)
    protos = {}
    train_x = {}
    test_x = {}
    for m, dm in dims.items():
        q = haar_orthonormal(rng, dm, shared).astype(np.float32)
        p = sem @ q.T
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        protos[m] = p
        tr = p[labels] + noise_std * rng.normal(size=(len(labels), dm)).astype(np.float32)
        te = p[labels] + noise_std * rng.normal(size=(len(labels), dm)).astype(np.float32)
        train_x[m] = tr / np.linalg.norm(tr, axis=1, keepdims=True)
        test_x[m] = te / np.linalg.norm(te, axis=1, keepdims=True)
    return protos, train_x, test_x, labels


# --- 1. Loss & Quantile Tests ---

def test_exact_uniform_sphere_quantiles():
    # d=2 (S^1): arcsine law v_i = -cos(pi * q_i)
    n = 32
    q = (np.arange(n) + 0.5) / n
    v2 = np.asarray(uniform_sphere_quantiles(n, 2))
    np.testing.assert_allclose(v2, -np.cos(np.pi * q), atol=1e-5)

    # d=3 (S^2): Archimedes hat-box theorem -> Unif(-1, 1)
    v3 = np.asarray(uniform_sphere_quantiles(n, 3))
    np.testing.assert_allclose(v3, 2.0 * q - 1.0, atol=1e-6)

    # d=16: exact symmetry and variance -> 1/16
    v16 = np.asarray(uniform_sphere_quantiles(256, 16))
    np.testing.assert_allclose(v16 + v16[::-1], 0.0, atol=1e-6)
    assert abs(float(np.mean(v16 ** 2)) - 1.0 / 16.0) < 1e-3


def test_uniformity_losses_distinguish_uniform_from_collapsed():
    key = jax.random.PRNGKey(42)
    z_unif = l2_normalize(jax.random.normal(key, (128, 16)))
    z_coll = jnp.broadcast_to(z_unif[0:1], (128, 16))

    k1 = jax.random.PRNGKey(1)
    sus_u = float(susreg_loss(z_unif, k1, num_slices=128))
    sus_c = float(susreg_loss(z_coll, k1, num_slices=128))
    assert sus_u < 0.01
    # Theoretical E[SUSReg(collapsed)] = 2/d = 0.125
    assert 0.09 < sus_c < 0.16

    wi_u = float(wang_isola_uniformity_loss(z_unif))
    wi_c = float(wang_isola_uniformity_loss(z_coll))
    assert wi_u < wi_c - 2.0

    sig_u = float(sigreg_gaussian_loss(z_unif, k1, num_slices=128))
    sig_c = float(sigreg_gaussian_loss(z_coll, k1, num_slices=128))
    assert sig_u < 0.05
    assert sig_c > 0.25

    assert float(effective_rank(z_unif)) > 12.0
    assert float(effective_rank(z_coll)) < 1.05


def test_multimodal_invariance_exact_edge_cases():
    e0 = jnp.array([[1.0, 0.0, 0.0, 0.0]])
    e1 = jnp.array([[0.0, 1.0, 0.0, 0.0]])
    neg_e0 = jnp.array([[-1.0, 0.0, 0.0, 0.0]])

    # Identical -> 0
    assert float(multimodal_invariance_loss({"a": e0, "b": e0})) < 1e-10
    # Orthogonal -> 2 - sqrt(2)
    assert abs(float(multimodal_invariance_loss({"a": e0, "b": e1})) - (2.0 - np.sqrt(2.0))) < 1e-5
    # Antipodal -> finite 1.0, no NaN
    anti = float(multimodal_invariance_loss({"a": e0, "b": neg_e0}))
    assert np.isfinite(anti) and abs(anti - 1.0) < 1e-4

    # Single active modality sample contributes 0
    mask = {"a": jnp.array([1.0, 1.0]), "b": jnp.array([0.0, 1.0])}
    val = float(
        multimodal_invariance_loss(
            {"a": jnp.vstack([e0, e0]), "b": jnp.vstack([e1, e0])},
            active_mask=mask,
        )
    )
    assert val < 1e-10


def test_stiefel_retractions_and_newton_schulz():
    key = jax.random.PRNGKey(7)
    raw = jax.random.normal(key, (16, 8))
    q = project_orthogonal_qr(raw)
    assert float(orthogonality_loss([q])) < 1e-10

    skew = jax.random.normal(key, (16, 16))
    c = cayley_orthogonal(skew, out_cols=8)
    assert float(orthogonality_loss([c])) < 1e-10

    # 1-step Newton-Schulz quadratic contraction for tall, square, and wide matrices
    for shape in ((16, 8), (12, 12), (8, 16)):
        rng = np.random.default_rng(shape[0] * 10 + shape[1])
        u, _, vt = np.linalg.svd(rng.normal(size=shape), full_matrices=False)
        k = min(shape)
        sig0 = np.linspace(0.7, 1.35, k)
        w = jnp.asarray((u * sig0[None, :]) @ vt, dtype=jnp.float32)
        for _ in range(6):
            w = newton_schulz_step(w, beta=0.5)
        s_final = np.linalg.svd(np.asarray(w), compute_uv=False)
        np.testing.assert_allclose(s_final, np.ones(k), atol=1e-5)


# --- 2. MUB Initialization Tests ---

@pytest.mark.parametrize("d", [4, 16, 64, 256])
def test_real_mub_welch_optimality(d: int):
    assert is_even_power_of_two(d)
    bases = real_mub_bases(d)
    assert len(bases) == 3
    expected_coh = 1.0 / np.sqrt(float(d))
    for b in bases:
        np.testing.assert_allclose(b.T @ b, np.eye(d), atol=1e-12)
    for i in range(3):
        for j in range(i + 1, 3):
            cross = np.abs(bases[i].T @ bases[j])
            np.testing.assert_allclose(cross, expected_coh, atol=1e-12)


def test_init_modality_rotations_mub_and_haar_fallback():
    dims = {"m0": 16, "m1": 16, "m2": 8, "m3": 8}
    rots = init_modality_rotations(dims, sphere_dim=16, mode="mub")
    assert abs(max_cross_coherence(rots) - 0.25) < 1e-6
    # m2 and m3 share B_2 disjoint columns -> exact orthogonal
    np.testing.assert_allclose(rots["m2"].T @ rots["m3"], 0.0, atol=1e-6)

    # Non-even-power-of-two falls back cleanly to Haar-QR orthonormal
    rots_32 = init_modality_rotations({"a": 16, "b": 16, "c": 8}, sphere_dim=32, mode="mub", seed=3)
    for m, r in rots_32.items():
        np.testing.assert_allclose(r.T @ r, np.eye(r.shape[1]), atol=1e-5)


# --- 3. SphericalAligner (Offline, Online, Hot-Plug) & OrthoSphereRes Tests ---

@pytest.mark.parametrize("param_mode", ["soft", "qr", "cayley"])
def test_spherical_aligner_offline_and_hot_plug(param_mode: str):
    all_dims = {"m0": 16, "m1": 16, "m2": 8, "m3": 8, "m4": 8}
    base_dims = {k: all_dims[k] for k in ("m0", "m1", "m2", "m3")}
    protos, train_x, test_x, labels = _make_toy_multimodal(dims=all_dims, seed=1)

    aligner = SphericalAligner(base_dims, sphere_dim=16, parameterization=param_mode, seed=1)
    aligner.fit_offline(
        {m: train_x[m] for m in base_dims},
        cfg=OrthoSphereConfig(steps=250, lr=0.04, uniformity_type="susreg", uniformity_weight=0.4, seed=1),
    )
    r = cross_modal_retrieval(
        np.asarray(aligner.project("m0", test_x["m0"])),
        labels,
        np.asarray(aligner.project("m2", protos["m2"])),
    )
    assert r["R@1"] >= 0.95
    if param_mode in ("qr", "cayley"):
        assert aligner.orthogonality_error() < 1e-8
        geom = intra_modal_knn_preservation(test_x["m0"], np.asarray(aligner.project("m0", test_x["m0"])))
        assert geom["knn_recall"] > 0.999
        assert geom["max_cosine_distortion"] < 1e-5

    # Hot-plug 5th modality with exact 0.0 backward drift
    frozen_before = {m: np.asarray(aligner.raw_params[m]).copy() for m in base_dims}
    aligner.add_modality("m4", 8)
    aligner.fit_offline(
        train_x,
        frozen_modalities=tuple(base_dims.keys()),
        cfg=OrthoSphereConfig(steps=200, lr=0.04, uniformity_weight=0.2, seed=2),
    )
    drift = max(float(np.max(np.abs(np.asarray(aligner.raw_params[m]) - frozen_before[m]))) for m in base_dims)
    assert drift == 0.0
    r5 = cross_modal_retrieval(
        np.asarray(aligner.project("m4", test_x["m4"])),
        labels,
        np.asarray(aligner.project("m0", protos["m0"])),
    )
    assert r5["R@1"] >= 0.95


@pytest.mark.parametrize("rule", ["delta", "procrustes"])
def test_spherical_aligner_online_local(rule: str):
    dims = {"m0": 16, "m1": 16, "m2": 8, "m3": 8}
    protos, train_x, test_x, labels = _make_toy_multimodal(dims=dims, seed=2)
    aligner = SphericalAligner(dims, sphere_dim=16, parameterization="soft", seed=2)
    aligner.fit_online_local(
        train_x,
        cfg=OnlineLocalConfig(epochs=30, lr=0.12, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, rule=rule, seed=2),
    )
    r = cross_modal_retrieval(
        np.asarray(aligner.project("m2", test_x["m2"])),
        labels,
        np.asarray(aligner.project("m1", protos["m1"])),
    )
    assert r["R@1"] >= 0.95
    assert aligner.orthogonality_error() < 1e-3


def test_orthosphere_res_handles_nonlinear_warp_and_zero_drift_hotplug():
    dims = {"m0": 16, "m1": 16, "m2": 16}
    protos, train_x, test_x, labels = _make_toy_multimodal(dims=dims, seed=3)
    # Apply smooth nonlinear warp to m1
    rng = np.random.default_rng(99)
    w_warp = rng.normal(scale=0.5, size=(16, 16)).astype(np.float32)
    def warp(x):
        y = x + 0.6 * np.tanh(x @ w_warp)
        return y / np.linalg.norm(y, axis=1, keepdims=True)

    train_w = {"m0": train_x["m0"], "m1": warp(train_x["m1"]), "m2": train_x["m2"]}
    test_w = {"m0": test_x["m0"], "m1": warp(test_x["m1"]), "m2": test_x["m2"]}
    proto_w = {"m0": protos["m0"], "m1": warp(protos["m1"]), "m2": protos["m2"]}

    model = OrthoSphereRes({"m0": 16, "m1": 16}, sphere_dim=16, max_alpha=0.6, seed=3)
    model.fit_offline(
        {"m0": train_w["m0"], "m1": train_w["m1"]},
        cfg=OrthoSphereResConfig(steps=300, lr=0.03, res_reg=0.02, seed=3),
    )
    r = cross_modal_retrieval(
        np.asarray(model.project("m1", test_w["m1"])),
        labels,
        np.asarray(model.project("m0", proto_w["m0"])),
    )
    assert r["R@1"] >= 0.95
    assert model.orthogonality_error() < 1e-8

    # Zero-drift hot-plug of m2
    p0_before = {k: np.asarray(v).copy() for k, v in model.params["m0"].items()}
    model.add_modality("m2", 16)
    model.fit_offline(train_w, frozen_modalities=("m0", "m1"), cfg=OrthoSphereResConfig(steps=200, lr=0.03, seed=4))
    for k, v in p0_before.items():
        assert float(np.max(np.abs(np.asarray(model.params["m0"][k]) - v))) == 0.0


# --- 4. Competing Baselines Tests ---

def test_all_baselines_fit_and_retrieve():
    dims = {"m0": 16, "m1": 16, "m2": 8, "m3": 8}
    protos, train_x, test_x, labels = _make_toy_multimodal(dims=dims, seed=4)
    cfg = BaselineConfig(steps=220, lr=0.03, batch_size=64, seed=4)

    # Pairwise CLIP (pairwise-head & shared-head)
    clip_pw = PairwiseCLIPAligner(dims, sphere_dim=16, shared_head=False, seed=4)
    clip_pw.fit(train_x, cfg=cfg)
    assert clip_pw.parameter_count() == 3 * (16 * 16 + 16 * 16 + 16 * 8 + 16 * 8) + 1
    r_pw = cross_modal_retrieval(
        np.asarray(clip_pw.project_pair("m0", "m2", test_x["m0"])),
        labels,
        np.asarray(clip_pw.project_pair("m2", "m0", protos["m2"])),
    )
    assert r_pw["R@1"] >= 0.90

    clip_sh = PairwiseCLIPAligner(dims, sphere_dim=16, shared_head=True, seed=4)
    clip_sh.fit(train_x, cfg=cfg)
    r_sh = cross_modal_retrieval(
        np.asarray(clip_sh.project("m0", test_x["m0"])),
        labels,
        np.asarray(clip_sh.project("m2", protos["m2"])),
    )
    assert r_sh["R@1"] >= 0.90

    # Anchor CLIP
    anchor = AnchorCLIPAligner(dims, sphere_dim=16, anchor_modality="m0", seed=4)
    anchor.fit(train_x, cfg=cfg)
    r_an = cross_modal_retrieval(
        np.asarray(anchor.project("m2", test_x["m2"])),
        labels,
        np.asarray(anchor.project("m1", protos["m1"])),
    )
    assert r_an["R@1"] >= 0.90

    # Symile
    sym = SymileAligner(dims, sphere_dim=16, seed=4)
    sym.fit(train_x, cfg=cfg)
    r_sym = cross_modal_retrieval(
        np.asarray(sym.project("m0", test_x["m0"])),
        labels,
        np.asarray(sym.project("m1", protos["m1"])),
    )
    assert r_sym["R@1"] >= 0.80

    # GRAM (verify native M-way Gram volume retrieval; pure det(G) is sign-flip invariant)
    gram = GRAMAligner(dims, sphere_dim=16, seed=4)
    gram.fit(train_x, cfg=cfg)
    z0_te = np.asarray(gram.project("m0", test_x["m0"]))
    z_pr = [np.asarray(gram.project(m, protos[m])) for m in ("m1", "m2", "m3")]
    vols = np.zeros((len(z0_te), len(protos["m0"])))
    for i in range(len(z0_te)):
        for c in range(len(protos["m0"])):
            mat = np.stack([z0_te[i], z_pr[0][c], z_pr[1][c], z_pr[2][c]], axis=0)
            vols[i, c] = np.sqrt(max(float(np.linalg.det(mat @ mat.T + 1e-5 * np.eye(4))), 0.0))
    assert float(np.mean(np.argmin(vols, axis=1) == labels)) >= 0.90

    # CentroBind (anchor-free dynamic hyperspherical centroid InfoNCE)
    cb = CentroBindAligner(dims, sphere_dim=16, seed=4)
    cb.fit(train_x, cfg=cfg)
    r_cb = cross_modal_retrieval(
        np.asarray(cb.project("m0", test_x["m0"])),
        labels,
        np.asarray(cb.project("m2", protos["m2"])),
    )
    assert r_cb["R@1"] >= 0.90

    # GPA (exact offline SVD)
    gpa = GPAAligner(dims, sphere_dim=16, seed=4)
    gpa.fit(train_x, max_iters=30)
    assert gpa.orthogonality_error() < 1e-8
    r_gpa = cross_modal_retrieval(
        np.asarray(gpa.project("m0", test_x["m0"])),
        labels,
        np.asarray(gpa.project("m2", protos["m2"])),
    )
    assert r_gpa["R@1"] >= 0.95

    # Unconstrained MLP
    mlp = UnconstrainedMLPAligner(dims, sphere_dim=16, seed=4)
    mlp.fit(train_x, cfg=cfg)
    r_mlp = cross_modal_retrieval(
        np.asarray(mlp.project("m0", test_x["m0"])),
        labels,
        np.asarray(mlp.project("m2", protos["m2"])),
    )
    assert r_mlp["R@1"] >= 0.90


# --- 5. Online Streaming Concept Store Tests ---

def test_streaming_concept_store_and_hygiene_toggles():
    dims = {"m0": 16, "m1": 16, "m2": 8}
    protos, train_x, test_x, labels = _make_toy_multimodal(num_concepts=6, dims=dims, seed=5)
    # Add positive-orthant cone bias to m1
    bias_m1 = np.ones((16,), dtype=np.float32) * 3.0
    train_biased = {"m0": train_x["m0"], "m1": train_x["m1"] + bias_m1, "m2": train_x["m2"]}
    test_biased = {"m0": test_x["m0"], "m1": test_x["m1"] + bias_m1, "m2": test_x["m2"]}
    proto_biased = {"m0": protos["m0"], "m1": protos["m1"] + bias_m1, "m2": protos["m2"]}

    cfg = StreamingConfig(
        sphere_dim=16,
        num_prototypes=16,
        vigilance=0.78,
        align_lr=0.14,
        consolidation_ticks=60.0,
        use_ortho=True,
        use_centering=True,
        use_coloc_gating=True,
        use_novelty_consolidation=True,
        seed=5,
    )
    store = OnlineConceptStore(dims, cfg=cfg)
    rng = np.random.default_rng(5)
    for _ in range(12):
        for idx in rng.permutation(len(labels)):
            obs = {m: train_biased[m][idx] for m in dims}
            store.step(obs, background_mean={"m1": bias_m1})

    assert store.orthogonality_error() < 1e-3
    r = cross_modal_retrieval(
        store.project("m1", test_biased["m1"], background_mean={"m1": bias_m1}),
        labels,
        store.project("m0", proto_biased["m0"]),
    )
    assert r["R@1"] >= 0.90

    # Verify saturated dictionary + prev_new stops synaptic churn
    cfg_sat = StreamingConfig(
        sphere_dim=16,
        num_prototypes=2,
        vigilance=0.95,
        consolidation_ticks=5.0,
        use_novelty_consolidation=True,
        consolidation_mode="prev_new",
        seed=5,
    )
    sat_store = OnlineConceptStore(dims, cfg=cfg_sat)
    for idx in range(len(labels)):
        sat_store.step({m: train_x[m][idx] for m in dims})
    # After saturation and unmatched ticks, prev_new stays 0 -> zero update on next unmatched tick
    sat_store.occupied[:] = True
    sat_store.experience[:] = 1.0
    sat_store.prototypes[:] = 0.0
    sat_store.prototypes[:, 0] = 1.0
    sat_store.prev_new = 0.0
    out = sat_store.step({m: train_x[m][0] for m in dims})
    assert out["tick_l1"] == 0.0

    # Smoke-test OnlineGPAStore and OnlineContrastiveStore
    ogpa = OnlineGPAStore(dims, sphere_dim=16, seed=5)
    ocon = OnlineContrastiveStore(dims, sphere_dim=16, seed=5)
    for idx in range(40):
        obs = {m: train_x[m][idx] for m in dims}
        ogpa.step(obs)
        ocon.step(obs)
    assert ogpa.orthogonality_error() < 1e-6
    assert ocon.total_l1_updates > 0.0


def test_parameter_scaling_and_zero_forbidden_references():
    sc = parameter_scaling({f"m{i}": 16 for i in range(8)}, sphere_dim=16)
    assert sc["orthosphere_params"] == 8 * 256
    assert sc["pairwise_clip_params"] == 7 * 8 * 256
    assert sc["savings_factor"] == 7.0

    # Ensure zero leaked private repository strings across src/
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src" / "orthosphere"
    forbidden = "dar" + "win"
    for py_file in src_root.glob("*.py"):
        text = py_file.read_text(encoding="utf-8").lower()
        assert forbidden not in text, f"Forbidden string found in {py_file.name}"


def test_wide_stiefel_qr_and_zero_svd_cum_ns():
    # Wide Stiefel (d=8 < d_m=16): exact row-orthonormality R R^T = I_d
    dims = {"m0": 16, "m1": 16, "m2": 12}
    protos, train_x, test_x, labels = _make_toy_multimodal(num_concepts=8, sphere_dim=8, dims=dims, seed=11)

    wide = OrthoSphereAligner(dims, sphere_dim=8, parameterization="qr", seed=11)
    wide.fit_offline(
        train_x,
        cfg=OrthoSphereConfig(steps=220, lr=0.04, uniformity_type="susreg", uniformity_weight=0.35, seed=11),
    )
    assert wide.orthogonality_error() < 1e-8
    r_wide = cross_modal_retrieval(
        np.asarray(wide.project("m0", test_x["m0"])),
        labels,
        np.asarray(wide.project("m2", protos["m2"])),
    )
    assert r_wide["R@1"] >= 0.90

    # Zero-SVD persistent-ridge polar_cum_ns on tall, square, and wide shapes
    key = jax.random.PRNGKey(19)
    for shape in ((16, 8), (12, 12), (8, 16)):
        key, sub = jax.random.split(key)
        c_mat = jax.random.normal(sub, shape, dtype=jnp.float32)
        anchor = project_orthogonal_qr(c_mat)
        p_mat = polar_cum_ns(c_mat, anchor=anchor, ridge_rel=1e-3)
        assert float(orthogonality_loss([p_mat])) < 1e-6

    # Zero-SVD CumNS streaming on wide Stiefel (d=8 < d_m=16)
    cumns = OrthoSphereAligner(dims, sphere_dim=8, parameterization="soft", seed=12)
    cumns.fit_online_local(
        train_x,
        cfg=OnlineLocalConfig(epochs=6, rule="cum_ns", cum_ns_period=16, cum_ns_ridge_rel=1e-3, seed=12),
    )
    assert cumns.orthogonality_error() < 1e-6
    r_cumns = cross_modal_retrieval(
        np.asarray(cumns.project("m0", test_x["m0"])),
        labels,
        np.asarray(cumns.project("m1", protos["m1"])),
    )
    assert r_cumns["R@1"] >= 0.90

