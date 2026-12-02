#!/usr/bin/env python3
"""Unified 5-seed public multimodal benchmark evaluation harness for OrthoSphere.

Evaluates cached frozen foundation-model embeddings (.npz) from:
  - Suite A: Flickr8k-Audio (M=3: image [DINOv2-S 384D], audio [Whisper-B 512D], text [BGE-S 384D])
  - Suite B: ModelNet40-4Mod (M=4: rgb [DINOv2-S 384D], depth [ResNet34 512D],
                              pointcloud [Uni3D-Ti 192D], text [BGE-S 384D])

Compares 13 methods on identical cached frozen embeddings across 5 random seeds:
  - OrthoSphere-QR, OrthoSphere-Cayley, OrthoSphere-Res, OrthoSphere-Online (zero-backprop 1-step NS)
  - Pairwise-CLIP (O(M^2) heads), Pairwise-CLIP-Shared (O(M) heads, O(M^2) loss),
    Anchor-CLIP-Image (ImageBind-style), Anchor-CLIP-Text (LanguageBind-style),
    CentroBind (dynamic centroid InfoNCE), Symile, GRAM, GPA (Gower 1975), Unconstrained-MLP

Experiments per suite:
  1. full_alignment       : Direct cross-modal retrieval / 40-way zero-shot classification +
                            intra-modal geometry preservation (k-NN@10, Spearman rho) +
                            uniformity (SUSReg W2^2, Wang-Isola, effective rank) + params/time.
  2. indirect_bridge      : Unseen indirect modality pair with ZERO direct co-occurrence in train.
  3. hot_plug             : Freeze modalities 1..M, hot-plug (M+1)-th modality; measure backward drift
                            on existing modalities (exact 0.0 for OrthoSphere) vs fine-tuned baselines.
  4. continual_streaming  : (Class-labeled suites) 40-class online zero-backprop continual
                            class-incremental streaming (8 tasks x 5 classes, zero replay buffer).

GPU safety: forces strict CPU isolation when GPU is busy via gpu_guard before importing JAX.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Enforce GPU safety BEFORE importing jax
THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from gpu_guard import configure_device, query_gpu_status  # noqa: E402
from metrics import (  # noqa: E402
    aggregate_seed_dicts,
    class_retrieval_metrics,
    class_zeroshot_metrics,
    instance_retrieval_metrics,
    intra_modal_geometry_preservation,
    l2_normalize_np,
    orthogonality_error,
    uniformity_and_rank_diagnostics,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 5-seed OrthoSphere public multimodal benchmarks")
    p.add_argument("--cache", type=str, default="", help="Path to cached .npz embeddings")
    p.add_argument("--out", type=str, required=True, help="Output JSON path")
    p.add_argument("--merge", type=str, nargs="*", default=None, help="Merge per-seed JSONs into one 5-seed JSON")
    p.add_argument("--orthosphere-src", type=str, default="/data/orthosphere/code/src")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--sphere-dim", type=int, default=512)
    p.add_argument("--steps", type=int, default=300, help="Adam steps for offline methods")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--online-epochs", type=int, default=6, help="Streaming epochs for OrthoSphere-Online")
    p.add_argument("--cpu-threads", type=int, default=16)
    p.add_argument("--workers", type=int, default=1, help="Parallel seed workers (e.g. 5 on 32-core host)")
    p.add_argument("--skip-qr", action="store_true", help="Skip slow CPU-LAPACK QR VJP (keep Cayley)")
    p.add_argument("--allow-gpu", action="store_true")
    p.add_argument("--use-jax-gpu", action="store_true", help="Run JAX + online NS on verified-idle GPU")
    p.add_argument("--stream-max-per-class", type=int, default=60, help="Max streaming ticks per class in Exp 4")
    p.add_argument(
        "--experiments",
        type=str,
        nargs="+",
        default=["full_alignment", "indirect_bridge", "hot_plug", "continual_streaming"],
    )
    return p.parse_args()


def _load_suite(cache_path: str) -> Dict[str, Any]:
    import numpy as np

    z = np.load(cache_path, allow_pickle=False)
    meta = json.loads(str(z["metadata_json"]))
    mods: List[str] = list(meta["modalities"])
    train_raw = {m: z[f"train_{m}"].astype(np.float32) for m in mods}
    test_raw = {m: z[f"test_{m}"].astype(np.float32) for m in mods}
    train_labels = z["train_labels"].astype(np.int64)
    test_labels = z["test_labels"].astype(np.int64)
    class_text_proto = z["class_text_prototypes"].astype(np.float32) if "class_text_prototypes" in z else None

    # Standard train-only centering (zero test leakage) applied identically to all offline methods
    # so ReLU-like backbones (e.g., ResNet-34 depth) do not suffer positive-orthant DC cone bias.
    means = {m: train_raw[m].mean(axis=0, keepdims=True) for m in mods}
    train_c = {m: l2_normalize_np(train_raw[m] - means[m]).astype(np.float32) for m in mods}
    test_c = {m: l2_normalize_np(test_raw[m] - means[m]).astype(np.float32) for m in mods}
    class_text_proto_c = (
        l2_normalize_np(class_text_proto - means["text"]).astype(np.float32)
        if class_text_proto is not None and "text" in means
        else None
    )

    return {
        "meta": meta,
        "modalities": mods,
        "dims": {m: int(train_raw[m].shape[1]) for m in mods},
        "train_raw": train_raw,
        "test_raw": test_raw,
        "train_c": train_c,
        "test_c": test_c,
        "train_labels": train_labels,
        "test_labels": test_labels,
        "class_text_proto_raw": class_text_proto,
        "class_text_proto_c": class_text_proto_c,
    }


def _model_ortho_err(model: Any, modalities: Sequence[str]) -> float:
    import numpy as np

    if hasattr(model, "orthogonality_error"):
        try:
            return float(model.orthogonality_error(modalities))
        except TypeError:
            return float(model.orthogonality_error())
    if hasattr(model, "weights"):
        errs = []
        for m in modalities:
            if m in model.weights:
                errs.append(orthogonality_error(np.asarray(model.weights[m])))
        if errs:
            return float(np.mean(errs))
        # Pairwise-head dict keys (src, dst)
        errs = [orthogonality_error(np.asarray(w)) for w in model.weights.values()]
        return float(np.mean(errs)) if errs else float("nan")
    return float("nan")


def _evaluate_projected(
    suite: Dict[str, Any],
    model: Any,
    test_inputs: Mapping[str, Any],
    modalities: Sequence[str],
    seed: int,
    pairwise_head_model: bool = False,
    use_abs_sim: bool = False,
) -> Dict[str, float]:
    """Compute retrieval, zero-shot classification, intra-modal geometry, and uniformity."""
    import numpy as np

    task_type = suite["meta"]["task_type"]
    z_test = {m: np.asarray(model.project(m, test_inputs[m]), dtype=np.float32) for m in modalities}

    out: Dict[str, float] = {}
    r1_list, r5_list, r10_list = [], [], []

    # 1. Cross-modal retrieval over all directed pairs (excluding text on class-level ModelNet40)
    inst_mods = [m for m in modalities if not (task_type == "4mod_retrieval_and_classification" and m == "text")]
    for src in inst_mods:
        for dst in inst_mods:
            if src == dst:
                continue
            if pairwise_head_model:
                zq = np.asarray(model.project_pair(src, dst, test_inputs[src]), dtype=np.float32)
                zg = np.asarray(model.project_pair(dst, src, test_inputs[dst]), dtype=np.float32)
            else:
                zq, zg = z_test[src], z_test[dst]
            m_res = instance_retrieval_metrics(zq, zg, ks=(1, 5, 10), use_abs_sim=use_abs_sim)
            out[f"{src}->{dst}_R@1"] = m_res["R@1"]
            out[f"{src}->{dst}_R@5"] = m_res["R@5"]
            out[f"{src}->{dst}_R@10"] = m_res["R@10"]
            out[f"{src}->{dst}_MedR"] = m_res["MedR"]
            r1_list.append(m_res["R@1"])
            r5_list.append(m_res["R@5"])
            r10_list.append(m_res["R@10"])

    if r1_list:
        out["mean_R@1"] = float(np.mean(r1_list))
        out["mean_R@5"] = float(np.mean(r5_list))
        out["mean_R@10"] = float(np.mean(r10_list))

    # 2. Zero-shot 40-way classification against class text prototypes (ModelNet40)
    if task_type == "4mod_retrieval_and_classification" and "text" in modalities and suite["class_text_proto_c"] is not None:
        proto_in = suite["class_text_proto_c"]
        labels = suite["test_labels"]
        top1_list, top5_list = [], []
        for src in inst_mods:
            if pairwise_head_model:
                zq = np.asarray(model.project_pair(src, "text", test_inputs[src]), dtype=np.float32)
                zp = np.asarray(model.project_pair("text", src, proto_in), dtype=np.float32)
            else:
                zq = z_test[src]
                zp = np.asarray(model.project("text", proto_in), dtype=np.float32)
            cls_res = class_zeroshot_metrics(zq, labels, zp, ks=(1, 5), use_abs_sim=use_abs_sim)
            out[f"{src}->text_Top@1"] = cls_res["Top@1"]
            out[f"{src}->text_Top@5"] = cls_res["Top@5"]
            top1_list.append(cls_res["Top@1"])
            top5_list.append(cls_res["Top@5"])
        out["mean_zs_Top@1"] = float(np.mean(top1_list))
        out["mean_zs_Top@5"] = float(np.mean(top5_list))

        # Class-level cross-modal R@1 among sensory modalities
        cls_r1_list = []
        for src in inst_mods:
            for dst in inst_mods:
                if src == dst:
                    continue
                zq = np.asarray(model.project_pair(src, dst, test_inputs[src]), dtype=np.float32) if pairwise_head_model else z_test[src]
                zg = np.asarray(model.project_pair(dst, src, test_inputs[dst]), dtype=np.float32) if pairwise_head_model else z_test[dst]
                cr = class_retrieval_metrics(zq, labels, zg, labels, ks=(1, 5))
                out[f"{src}->{dst}_clsR@1"] = cr["R@1"]
                cls_r1_list.append(cr["R@1"])
        out["mean_cls_R@1"] = float(np.mean(cls_r1_list))

    # 3. Intra-modal geometry preservation (k-NN@10 recall & pairwise-cosine Spearman rho)
    knn_list, rho_list, mae_list = [], [], []
    for m in inst_mods:
        geo = intra_modal_geometry_preservation(test_inputs[m], z_test[m], k=10, max_pairs=600, seed=seed)
        out[f"intra_{m}_knn10"] = geo["knn10_recall"]
        out[f"intra_{m}_spearman"] = geo["spearman_rho"]
        out[f"intra_{m}_mae_cos"] = geo["mae_cos_distortion"]
        knn_list.append(geo["knn10_recall"])
        rho_list.append(geo["spearman_rho"])
        mae_list.append(geo["mae_cos_distortion"])
    out["mean_intra_knn10"] = float(np.mean(knn_list))
    out["mean_intra_spearman"] = float(np.mean(rho_list))
    out["mean_intra_mae_cos"] = float(np.mean(mae_list))

    # 4. Uniformity & rank on shared centroid across active modalities
    centroid = l2_normalize_np(sum(z_test[m] for m in inst_mods))
    unif = uniformity_and_rank_diagnostics(centroid, n_slices=128, seed=seed)
    out.update(unif)
    out["ortho_err"] = _model_ortho_err(model, modalities)
    out["n_params"] = float(model.parameter_count())
    return out


def _fit_online_local_gpu(
    model: Any,
    train_data: Mapping[str, Any],
    active_mask: Optional[Mapping[str, Any]],
    frozen_modalities: Sequence[str],
    epochs: int,
    lr: float,
    ortho_lr: float,
    delta_floor: float,
    seed: int,
) -> None:
    """Exact rank-1 LOO delta + 1-step cubic NS compiled with jax.lax.scan on GPU."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from orthosphere.loss import EPS

    present = tuple(m for m in model.modalities if m in train_data)
    frozen = set(frozen_modalities)
    x_gpu = {m: jnp.asarray(train_data[m], dtype=jnp.float32) for m in present}
    n_total = int(x_gpu[present[0]].shape[0])
    if active_mask is None:
        m_gpu = {m: jnp.ones((n_total,), dtype=jnp.float32) for m in present}
    else:
        m_gpu = {
            m: jnp.asarray(active_mask[m], dtype=jnp.float32) if m in active_mask else jnp.ones((n_total,), dtype=jnp.float32)
            for m in present
        }
    init_rots = {m: jnp.asarray(model.rotation_matrix(m), dtype=jnp.float32) for m in present}
    rng = np.random.default_rng(seed)
    idx_all = jnp.asarray(np.concatenate([rng.permutation(n_total) for _ in range(epochs)]).astype(np.int32))

    @jax.jit
    def run_scan(rots_init, xs, ms, order):
        def body(rots, idx):
            a = {m: ms[m][idx] for m in present}
            cnt = sum(a.values())
            has_two = (cnt >= 1.5).astype(jnp.float32)
            ys = {m: rots[m] @ xs[m][idx] for m in present}
            zs = {m: ys[m] / jnp.sqrt(jnp.dot(ys[m], ys[m]) + EPS * EPS) for m in present}
            z_sum = sum(a[m] * zs[m] for m in present)
            new_rots = {}
            for m in present:
                if m in frozen:
                    new_rots[m] = rots[m]
                    continue
                loo = z_sum - a[m] * zs[m]
                loo_n = jnp.sqrt(jnp.dot(loo, loo) + EPS * EPS)
                active_m = has_two * (a[m] > 0.5).astype(jnp.float32) * (loo_n > 1e-6).astype(jnp.float32)
                target = loo / loo_n
                xm = xs[m][idx]
                denom = jnp.dot(xm, xm) + delta_floor
                r_cand = rots[m] + (lr / denom) * jnp.outer(target - ys[m], xm)
                r_cand = r_cand + ortho_lr * (r_cand - r_cand @ (r_cand.T @ r_cand))
                new_rots[m] = jnp.where(active_m > 0.5, r_cand, rots[m])
            return new_rots, None

        final_rots, _ = jax.lax.scan(body, rots_init, order)
        return final_rots

    out_rots = run_scan(init_rots, x_gpu, m_gpu, idx_all)
    jax.block_until_ready(out_rots)
    for m in present:
        if m not in frozen:
            model.raw_params[m] = out_rots[m]


def _fit_gpa_safe(
    model: Any,
    train_data: Mapping[str, Any],
    active_mask: Optional[Mapping[str, Any]] = None,
    frozen_modalities: Sequence[str] = (),
    max_iters: int = 25,
    tol: float = 1e-4,
) -> None:
    """Run GPAAligner.fit with a gesvd fallback when rank-deficient matrices trigger dgesdd LinAlgError."""
    import numpy as np
    from scipy.linalg import svd as scipy_svd

    try:
        model.fit(train_data, active_mask=active_mask, frozen_modalities=frozen_modalities, max_iters=max_iters, tol=tol)
    except np.linalg.LinAlgError:
        orig_svd = np.linalg.svd

        def _robust_svd(a, full_matrices=True, compute_uv=True, hermitian=False):
            try:
                return orig_svd(a, full_matrices=full_matrices, compute_uv=compute_uv, hermitian=hermitian)
            except np.linalg.LinAlgError:
                return scipy_svd(a, full_matrices=full_matrices, compute_uv=compute_uv, lapack_driver="gesvd")

        np.linalg.svd = _robust_svd  # type: ignore[assignment]
        try:
            model.fit(train_data, active_mask=active_mask, frozen_modalities=frozen_modalities, max_iters=max_iters, tol=tol)
        finally:
            np.linalg.svd = orig_svd  # type: ignore[assignment]


def _build_and_fit(
    method: str,
    modality_dims: Mapping[str, int],
    train_data: Mapping[str, Any],
    active_mask: Optional[Mapping[str, Any]],
    sphere_dim: int,
    steps: int,
    batch_size: int,
    online_epochs: int,
    seed: int,
    anchor_image_name: str,
    anchor_text_name: str,
    use_jax_gpu: bool = False,
) -> Tuple[Any, float, bool]:
    """Instantiate and train one method cleanly; returns (model, train_wall_sec, is_pairwise_head)."""
    from orthosphere import (
        AnchorCLIPAligner,
        BaselineConfig,
        CentroBindAligner,
        GPAAligner,
        GRAMAligner,
        OnlineLocalConfig,
        OrthoSphereConfig,
        OrthoSphereRes,
        OrthoSphereResConfig,
        PairwiseCLIPAligner,
        SphericalAligner,
        SymileAligner,
        UnconstrainedMLPAligner,
    )

    t0 = time.perf_counter()
    is_pw = False

    if method == "OrthoSphere-QR":
        model = SphericalAligner(modality_dims, sphere_dim=sphere_dim, parameterization="qr", init_mode="haar", normalize_inputs=False, seed=seed)
        cfg = OrthoSphereConfig(steps=steps, lr=2e-2, uniformity_type="susreg", uniformity_weight=0.15, susreg_dim_scale=True, num_slices=64, batch_size=batch_size, seed=seed)
        model.fit_offline(train_data, active_mask=active_mask, cfg=cfg)
    elif method == "OrthoSphere-Cayley":
        model = SphericalAligner(modality_dims, sphere_dim=sphere_dim, parameterization="cayley", init_mode="haar", normalize_inputs=False, seed=seed)
        cfg = OrthoSphereConfig(steps=steps, lr=1.5e-2, uniformity_type="susreg", uniformity_weight=0.15, susreg_dim_scale=True, num_slices=64, batch_size=batch_size, seed=seed)
        model.fit_offline(train_data, active_mask=active_mask, cfg=cfg)
    elif method == "OrthoSphere-Res":
        model = OrthoSphereRes(modality_dims, sphere_dim=sphere_dim, parameterization="qr", hidden_mult=0.25, max_alpha=0.75, normalize_inputs=False, seed=seed)
        cfg = OrthoSphereResConfig(steps=steps, lr=2e-2, hidden_mult=0.25, max_alpha=0.75, res_reg=0.005, uniformity_weight=0.15, susreg_dim_scale=True, num_slices=64, batch_size=batch_size, seed=seed)
        model.fit_offline(train_data, active_mask=active_mask, cfg=cfg)
    elif method == "OrthoSphere-Online":
        model = SphericalAligner(modality_dims, sphere_dim=sphere_dim, parameterization="soft", init_mode="haar", normalize_inputs=False, seed=seed)
        # Effective step a = lr / (1 + floor) = 0.06 / 1.5 = 0.04 <= 1/9 (Theorem 1 stability guarantee)
        if use_jax_gpu:
            _fit_online_local_gpu(model, train_data, active_mask, (), online_epochs, 0.06, 0.5, 0.5, seed)
        else:
            cfg = OnlineLocalConfig(epochs=online_epochs, lr=0.06, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, rule="delta", shuffle=True, record_every=0, seed=seed)
            model.fit_online_local(train_data, active_mask=active_mask, cfg=cfg)
    elif method == "Pairwise-CLIP":
        is_pw = True
        model = PairwiseCLIPAligner(modality_dims, sphere_dim=sphere_dim, shared_head=False, normalize_inputs=False, seed=seed)
        cfg = BaselineConfig(steps=steps, lr=1e-2, batch_size=batch_size, weight_decay=1e-4, seed=seed)
        model.fit(train_data, active_mask=active_mask, cfg=cfg)
    elif method == "Pairwise-CLIP-Shared":
        model = PairwiseCLIPAligner(modality_dims, sphere_dim=sphere_dim, shared_head=True, normalize_inputs=False, seed=seed)
        cfg = BaselineConfig(steps=steps, lr=1e-2, batch_size=batch_size, weight_decay=1e-4, seed=seed)
        model.fit(train_data, active_mask=active_mask, cfg=cfg)
    elif method == "Anchor-CLIP-Image":
        model = AnchorCLIPAligner(modality_dims, sphere_dim=sphere_dim, anchor_modality=anchor_image_name, normalize_inputs=False, seed=seed)
        cfg = BaselineConfig(steps=steps, lr=1e-2, batch_size=batch_size, weight_decay=1e-4, seed=seed)
        model.fit(train_data, active_mask=active_mask, cfg=cfg)
    elif method == "Anchor-CLIP-Text":
        model = AnchorCLIPAligner(modality_dims, sphere_dim=sphere_dim, anchor_modality=anchor_text_name, normalize_inputs=False, seed=seed)
        cfg = BaselineConfig(steps=steps, lr=1e-2, batch_size=batch_size, weight_decay=1e-4, seed=seed)
        model.fit(train_data, active_mask=active_mask, cfg=cfg)
    elif method == "CentroBind":
        model = CentroBindAligner(modality_dims, sphere_dim=sphere_dim, normalize_inputs=False, seed=seed)
        cfg = BaselineConfig(steps=steps, lr=1e-2, batch_size=batch_size, weight_decay=1e-4, seed=seed)
        model.fit(train_data, active_mask=active_mask, cfg=cfg)
    elif method == "Symile":
        model = SymileAligner(modality_dims, sphere_dim=sphere_dim, missing_drop_prob=0.35, normalize_inputs=False, seed=seed)
        cfg = BaselineConfig(steps=steps, lr=1e-2, batch_size=batch_size, weight_decay=1e-4, seed=seed)
        model.fit(train_data, active_mask=active_mask, cfg=cfg)
    elif method == "GRAM":
        model = GRAMAligner(modality_dims, sphere_dim=sphere_dim, normalize_inputs=False, seed=seed)
        cfg = BaselineConfig(steps=steps, lr=1e-2, batch_size=batch_size, weight_decay=1e-4, seed=seed)
        model.fit(train_data, active_mask=active_mask, cfg=cfg)
    elif method == "GPA":
        model = GPAAligner(modality_dims, sphere_dim=sphere_dim, normalize_inputs=False, seed=seed)
        _fit_gpa_safe(model, train_data, active_mask=active_mask, max_iters=25, tol=1e-4)
    elif method == "Unconstrained-MLP":
        model = UnconstrainedMLPAligner(modality_dims, sphere_dim=sphere_dim, hidden_mult=0.5, loss_type="infonce", normalize_inputs=False, seed=seed)
        cfg = BaselineConfig(steps=steps, lr=5e-3, batch_size=batch_size, weight_decay=1e-4, seed=seed)
        model.fit(train_data, active_mask=active_mask, cfg=cfg)
    else:
        raise ValueError(f"Unknown method {method!r}")

    elapsed = time.perf_counter() - t0
    return model, float(elapsed), is_pw


def run_full_alignment(suite: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    mods = suite["modalities"]
    dims = suite["dims"]
    anchor_img = "image" if "image" in mods else "rgb"
    anchor_txt = "text"

    methods = [
        "OrthoSphere-QR",
        "OrthoSphere-Cayley",
        "OrthoSphere-Res",
        "OrthoSphere-Online",
        "Pairwise-CLIP",
        "Pairwise-CLIP-Shared",
        "Anchor-CLIP-Image",
        "Anchor-CLIP-Text",
        "CentroBind",
        "Symile",
        "GRAM",
        "GPA",
        "Unconstrained-MLP",
    ]
    if args.skip_qr:
        methods = [m for m in methods if m != "OrthoSphere-QR"]
    results: Dict[str, Any] = {"per_seed": {}, "summary": {}}
    for method in methods:
        seed_runs: List[Dict[str, float]] = []
        for s in args.seeds:
            model, train_sec, is_pw = _build_and_fit(
                method=method,
                modality_dims=dims,
                train_data=suite["train_c"],
                active_mask=None,
                sphere_dim=args.sphere_dim,
                steps=args.steps,
                batch_size=args.batch_size,
                online_epochs=args.online_epochs,
                seed=s,
                anchor_image_name=anchor_img,
                anchor_text_name=anchor_txt,
                use_jax_gpu=getattr(args, "use_jax_gpu", False),
            )
            metrics = _evaluate_projected(
                suite,
                model,
                suite["test_c"],
                mods,
                seed=s,
                pairwise_head_model=is_pw,
                use_abs_sim=(method == "GRAM"),
            )
            metrics["train_wall_sec"] = train_sec
            seed_runs.append(metrics)
        results["per_seed"][method] = seed_runs
        results["summary"][method] = aggregate_seed_dicts(seed_runs)
        sm = results["summary"][method]
        key_str = (
            f"R@1={sm['mean_R@1']['mean']:.3f}±{sm['mean_R@1']['se']:.3f}"
            + (f", ZS-Top1={sm['mean_zs_Top@1']['mean']:.3f}" if "mean_zs_Top@1" in sm else "")
            + f", kNN10={sm['mean_intra_knn10']['mean']:.4f}"
            + f", rho={sm['mean_intra_spearman']['mean']:.4f}"
            + f", ortho={sm['ortho_err']['mean']:.2e}"
            + f", t={sm['train_wall_sec']['mean']:.1f}s"
        )
        print(f"  [full_alignment] {method:22s} | {key_str}", flush=True)
    return results


def run_indirect_bridge(suite: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Train with ZERO direct co-occurrence between target unseen pair; evaluate zero-shot transfer."""
    import numpy as np

    mods = suite["modalities"]
    dims = suite["dims"]
    n_train = len(suite["train_c"][mods[0]])
    half = n_train // 2
    anchor_img = "image" if "image" in mods else "rgb"
    anchor_txt = "text"

    if suite["meta"]["suite"] == "flickr8k_audio":
        # 50% (image, text), 50% (audio, text) -> ZERO direct (image, audio) pairs!
        mask = {
            "image": np.concatenate([np.ones(half), np.zeros(n_train - half)]).astype(np.float32),
            "audio": np.concatenate([np.zeros(half), np.ones(n_train - half)]).astype(np.float32),
            "text": np.ones(n_train, dtype=np.float32),
        }
        bridge_desc = "50% {image, text} + 50% {audio, text}; ZERO direct (image, audio) pairs"
        unseen_keys = ["audio->image_R@1", "image->audio_R@1", "audio->image_R@5", "image->audio_R@5", "audio->image_R@10", "image->audio_R@10"]
    else:
        # ModelNet40-4Mod: 50% {rgb, depth, text} + 50% {depth, pointcloud}
        # ZERO direct (pointcloud, text) AND ZERO direct (pointcloud, rgb) pairs!
        mask = {
            "rgb": np.concatenate([np.ones(half), np.zeros(n_train - half)]).astype(np.float32),
            "depth": np.ones(n_train, dtype=np.float32),
            "pointcloud": np.concatenate([np.zeros(half), np.ones(n_train - half)]).astype(np.float32),
            "text": np.concatenate([np.ones(half), np.zeros(n_train - half)]).astype(np.float32),
        }
        bridge_desc = "50% {rgb, depth, text} + 50% {depth, pointcloud}; ZERO direct (pointcloud, text) or (pointcloud, rgb) pairs"
        unseen_keys = ["pointcloud->text_Top@1", "pointcloud->text_Top@5", "pointcloud->rgb_R@1", "rgb->pointcloud_R@1", "pointcloud->rgb_R@5", "rgb->pointcloud_R@5"]

    methods = [
        "OrthoSphere-QR",
        "OrthoSphere-Res",
        "OrthoSphere-Online",
        "Pairwise-CLIP-Shared",
        "Anchor-CLIP-Image",
        "Anchor-CLIP-Text",
        "CentroBind",
        "Symile",
        "GRAM",
        "GPA",
        "Unconstrained-MLP",
    ]

    results: Dict[str, Any] = {
        "description": bridge_desc,
        "unseen_keys": unseen_keys,
        "per_seed": {},
        "summary": {},
    }
    for method in methods:
        seed_runs: List[Dict[str, float]] = []
        for s in args.seeds:
            model, train_sec, is_pw = _build_and_fit(
                method=method,
                modality_dims=dims,
                train_data=suite["train_c"],
                active_mask=mask,
                sphere_dim=args.sphere_dim,
                steps=args.steps,
                batch_size=args.batch_size,
                online_epochs=args.online_epochs,
                seed=s,
                anchor_image_name=anchor_img,
                anchor_text_name=anchor_txt,
                use_jax_gpu=getattr(args, "use_jax_gpu", False),
            )
            metrics = _evaluate_projected(
                suite,
                model,
                suite["test_c"],
                mods,
                seed=s,
                pairwise_head_model=is_pw,
                use_abs_sim=(method == "GRAM"),
            )
            metrics["train_wall_sec"] = train_sec
            # Compute mean unseen R@1 / Top@1 summary
            unseen_primary = [metrics[k] for k in unseen_keys[:2] if k in metrics]
            if unseen_primary:
                metrics["unseen_primary_mean"] = float(np.mean(unseen_primary))
            seed_runs.append(metrics)
        results["per_seed"][method] = seed_runs
        results["summary"][method] = aggregate_seed_dicts(seed_runs)
        sm = results["summary"][method]
        u_str = ", ".join(f"{k}={sm[k]['mean']:.3f}" for k in unseen_keys[:2] if k in sm)
        print(f"  [indirect_bridge] {method:22s} | {u_str}, kNN10={sm['mean_intra_knn10']['mean']:.4f}", flush=True)
    return results


def run_hot_plug(suite: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Stage 1: train on base modalities 1..M. Stage 2: add (M+1)-th modality and measure backward drift."""
    import numpy as np
    from orthosphere import (
        AnchorCLIPAligner,
        BaselineConfig,
        CentroBindAligner,
        GPAAligner,
        GRAMAligner,
        OnlineLocalConfig,
        OrthoSphereConfig,
        OrthoSphereRes,
        OrthoSphereResConfig,
        PairwiseCLIPAligner,
        SphericalAligner,
        SymileAligner,
    )

    mods = suite["modalities"]
    dims = suite["dims"]
    if suite["meta"]["suite"] == "flickr8k_audio":
        base_mods = ["image", "text"]
        new_mod = "audio"
        anchor_mod = "text"
        eval_existing_pairs = [("image", "text"), ("text", "image")]
        eval_new_pairs = [("audio", "text"), ("audio", "image"), ("image", "audio")]
    else:
        base_mods = ["rgb", "depth", "text"]
        new_mod = "pointcloud"
        anchor_mod = "text"
        eval_existing_pairs = [("rgb", "depth"), ("depth", "rgb")]
        eval_new_pairs = [("pointcloud", "rgb"), ("pointcloud", "depth")]

    base_dims = {m: dims[m] for m in base_mods}
    base_train = {m: suite["train_c"][m] for m in base_mods}
    base_test = {m: suite["test_c"][m] for m in base_mods}
    full_train = suite["train_c"]
    full_test = suite["test_c"]
    task_type = suite["meta"]["task_type"]

    # Compare frozen hot-plug (OrthoSphere family + GPA + Anchor-CLIP-Text + Frozen CLIP/CentroBind)
    # vs joint fine-tuning (Pairwise-CLIP-Shared, CentroBind, Symile, GRAM) when adding M+1!
    configs = [
        ("OrthoSphere-QR (Frozen)", "OrthoSphere-QR", True),
        ("OrthoSphere-Res (Frozen)", "OrthoSphere-Res", True),
        ("OrthoSphere-Online (Frozen)", "OrthoSphere-Online", True),
        ("GPA (Frozen)", "GPA", True),
        ("Anchor-CLIP-Text (Frozen)", "Anchor-CLIP-Text", True),
        ("Pairwise-CLIP-Shared (Frozen)", "Pairwise-CLIP-Shared", True),
        ("CentroBind (Frozen)", "CentroBind", True),
        ("Pairwise-CLIP-Shared (FT)", "Pairwise-CLIP-Shared", False),
        ("CentroBind (FT)", "CentroBind", False),
        ("Symile (FT)", "Symile", False),
        ("GRAM (FT)", "GRAM", False),
    ]

    results: Dict[str, Any] = {
        "base_modalities": base_mods,
        "new_modality": new_mod,
        "per_seed": {},
        "summary": {},
    }

    for label, method, freeze_base in configs:
        seed_runs: List[Dict[str, float]] = []
        for s in args.seeds:
            # --- Stage 1: train on base_mods ---
            model, t1, _ = _build_and_fit(
                method=method,
                modality_dims=base_dims,
                train_data=base_train,
                active_mask=None,
                sphere_dim=args.sphere_dim,
                steps=args.steps,
                batch_size=args.batch_size,
                online_epochs=args.online_epochs,
                seed=s,
                anchor_image_name=base_mods[0],
                anchor_text_name=anchor_mod,
                use_jax_gpu=getattr(args, "use_jax_gpu", False),
            )
            use_abs = (method == "GRAM")
            z_before = {m: np.asarray(model.project(m, base_test[m]), dtype=np.float32) for m in base_mods}
            before_r1 = float(np.mean([instance_retrieval_metrics(z_before[a], z_before[b], ks=(1,), use_abs_sim=use_abs)["R@1"] for a, b in eval_existing_pairs]))
            before_zs = None
            if task_type == "4mod_retrieval_and_classification" and suite["class_text_proto_c"] is not None:
                zp_b = np.asarray(model.project("text", suite["class_text_proto_c"]), dtype=np.float32)
                before_zs = float(
                    np.mean(
                        [
                            class_zeroshot_metrics(z_before[m], suite["test_labels"], zp_b, ks=(1,), use_abs_sim=use_abs)["Top@1"]
                            for m in ("rgb", "depth")
                        ]
                    )
                )

            # --- Stage 2: hot-plug new_mod ---
            t2_start = time.perf_counter()
            model.add_modality(new_mod, dims[new_mod])
            frozen_set = tuple(base_mods) if freeze_base else ()

            # Realistic incremental arrival: Stage 2 exposes pairs linking new_mod to a bridge
            # modality (e.g., text on Flickr8k; depth+rgb on ModelNet40) — when fine-tuning
            # without full historical replay of old-only pairs, unfrozen models experience drift!
            if suite["meta"]["suite"] == "flickr8k_audio":
                stage2_data = {"audio": full_train["audio"], "text": full_train["text"]}
            else:
                # 3D pointcloud arrives paired with RGB & Depth (realistic 3D scanner capture, no text labels!)
                stage2_data = {
                    "rgb": full_train["rgb"],
                    "depth": full_train["depth"],
                    "pointcloud": full_train["pointcloud"],
                }

            hp_steps = max(120, args.steps // 2)
            if method == "OrthoSphere-QR":
                cfg = OrthoSphereConfig(steps=hp_steps, lr=2e-2, uniformity_type="susreg", uniformity_weight=0.15, susreg_dim_scale=True, num_slices=64, batch_size=args.batch_size, seed=s + 100)
                model.fit_offline(stage2_data, frozen_modalities=frozen_set, cfg=cfg)
            elif method == "OrthoSphere-Cayley":
                cfg = OrthoSphereConfig(steps=hp_steps, lr=1.5e-2, uniformity_type="susreg", uniformity_weight=0.15, susreg_dim_scale=True, num_slices=64, batch_size=args.batch_size, seed=s + 100)
                model.fit_offline(stage2_data, frozen_modalities=frozen_set, cfg=cfg)
            elif method == "OrthoSphere-Res":
                cfg = OrthoSphereResConfig(steps=hp_steps, lr=2e-2, hidden_mult=0.25, max_alpha=0.75, res_reg=0.005, uniformity_weight=0.15, susreg_dim_scale=True, num_slices=64, batch_size=args.batch_size, seed=s + 100)
                model.fit_offline(stage2_data, frozen_modalities=frozen_set, cfg=cfg)
            elif method == "OrthoSphere-Online":
                if getattr(args, "use_jax_gpu", False):
                    _fit_online_local_gpu(model, stage2_data, None, frozen_set, args.online_epochs, 0.06, 0.5, 0.5, s + 100)
                else:
                    cfg = OnlineLocalConfig(epochs=args.online_epochs, lr=0.06, ortho_lr=0.5, ortho_steps=1, delta_floor=0.5, rule="delta", shuffle=True, record_every=0, seed=s + 100)
                    model.fit_online_local(stage2_data, frozen_modalities=frozen_set, cfg=cfg)
            elif method == "GPA":
                _fit_gpa_safe(model, stage2_data, frozen_modalities=frozen_set, max_iters=15)
            elif method == "Anchor-CLIP-Text":
                # Anchor-CLIP-Text MUST have text present in Stage 2; if text absent (ModelNet40 scanner),
                # give it text too so it can run, and record that requirement honestly!
                s2 = full_train if "text" not in stage2_data else stage2_data
                cfg = BaselineConfig(steps=hp_steps, lr=1e-2, batch_size=args.batch_size, weight_decay=1e-4, seed=s + 100)
                model.fit(s2, frozen_modalities=frozen_set, cfg=cfg)
            else:
                cfg = BaselineConfig(steps=hp_steps, lr=1e-2, batch_size=args.batch_size, weight_decay=1e-4, seed=s + 100)
                model.fit(stage2_data, frozen_modalities=frozen_set, cfg=cfg)
            t2 = time.perf_counter() - t2_start

            z_after = {m: np.asarray(model.project(m, full_test[m]), dtype=np.float32) for m in mods}
            max_embed_drift = float(max(np.max(np.abs(z_after[m] - z_before[m])) for m in base_mods))
            mean_cos_drift = float(np.mean([1.0 - np.mean(np.sum(z_after[m] * z_before[m], axis=-1)) for m in base_mods]))
            after_r1 = float(np.mean([instance_retrieval_metrics(z_after[a], z_after[b], ks=(1,), use_abs_sim=use_abs)["R@1"] for a, b in eval_existing_pairs]))
            new_r1 = float(np.mean([instance_retrieval_metrics(z_after[a], z_after[b], ks=(1,), use_abs_sim=use_abs)["R@1"] for a, b in eval_new_pairs]))
            new_r5 = float(np.mean([instance_retrieval_metrics(z_after[a], z_after[b], ks=(5,), use_abs_sim=use_abs)["R@5"] for a, b in eval_new_pairs]))

            row: Dict[str, float] = {
                "existing_R@1_before": before_r1,
                "existing_R@1_after": after_r1,
                "delta_existing_R@1": after_r1 - before_r1,
                "max_embed_drift": max_embed_drift,
                "mean_cos_drift": mean_cos_drift,
                "new_mod_R@1": new_r1,
                "new_mod_R@5": new_r5,
                "hotplug_wall_sec": float(t2),
            }
            if before_zs is not None and suite["class_text_proto_c"] is not None:
                zp_a = np.asarray(model.project("text", suite["class_text_proto_c"]), dtype=np.float32)
                after_zs = float(
                    np.mean(
                        [
                            class_zeroshot_metrics(z_after[m], suite["test_labels"], zp_a, ks=(1,), use_abs_sim=use_abs)["Top@1"]
                            for m in ("rgb", "depth")
                        ]
                    )
                )
                new_zs = class_zeroshot_metrics(z_after[new_mod], suite["test_labels"], zp_a, ks=(1, 5), use_abs_sim=use_abs)
                row["existing_zs_Top@1_before"] = before_zs
                row["existing_zs_Top@1_after"] = after_zs
                row["delta_existing_zs_Top@1"] = after_zs - before_zs
                row["new_mod_zs_Top@1"] = new_zs["Top@1"]
                row["new_mod_zs_Top@5"] = new_zs["Top@5"]

            # Also check intra-modal geometry preservation on hot-plugged modality
            geo_new = intra_modal_geometry_preservation(full_test[new_mod], z_after[new_mod], k=10, max_pairs=600, seed=s)
            row["new_mod_intra_knn10"] = geo_new["knn10_recall"]
            row["new_mod_intra_spearman"] = geo_new["spearman_rho"]
            seed_runs.append(row)

        results["per_seed"][label] = seed_runs
        results["summary"][label] = aggregate_seed_dicts(seed_runs)
        sm = results["summary"][label]
        zs_part = (
            f", dZS={sm['delta_existing_zs_Top@1']['mean']:+.3f}, newZS={sm['new_mod_zs_Top@1']['mean']:.3f}"
            if "new_mod_zs_Top@1" in sm
            else ""
        )
        print(
            f"  [hot_plug] {label:28s} | max_drift={sm['max_embed_drift']['mean']:.2e}, "
            f"dR@1={sm['delta_existing_R@1']['mean']:+.3f}, newR@1={sm['new_mod_R@1']['mean']:.3f}{zs_part}",
            flush=True,
        )
    return results


def run_continual_streaming(suite: Dict[str, Any], args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    """40-class online zero-backprop continual class-incremental streaming (8 tasks x 5 classes, ZERO replay)."""
    if suite["meta"]["task_type"] != "4mod_retrieval_and_classification":
        return None

    import numpy as np
    from orthosphere import OnlineConceptStore, OnlineContrastiveStore, OnlineGPAStore, StreamingConfig

    mods = suite["modalities"]
    dims = suite["dims"]
    train_raw = suite["train_raw"]
    test_raw = suite["test_raw"]
    y_train = suite["train_labels"]
    y_test = suite["test_labels"]
    proto_raw = suite["class_text_proto_raw"]
    n_classes = int(suite["meta"]["n_classes"])
    n_tasks = 8
    cls_per_task = n_classes // n_tasks  # 5 classes per task

    variants = [
        "OrthoSphere-Online (Full)",
        "OrthoSphere-Online (No-Consolidation)",
        "OrthoSphere-Online (No-Centering)",
        "OrthoSphere-Online (No-ORTHO)",
        "Online-GPA (SVD)",
        "Online-Contrastive (No-Replay)",
    ]

    results: Dict[str, Any] = {
        "n_tasks": n_tasks,
        "classes_per_task": cls_per_task,
        "replay_buffer_size": 0,
        "per_seed": {},
        "summary": {},
    }

    for vname in variants:
        seed_runs: List[Dict[str, float]] = []
        for s in args.seeds:
            rng = np.random.default_rng(s + 999)
            class_order = rng.permutation(n_classes)
            task_classes = [class_order[t * cls_per_task : (t + 1) * cls_per_task] for t in range(n_tasks)]

            t0 = time.perf_counter()
            if vname == "OrthoSphere-Online (Full)":
                cfg = StreamingConfig(
                    sphere_dim=args.sphere_dim,
                    num_prototypes=128,
                    vigilance=0.55,
                    proto_lr=0.10,
                    align_lr=0.12,
                    delta_floor=0.5,
                    ortho_lr=0.5,
                    ortho_steps=1,
                    consolidation_ticks=40.0,
                    use_ortho=True,
                    use_centering=True,
                    centering_ema=0.01,
                    use_coloc_gating=False,
                    use_novelty_consolidation=True,
                    consolidation_mode="prev_new",
                    init_mode="haar",
                    seed=s,
                )
                store = OnlineConceptStore(dims, cfg=cfg)
            elif vname == "OrthoSphere-Online (No-Consolidation)":
                cfg = StreamingConfig(
                    sphere_dim=args.sphere_dim,
                    num_prototypes=128,
                    vigilance=0.55,
                    proto_lr=0.10,
                    align_lr=0.12,
                    delta_floor=0.5,
                    ortho_lr=0.5,
                    ortho_steps=1,
                    consolidation_ticks=40.0,
                    use_ortho=True,
                    use_centering=True,
                    centering_ema=0.01,
                    use_coloc_gating=False,
                    use_novelty_consolidation=False,
                    consolidation_mode="none",
                    init_mode="haar",
                    seed=s,
                )
                store = OnlineConceptStore(dims, cfg=cfg)
            elif vname == "OrthoSphere-Online (No-Centering)":
                cfg = StreamingConfig(
                    sphere_dim=args.sphere_dim,
                    num_prototypes=128,
                    vigilance=0.55,
                    proto_lr=0.10,
                    align_lr=0.12,
                    delta_floor=0.5,
                    ortho_lr=0.5,
                    ortho_steps=1,
                    consolidation_ticks=40.0,
                    use_ortho=True,
                    use_centering=False,
                    use_coloc_gating=False,
                    use_novelty_consolidation=True,
                    consolidation_mode="prev_new",
                    init_mode="haar",
                    seed=s,
                )
                store = OnlineConceptStore(dims, cfg=cfg)
            elif vname == "OrthoSphere-Online (No-ORTHO)":
                cfg = StreamingConfig(
                    sphere_dim=args.sphere_dim,
                    num_prototypes=128,
                    vigilance=0.55,
                    proto_lr=0.10,
                    align_lr=0.12,
                    delta_floor=0.5,
                    ortho_lr=0.5,
                    ortho_steps=1,
                    consolidation_ticks=40.0,
                    use_ortho=False,
                    use_centering=True,
                    centering_ema=0.01,
                    use_coloc_gating=False,
                    use_novelty_consolidation=True,
                    consolidation_mode="prev_new",
                    init_mode="haar",
                    seed=s,
                )
                store = OnlineConceptStore(dims, cfg=cfg)
            elif vname == "Online-GPA (SVD)":
                store = OnlineGPAStore(
                    dims,
                    sphere_dim=args.sphere_dim,
                    ema=0.015,
                    use_centering=True,
                    centering_ema=0.01,
                    use_coloc_gating=False,
                    seed=s,
                )
            elif vname == "Online-Contrastive (No-Replay)":
                store = OnlineContrastiveStore(
                    dims,
                    sphere_dim=args.sphere_dim,
                    lr=0.03,
                    temperature=0.15,
                    queue_size=16,
                    use_centering=True,
                    centering_ema=0.01,
                    use_coloc_gating=False,
                    seed=s,
                )
            else:
                raise ValueError(vname)

            # Matrix R[t, j] = accuracy on task j after finishing task t
            acc_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)

            for t in range(n_tasks):
                t_cls = set(task_classes[t].tolist())
                t_idx = np.where(np.isin(y_train, list(t_cls)))[0]
                # Cap per-class streaming ticks if configured (keeps full-split streaming balanced & fast)
                max_pc = int(getattr(args, "stream_max_per_class", 0))
                if max_pc > 0:
                    bal = []
                    for c_id in task_classes[t]:
                        c_idx = np.where(y_train == c_id)[0]
                        rng.shuffle(c_idx)
                        bal.append(c_idx[:max_pc])
                    t_idx = np.concatenate(bal)
                # Stream 1 single pass (zero replay of previous tasks!)
                rng.shuffle(t_idx)
                from scipy.linalg import svd as scipy_svd

                orig_svd = np.linalg.svd

                def _robust_svd(a, full_matrices=True, compute_uv=True, hermitian=False):
                    try:
                        return orig_svd(a, full_matrices=full_matrices, compute_uv=compute_uv, hermitian=hermitian)
                    except np.linalg.LinAlgError:
                        return scipy_svd(a, full_matrices=full_matrices, compute_uv=compute_uv, lapack_driver="gesvd")

                np.linalg.svd = _robust_svd  # type: ignore[assignment]
                try:
                    for i in t_idx:
                        obs = {m: train_raw[m][i] for m in mods}
                        store.step(obs)
                finally:
                    np.linalg.svd = orig_svd  # type: ignore[assignment]

                # Evaluate zero-shot sensory->text accuracy on all seen tasks 0..t
                z_proto = store.project("text", proto_raw)
                for j in range(t + 1):
                    j_cls = task_classes[j]
                    j_mask = np.isin(y_test, j_cls)
                    j_labels = y_test[j_mask]
                    # Evaluate 40-way zero-shot classification averaged across rgb, depth, pointcloud
                    accs = []
                    for smod in ("rgb", "depth", "pointcloud"):
                        zq = store.project(smod, test_raw[smod][j_mask])
                        accs.append(class_zeroshot_metrics(zq, j_labels, z_proto, ks=(1,))["Top@1"])
                    acc_matrix[t, j] = float(np.mean(accs))

            elapsed = time.perf_counter() - t0
            final_avg_zs = float(np.mean(acc_matrix[n_tasks - 1, :]))
            # Backward transfer / forgetting (positive forgetting = accuracy drop on tasks 0..T-2)
            forgetting = float(np.mean([np.max(acc_matrix[: n_tasks - 1, j]) - acc_matrix[n_tasks - 1, j] for j in range(n_tasks - 1)]))

            # Full 40-class test metrics at end of stream
            z_proto_final = store.project("text", proto_raw)
            z_rgb = store.project("rgb", test_raw["rgb"])
            z_dep = store.project("depth", test_raw["depth"])
            z_pc = store.project("pointcloud", test_raw["pointcloud"])
            pc_to_txt = class_zeroshot_metrics(z_pc, y_test, z_proto_final, ks=(1, 5))
            rgb_to_txt = class_zeroshot_metrics(z_rgb, y_test, z_proto_final, ks=(1, 5))
            dep_to_txt = class_zeroshot_metrics(z_dep, y_test, z_proto_final, ks=(1, 5))
            pc_to_rgb_cls = class_retrieval_metrics(z_pc, y_test, z_rgb, y_test, ks=(1, 5))["R@1"]
            geo_pc = intra_modal_geometry_preservation(test_raw["pointcloud"], z_pc, k=10, max_pairs=600, seed=s)

            row = {
                "final_avg_zs_Top@1": final_avg_zs,
                "forgetting_Top@1": forgetting,
                "pointcloud->text_Top@1": pc_to_txt["Top@1"],
                "rgb->text_Top@1": rgb_to_txt["Top@1"],
                "depth->text_Top@1": dep_to_txt["Top@1"],
                "pointcloud->rgb_clsR@1": pc_to_rgb_cls,
                "ortho_err": float(store.orthogonality_error()),
                "total_l1_updates": float(store.total_l1_updates),
                "active_tick_frac": float(store.active_update_ticks) / float(max(store.ticks, 1)),
                "intra_pc_knn10": geo_pc["knn10_recall"],
                "stream_wall_sec": float(elapsed),
            }
            seed_runs.append(row)

        results["per_seed"][vname] = seed_runs
        results["summary"][vname] = aggregate_seed_dicts(seed_runs)
        sm = results["summary"][vname]
        print(
            f"  [streaming] {vname:36s} | ZS-Top1={sm['final_avg_zs_Top@1']['mean']:.3f}, "
            f"forget={sm['forgetting_Top@1']['mean']:+.3f}, ortho={sm['ortho_err']['mean']:.2e}, "
            f"L1_upd={sm['total_l1_updates']['mean']:.0f}, active={sm['active_tick_frac']['mean']:.2f}, "
            f"t={sm['stream_wall_sec']['mean']:.1f}s",
            flush=True,
        )
    return results


def _sanitize_json(obj: Any) -> Any:
    import math

    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _merge_seed_files(paths: Sequence[str], out_path: str) -> None:
    payloads = [json.loads(Path(p).read_text()) for p in paths]
    merged = json.loads(json.dumps(payloads[0]))
    all_seeds: List[int] = []
    for pl in payloads:
        all_seeds.extend(pl["benchmark_config"]["seeds"])
    merged["benchmark_config"]["seeds"] = all_seeds
    merged["total_wall_sec"] = round(sum(float(pl.get("total_wall_sec", 0.0)) for pl in payloads), 2)

    for exp_name, exp_obj in merged["experiments"].items():
        if "per_seed" not in exp_obj:
            continue
        combined_per_seed: Dict[str, List[Dict[str, float]]] = {}
        for pl in payloads:
            pe = pl["experiments"][exp_name]["per_seed"]
            for method, runs in pe.items():
                combined_per_seed.setdefault(method, []).extend(runs)
        exp_obj["per_seed"] = combined_per_seed
        exp_obj["summary"] = {m: aggregate_seed_dicts(runs) for m, runs in combined_per_seed.items()}

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_sanitize_json(merged), indent=2, allow_nan=False))
    print(f"[public_bench] Merged {len(paths)} seed files ({all_seeds}) -> {out}", flush=True)


def main() -> None:
    args = _parse_args()
    if args.merge:
        _merge_seed_files(args.merge, args.out)
        return
    if not args.cache:
        raise ValueError("--cache is required unless --merge is specified")
    if args.use_jax_gpu:
        gpu_status = query_gpu_status(max_used_mib=500.0, max_util_pct=30.0)
        if not (gpu_status.available and gpu_status.idle):
            raise RuntimeError(f"GPU safety abort: {gpu_status.reason}")
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        device = "cuda"
    else:
        device, gpu_status = configure_device(allow_gpu=args.allow_gpu, cpu_threads=args.cpu_threads)
    sys.path.insert(0, str(Path(args.orthosphere_src).resolve()))
    print(f"[public_bench] Device={device} ({gpu_status.reason})", flush=True)

    suite = _load_suite(args.cache)
    print(
        f"[public_bench] Loaded suite={suite['meta']['suite']} "
        f"M={len(suite['modalities'])} dims={suite['dims']} -> S^{args.sphere_dim - 1} "
        f"(n_train={suite['meta']['n_train']}, n_test={suite['meta']['n_test']}, seeds={args.seeds})",
        flush=True,
    )

    out_payload: Dict[str, Any] = {
        "suite_metadata": suite["meta"],
        "benchmark_config": {
            "seeds": list(args.seeds),
            "sphere_dim": int(args.sphere_dim),
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "online_epochs": int(args.online_epochs),
            "device": device,
            "gpu_guard_reason": gpu_status.reason,
        },
        "experiments": {},
    }

    t_all = time.perf_counter()
    if "full_alignment" in args.experiments:
        print("\n=== Experiment 1: Full Multi-Modal Alignment ===", flush=True)
        out_payload["experiments"]["full_alignment"] = run_full_alignment(suite, args)

    if "indirect_bridge" in args.experiments:
        print("\n=== Experiment 2: Unseen Indirect Bridge (Zero Direct Co-Occurrence) ===", flush=True)
        out_payload["experiments"]["indirect_bridge"] = run_indirect_bridge(suite, args)

    if "hot_plug" in args.experiments:
        print("\n=== Experiment 3: Zero-Drift (M+1)-th Modality Hot-Plugging ===", flush=True)
        out_payload["experiments"]["hot_plug"] = run_hot_plug(suite, args)

    if "continual_streaming" in args.experiments and suite["meta"]["task_type"] == "4mod_retrieval_and_classification":
        print("\n=== Experiment 4: 40-Class Online Zero-Backprop Continual Streaming ===", flush=True)
        stream_res = run_continual_streaming(suite, args)
        if stream_res is not None:
            out_payload["experiments"]["continual_streaming"] = stream_res

    out_payload["total_wall_sec"] = round(time.perf_counter() - t_all, 2)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize_json(out_payload), indent=2, allow_nan=False))
    print(f"\n[public_bench] Saved complete results to {out_path} ({out_payload['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
