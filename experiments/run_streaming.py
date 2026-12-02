"""Standalone 12,000-tick online continual multimodal streaming benchmark (zero replay, 5 seeds).

Evaluates class-incremental concept arrival (3 sequential phases of 4 unseen concepts each,
zero replay buffer, followed by a 3,000-tick saturated-dictionary steady-state phase) under:
  1. Positive-orthant cone bias on modality m1 (ReLU-like background DC bias, raw cos ~ +0.97),
  2. Spurious distant distractor signals on modality m3 (65% unaligned background ticks),
  3. Saturated-dictionary unmatched clutter ticks in Phase 4.

Ablates all 5 OrthoSphere-Online configurations + naive_exp saturated-dictionary trap
against Online GPA (streaming SVD) and Online Contrastive (sliding-window InfoNCE SGD).
Saves structured JSON to ``results/streaming_continual.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from orthosphere import (
    OnlineConceptStore,
    OnlineContrastiveStore,
    OnlineGPAStore,
    StreamingConfig,
    cross_modal_retrieval,
    haar_orthonormal,
    intra_modal_knn_preservation,
)

RESULTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "results"


def _norm_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr / np.sqrt(np.sum(arr * arr, axis=-1, keepdims=True) + eps * eps)


def _well_separated(rng: np.random.Generator, count: int, dim: int, steps: int = 80) -> np.ndarray:
    if count <= dim:
        return haar_orthonormal(rng, dim, count).T.astype(np.float32)
    pts = _norm_np(rng.normal(size=(count, dim)).astype(np.float32))
    for _ in range(steps):
        sim = pts @ pts.T
        np.fill_diagonal(sim, -1.0)
        w = np.exp(4.0 * sim)
        np.fill_diagonal(w, 0.0)
        pts = _norm_np(pts - 0.15 * (w @ pts) / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-6))
    return pts


def make_streaming_world(seed: int = 0) -> dict[str, Any]:
    """Build 12-concept, 4-modality streaming environment with cone bias & distractor modality."""
    dims = {"m0": 16, "m1": 16, "m2": 8, "m3": 8}
    num_concepts = 12
    shared_dim = 8
    rng = np.random.default_rng(seed)

    semantic = _well_separated(rng, num_concepts, shared_dim)
    protos_clean: dict[str, np.ndarray] = {}
    for m, dm in dims.items():
        q = haar_orthonormal(rng, dm, shared_dim).astype(np.float32)
        protos_clean[m] = _norm_np(semantic @ q.T)

    # Positive-orthant cone bias on m1 (e.g., ReLU encoder with shared background DC offset)
    cone_bias_m1 = np.full((16,), 2.2, dtype=np.float32)
    cone_scale_m1 = 0.35

    def _obs_m1(clean_vec: np.ndarray, noise: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, cone_bias_m1 + cone_scale_m1 * (clean_vec + noise))

    # Build clean test set (10 samples/concept)
    test_per = 10
    test_labels = np.repeat(np.arange(num_concepts, dtype=np.int32), test_per)
    test_x: dict[str, np.ndarray] = {}
    protos_obs: dict[str, np.ndarray] = {}
    for m, dm in dims.items():
        if m == "m1":
            protos_obs[m] = _obs_m1(protos_clean[m], np.zeros_like(protos_clean[m]))
            noise = 0.05 * rng.normal(size=(len(test_labels), dm)).astype(np.float32)
            test_x[m] = _obs_m1(protos_clean[m][test_labels], noise)
        else:
            protos_obs[m] = protos_clean[m].copy()
            noise = 0.05 * rng.normal(size=(len(test_labels), dm)).astype(np.float32)
            test_x[m] = _norm_np(protos_clean[m][test_labels] + noise)

    # Raw pairwise cosine of m1 prototypes (confirms positive-orthant cone ~ +0.96+)
    p1_u = _norm_np(protos_obs["m1"])
    sim1 = p1_u @ p1_u.T
    raw_m1_cos = float(np.mean(sim1[~np.eye(num_concepts, dtype=bool)]))

    # Distant spurious distractor prototypes for m3 (unrelated to foreground concepts)
    distractor_m3 = _norm_np(rng.normal(size=(6, 8)).astype(np.float32))
    # Phase 4 novel transient objects from the same physical world (same Q_m observation maps,
    # distinct semantic vectors -> unmatched once the prototype dictionary saturates!)
    sem_extra = _well_separated(rng, 16, shared_dim, steps=40)
    clutter = {}
    for m, dm in dims.items():
        # Reuse each modality's true physical observation map via least-squares from protos_clean
        # (protos_clean[m] = semantic @ Q_m^T, so Q_m^T = pinv(semantic) @ protos_clean[m])
        q_t = np.linalg.pinv(semantic) @ protos_clean[m]
        clutter[m] = _norm_np(sem_extra @ q_t)

    return {
        "dims": dims,
        "num_concepts": num_concepts,
        "protos_clean": protos_clean,
        "protos_obs": protos_obs,
        "test_x": test_x,
        "test_labels": test_labels,
        "cone_bias_m1": cone_bias_m1,
        "cone_scale_m1": cone_scale_m1,
        "raw_m1_cone_cosine": raw_m1_cos,
        "distractor_m3": distractor_m3,
        "clutter": clutter,
    }


def generate_tick_stream(
    world: dict[str, Any],
    total_ticks: int = 12000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Pre-generate identical 12,000-tick class-incremental stream shared across all methods.

    Phases (zero replay buffer across phases 1..3):
      - Phase 1 [0, 3000):     concepts 0..3
      - Phase 2 [3000, 6000):  concepts 4..7
      - Phase 3 [6000, 9000):  concepts 8..11
      - Phase 4 [9000, 12000): consolidated steady-state (60% familiar 0..11, 40% unmatched clutter)
    """
    rng = np.random.default_rng(seed + 4242)
    dims = world["dims"]
    protos = world["protos_clean"]
    cone_bias = world["cone_bias_m1"]
    cone_scale = world["cone_scale_m1"]
    distractors = world["distractor_m3"]
    clutter = world["clutter"]

    phase_len = total_ticks // 4
    stream: list[dict[str, Any]] = []

    # Stay on a concept for short bouts (5 ticks) to simulate realistic sequential episodes
    bout_len = 5
    cur_c = 0
    is_clutter = False
    clutter_id = 0

    for t in range(total_ticks):
        phase = min(t // phase_len, 3)
        if t % bout_len == 0:
            if phase == 0:
                cur_c = int(rng.integers(0, 4))
                is_clutter = False
            elif phase == 1:
                cur_c = int(rng.integers(4, 8))
                is_clutter = False
            elif phase == 2:
                cur_c = int(rng.integers(8, 12))
                is_clutter = False
            else:
                if rng.uniform() < 0.40:
                    is_clutter = True
                    clutter_id = int(rng.integers(0, len(clutter["m0"])))
                else:
                    is_clutter = False
                    cur_c = int(rng.integers(0, 12))

        obs: dict[str, np.ndarray] = {}
        pres: dict[str, float] = {}
        rel: dict[str, float] = {}

        for m, dm in dims.items():
            noise_scale = 0.14 if is_clutter else 0.06
            noise = noise_scale * rng.normal(size=(dm,)).astype(np.float32)
            if is_clutter:
                base = clutter[m][clutter_id]
                if m == "m1":
                    obs[m] = np.maximum(0.0, cone_bias + cone_scale * (base + noise))
                elif m == "m3" and rng.uniform() < 0.65:
                    d_idx = int(rng.integers(0, len(distractors)))
                    obs[m] = _norm_np(distractors[d_idx] + noise)
                    pres[m] = 1.0
                    rel[m] = 0.15
                    continue
                else:
                    obs[m] = _norm_np(base + noise)
                pres[m] = 1.0
                rel[m] = 0.85
            else:
                if m == "m3":
                    # 65% of ticks: m3 hears a distant unrelated distractor (low reliability)
                    if rng.uniform() < 0.65:
                        d_idx = int(rng.integers(0, len(distractors)))
                        obs[m] = _norm_np(distractors[d_idx] + noise)
                        pres[m] = 1.0
                        rel[m] = 0.15
                    else:
                        obs[m] = _norm_np(protos[m][cur_c] + noise)
                        pres[m] = 1.0
                        rel[m] = 0.90
                elif m == "m1":
                    obs[m] = np.maximum(0.0, cone_bias + cone_scale * (protos[m][cur_c] + noise))
                    pres[m] = 1.0
                    rel[m] = 0.90
                else:
                    obs[m] = _norm_np(protos[m][cur_c] + noise)
                    pres[m] = 1.0
                    rel[m] = 0.90

        stream.append({"obs": obs, "present": pres, "reliability": rel, "phase": phase})
    return stream


def _eval_store(store: Any, world: dict[str, Any], seed: int) -> dict[str, float]:
    dims = world["dims"]
    mods = tuple(dims.keys())
    # Pure online evaluation: no oracle background_mean (uses store's online EMA mean when centering is enabled)
    z_te = {m: store.project(m, world["test_x"][m], background_mean=None) for m in mods}
    z_pr = {m: store.project(m, world["protos_obs"][m], background_mean=None) for m in mods}
    labels = world["test_labels"]

    all_r1 = []
    p1_r1 = []
    m1_r1 = []
    m3_r1 = []
    p1_mask = labels < 4

    for a in mods:
        for b in mods:
            if a == b:
                continue
            r_all = cross_modal_retrieval(z_te[a], labels, z_pr[b], ks=(1,))["R@1"]
            r_p1 = cross_modal_retrieval(z_te[a][p1_mask], labels[p1_mask], z_pr[b], ks=(1,))["R@1"]
            all_r1.append(r_all)
            p1_r1.append(r_p1)
            if a == "m1" or b == "m1":
                m1_r1.append(r_all)
            if a == "m3" or b == "m3":
                m3_r1.append(r_all)

    # Intra-modal k-NN preservation against clean geometry
    knn_vals = [
        intra_modal_knn_preservation(world["test_x"][m] - (world["cone_bias_m1"] if m == "m1" else 0.0), z_te[m], k=5, seed=seed)["knn_recall"]
        for m in mods
    ]

    out = {
        "overall_top1": float(np.mean(all_r1)),
        "phase1_retention_top1": float(np.mean(p1_r1)),
        "m1_cone_top1": float(np.mean(m1_r1)),
        "m3_distractor_top1": float(np.mean(m3_r1)),
        "knn_preservation": float(np.mean(knn_vals)),
        "ortho_error": float(store.orthogonality_error()),
        "total_l1_updates": float(store.total_l1_updates),
        "total_l2_updates": float(store.total_l2_updates),
        "active_update_ticks": float(store.active_update_ticks),
    }
    if hasattr(store, "prototype_diagnostics"):
        pd = store.prototype_diagnostics()
        out["active_prototypes"] = float(pd["active_prototypes"])
        out["mean_proto_cosine"] = float(pd["mean_proto_cosine"])
    return out


def _agg(rows: list[dict[str, float]]) -> dict[str, Any]:
    keys = [k for k in rows[0].keys() if isinstance(rows[0][k], (int, float, np.floating, np.integer))]
    summary: dict[str, Any] = {"n_seeds": len(rows)}
    for k in keys:
        vals = np.asarray([float(r[k]) for r in rows], dtype=np.float64)
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary[k] = {
            "mean": float(np.mean(vals)),
            "std": sd,
            "se": sd / float(np.sqrt(len(vals))),
        }
    summary["per_seed"] = rows
    return summary


def run_streaming_benchmark(seeds: list[int], total_ticks: int = 12000) -> dict[str, Any]:
    print(f"[Streaming] Running {total_ticks}-tick continual learning benchmark across {len(seeds)} seeds...")
    checkpoints = [total_ticks // 4, total_ticks // 2, (3 * total_ticks) // 4, total_ticks]

    condition_names = [
        "(a) No-ORTHO (cone collapse)",
        "(b) ORTHO without centering",
        "(c) ORTHO + centering (no co-loc)",
        "(d) ORTHO + center + co-loc (no consol)",
        "(d2) ORTHO + center + co-loc (naive_exp)",
        "(e) Full OrthoSphere-Online (prev_new)",
        "(f) Online GPA (SVD, zero replay)",
        "(g) Online Contrastive (InfoNCE, zero replay)",
    ]

    final_rows: dict[str, list[dict[str, float]]] = {name: [] for name in condition_names}
    traj_rows: dict[str, dict[str, list[dict[str, float]]]] = {
        name: {str(cp): [] for cp in checkpoints} for name in condition_names
    }
    raw_cone_cosines: list[float] = []

    for s in seeds:
        world = make_streaming_world(seed=s)
        raw_cone_cosines.append(world["raw_m1_cone_cosine"])
        stream = generate_tick_stream(world, total_ticks=total_ticks, seed=s)
        dims = world["dims"]

        def _make_store(cond: str):
            base = dict(
                sphere_dim=16,
                num_prototypes=24,          # Fits all 12 concepts across Phases 1-3; saturates in Phase 4!
                vigilance=0.70,
                proto_lr=0.05,
                align_lr=0.14,
                delta_floor=0.5,
                ortho_lr=0.5,
                ortho_steps=1,
                consolidation_ticks=150.0,
                centering_ema=0.01,
                centered_modalities=("m1",),
                coloc_threshold=0.5,
                init_mode="mub",
                seed=s,
            )
            if cond == "(a) No-ORTHO (cone collapse)":
                return OnlineConceptStore(dims, StreamingConfig(**base, use_ortho=False, use_centering=True, use_coloc_gating=True, use_novelty_consolidation=True, consolidation_mode="prev_new"))
            if cond == "(b) ORTHO without centering":
                return OnlineConceptStore(dims, StreamingConfig(**base, use_ortho=True, use_centering=False, use_coloc_gating=True, use_novelty_consolidation=True, consolidation_mode="prev_new"))
            if cond == "(c) ORTHO + centering (no co-loc)":
                return OnlineConceptStore(dims, StreamingConfig(**base, use_ortho=True, use_centering=True, use_coloc_gating=False, use_novelty_consolidation=True, consolidation_mode="prev_new"))
            if cond == "(d) ORTHO + center + co-loc (no consol)":
                return OnlineConceptStore(dims, StreamingConfig(**base, use_ortho=True, use_centering=True, use_coloc_gating=True, use_novelty_consolidation=False, consolidation_mode="none"))
            if cond == "(d2) ORTHO + center + co-loc (naive_exp)":
                return OnlineConceptStore(dims, StreamingConfig(**base, use_ortho=True, use_centering=True, use_coloc_gating=True, use_novelty_consolidation=True, consolidation_mode="naive_exp"))
            if cond == "(e) Full OrthoSphere-Online (prev_new)":
                return OnlineConceptStore(dims, StreamingConfig(**base, use_ortho=True, use_centering=True, use_coloc_gating=True, use_novelty_consolidation=True, consolidation_mode="prev_new"))
            if cond == "(f) Online GPA (SVD, zero replay)":
                return OnlineGPAStore(dims, sphere_dim=16, ema=0.015, use_centering=True, centering_ema=0.01, use_coloc_gating=True, coloc_threshold=0.5, seed=s)
            if cond == "(g) Online Contrastive (InfoNCE, zero replay)":
                return OnlineContrastiveStore(dims, sphere_dim=16, lr=0.035, temperature=0.15, queue_size=16, use_centering=True, centering_ema=0.01, use_coloc_gating=True, coloc_threshold=0.5, seed=s)
            raise ValueError(cond)

        for cond in condition_names:
            store = _make_store(cond)
            l1_at_p3 = 0.0
            for t, tick in enumerate(stream, start=1):
                store.step(
                    tick["obs"],
                    present_mask=tick["present"],
                    reliability_mask=tick["reliability"],
                    background_mean=None,
                )
                if t in checkpoints:
                    ev = _eval_store(store, world, seed=s)
                    if t == checkpoints[2]:
                        l1_at_p3 = ev["total_l1_updates"]
                    if t == checkpoints[3]:
                        ev["phase4_l1_churn"] = ev["total_l1_updates"] - l1_at_p3
                        final_rows[cond].append(ev)
                    traj_rows[cond][str(t)].append(ev)

        print(f"  Completed seed {s}")

    summary = {
        "total_ticks": total_ticks,
        "checkpoints": checkpoints,
        "raw_m1_cone_cosine_mean": float(np.mean(raw_cone_cosines)),
        "final": {k: _agg(v) for k, v in final_rows.items()},
        "trajectory": {
            k: {cp: _agg(vals) for cp, vals in cp_map.items()}
            for k, cp_map in traj_rows.items()
        },
    }

    print("\n=== Streaming 12,000-Tick Continual Ablation Summary (5 seeds) ===")
    for cond in condition_names:
        f = summary["final"][cond]
        print(
            f"  {cond:46s} | R@1={f['overall_top1']['mean']:.3f} | P1-Ret={f['phase1_retention_top1']['mean']:.3f} "
            f"| m1={f['m1_cone_top1']['mean']:.3f} | m3={f['m3_distractor_top1']['mean']:.3f} "
            f"| ortho={f['ortho_error']['mean']:.4f} | L1={f['total_l1_updates']['mean']:7.1f} "
            f"| P4-churn={f['phase4_l1_churn']['mean']:6.1f}"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OrthoSphere streaming continual learning benchmark.")
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds")
    parser.add_argument("--ticks", type=int, default=12000, help="Total streaming ticks")
    args = parser.parse_args()

    t0 = time.perf_counter()
    res = run_streaming_benchmark(list(range(int(args.seeds))), total_ticks=int(args.ticks))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "streaming_continual.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Done] Saved {out_path} in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
