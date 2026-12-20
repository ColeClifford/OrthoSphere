# OrthoSphere: Aligning Multiple Modalities by Rotating, Not Warping

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![Interactive Project Page](https://img.shields.io/badge/Project%20Page-Interactive%203D-009E73.svg)](https://coleclifford.github.io/OrthoSphere/)

**OrthoSphere** aligns frozen vision, audio, text, and 3D encoders onto one shared hypersphere by rotating each space rigidly—or projecting orthogonally onto a lower-dimensional sphere—instead of warping it with unconstrained heads. Because every retained subspace stays an exact rigid rotation, original neighborhoods stay intact, new sensors plug in with **0.0% drift** on existing anchors, and online alignment runs without backpropagation, replay buffers, or SVDs.

![OrthoSphere: Aligning modalities by rotating rigid globes instead of warping soft clay](website/social/orthosphere_social_card.png)

---

## Installation & 5-Second Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run the <5s CPU quickstart (Wide-QR + hot-plugging + zero-SVD CumNS + 1-step NS + Theorem 1)
JAX_PLATFORMS=cpu python examples/quickstart.py

# Run unit tests (19 tests covering losses, MUBs, Wide-QR, CumNS, baselines, streaming)
JAX_PLATFORMS=cpu pytest
```

Minimal Python API example:

```python
from orthosphere import OrthoSphereAligner, OrthoSphereConfig, OnlineLocalConfig

# Offline Wide Stiefel (d < d_m) with O(M) shared-centroid invariance + SUSReg
aligner = OrthoSphereAligner({"vision": 768, "audio": 768, "text": 768}, sphere_dim=256, parameterization="qr")
aligner.fit_offline(train_embeddings, cfg=OrthoSphereConfig(steps=400, uniformity_weight=0.35))

# Zero-drift hot-plugging of a 4th modality onto frozen anchors
aligner.add_modality("pointcloud", 384)
aligner.fit_offline(all_embeddings, frozen_modalities=("vision", "audio", "text"))

# Zero-backprop, zero-SVD streaming alignment (stateful CumNS or stateless 1-step NS)
stream = OrthoSphereAligner({"vision": 768, "audio": 768, "text": 768}, sphere_dim=256, parameterization="soft")
stream.fit_online_local(train_embeddings, cfg=OnlineLocalConfig(rule="cum_ns", cum_ns_period=32))
```

---

## Core Idea: When to Rotate vs. When to Warp

Unconstrained contrastive heads (CLIP, CentroBind, MLPs) excel at static offline search over paired image–text corpora by deliberately squashing modality-specific nuisance variation — at the cost of erasing **30–60%** of each frozen encoder's original local $k$-NN neighborhoods and requiring backpropagation over paired negative batches. **OrthoSphere** addresses the five regimes where rigid or wide-Stiefel projections are decisively stronger:

1. **Unseen Indirect Bridging** — aligning senses that never co-occurred during training (e.g., 3D point clouds and text bridged only through depth, or audio and video bridged through text).
2. **Zero-Drift Modular Hot-Plugging** — adding an $(M+1)$-th sensor onto frozen base anchors with exact **$0.0\%$ coordinate drift** to existing representations and downstream classifiers.
3. **Preserving Within-Modality Geometry** — full rigid rotations preserve exact **$1.000$ $k$-NN** and **100% of raw linear-probe accuracy**, while wide Stiefel projections ($d < d_m$) discard orthogonal nuisance directions yet remain exact Euclidean isometries inside the retained $d$-dimensional semantic subspace.
4. **Backprop-Free, Replay-Free, Zero-SVD Continual Streaming** — two provably stable zero-SVD streaming regimes:
   - **Stateless `OrthoSphere-Online`** ($0\,$MB auxiliary state): local leave-one-out delta step + 1-step cubic Newton–Schulz ($0.050\,$ms on RTX A6000, $1{,}307\times$ faster than SVD), with an exact infinite-horizon stability threshold **$a = \frac{\eta}{1+\phi} \le \frac{1}{9}$** (Theorem 1).
   - **Stateful `OrthoSphere-CumNS` / `CumNS-EMA`**: Hebbian cross-covariance with scale-adaptive persistent ridge ($\widehat{C}_{t,m} = C_{t,m} + \gamma_{\mathrm{rel}}\|C_{t,m}\|_F R_{t,m}$) and periodic zero-SVD quintic–cubic polar extraction ($9\text{q}+4\text{c}$), proving a $10^{-5}$ spectral cutoff and fixed-anchor consistency (Proposition 1).
5. **$O(M)$ Scaling** — strictly linear parameter and alignment scaling across $M = 2\text{--}32+$ partially observed sensors.

---

## Headline Verified Results (RTX A6000, Strict FP32, $n = 5$ Seeds)

All numbers below are taken directly from [`paper/main.pdf`](paper/main.pdf) and the raw JSON logs in [`results/`](results/).

### 1. Offline Full-Split Pretrained Benchmarks (Single Validation-Selected $d^* = 256, \lambda^* = 0.35$)

| Benchmark | Method | Direct Metric | Downstream Probe | Unseen Bridge | Frozen Hot-Plug | $k$-NN |
|---|---|---:|---:|---:|---:|---:|
| **Flickr8k-Large** ($M=3$) | CLIP-Shared ($d=256$) | **0.274 ± .003** | 0.153 ± .001 | 0.083 / 0.090 | **0.181 ± .004** | 0.416 |
| *(DINOv2-L, Whisper-S, BGE-L)* | **OrthoSphere (Rigid Full)** | 0.174 ± .001 | 0.091 ± .000 | 0.029 / 0.044 | 0.082 ± .002 | **1.000** |
| | **OrthoSphere-Wide-QR ($d=256$)** | 0.234 ± .001 | **0.154 ± .001** | **0.090** / 0.085 | 0.150 ± .004 | 0.413 |
| | **OrthoSphere-Wide-NCE ($d=256$)** | 0.262 ± .002 | 0.141 ± .001 | 0.065 / 0.077 | **0.171 ± .005** | 0.476 |
| **ModelNet40-Full** ($M=4$) | CLIP-Shared ($d=256$) | **0.887 ± .002** | 0.877 ± .002 | 0.830 ± .013 | 0.825 ± .005 | 0.632 |
| *(DINOv2-B, ConvNeXt-T, Uni3D-S, BGE-B)* | **OrthoSphere (Rigid Full)** | 0.770 ± .002 | **0.883 ± .000** | 0.901 ± .001 | **0.903 ± .003** | **1.000** |
| | **OrthoSphere-Wide-NCE ($d=256$)** | **0.890 ± .001** | **0.882 ± .001** | 0.839 ± .017 | 0.875 ± .009 | 0.681 |
| **VGGSound** ($M=3$, 306 classes) | CLIP-Shared ($d=256$) | 0.393 ± .007 | 0.410 ± .003 | 0.074 ± .003 | **0.392 ± .013** | 0.486 |
| *(DINOv2-B, AST, BGE-B)* | **OrthoSphere (Rigid Full)** | **0.418 ± .006** | **0.428 ± .000** | **0.102 ± .004** | **0.408 ± .015** | **1.000** |
| | **OrthoSphere-Wide-QR ($d=256$)** | **0.422 ± .007** | 0.403 ± .005 | **0.101 ± .006** | **0.409 ± .009** | 0.604 |

*Metrics: Flickr8k Direct R@1 / Sem@5 / Bridge A→I & I→A; ModelNet40 Direct ZS@1 / Lin. Probe (raw = 0.883) / Bridge 3D→T / Hot-Plug 3D; VGGSound Direct ZS@1 / Lin. Probe (raw = 0.428) / Bridge A↔V / Hot-Plug A. Fine-tuning base heads during hot-plugging drops base accuracy by −11.3 to −19.9 pp.*

### 2. Asynchronous 80%-Unlabeled, 20%-Distractor Streaming (Byte-Matched State, Strict FP32)

| Stream | Method (Oracle-Free `no-gt` / Exact `gesvd` Ref.) | State | Primary Metric | Stiefel Error | Wall Time |
|---|---|---:|---:|---:|---:|
| **ModelNet40-Full** (8×5 tasks) | Contr.-AdamW (Res.256, `no-gt`) | 2.62 MB | 0.448 ± .037 ZS@1 | $3.5{\times}10^6$ | 21.2 s |
| | **CumNS (Wide $d=256$, `no-gt`)** | 2.62 MB | **0.688 ± .031 ZS@1** | **$3.4{\times}10^{-10}$** | **2.6 s** |
| | Online-GPA (`gesvd`, $d=256$, `meta`) | 2.62 MB | 0.693 ± .027 ZS@1 | $1.3{\times}10^{-9}$ | 11.3 s |
| | **CumNS (Wide $d=256$, `meta`)** | 2.62 MB | **0.693 ± .028 ZS@1** | **$3.4{\times}10^{-10}$** | **2.4 s** (`4.7×` faster) |
| **Flickr8k-Large** (1-pass) | Contr.-AdamW (Res.256, `no-gt`) | 2.75 MB | 0.080 ± .008 R@1 | $1.1{\times}10^6$ | 7.93 s |
| | **CumNS (Wide $d=256$, `no-gt`)** | 2.75 MB | **0.110 ± .003 R@1** | **$4.6{\times}10^{-10}$** | **1.52 s** |
| | Online-GPA (`gesvd`, $d=256$, `meta`) | 2.75 MB | 0.112 ± .001 R@1 | $1.5{\times}10^{-9}$ | 5.52 s |
| | **CumNS (Wide $d=256$, `meta`)** | 2.75 MB | 0.112 ± .002 R@1 | **$4.5{\times}10^{-10}$** | **1.41 s** (`3.9×` faster) |
| **VGGSound** (1-pass) | Contr.-AdamW (Res.256, `no-gt`) | 2.25 MB | 0.160 ± .014 ZS@1 | $9.6{\times}10^4$ | 3.24 s |
| | **CumNS (Wide $d=256$, `no-gt`)** | 2.25 MB | **0.253 ± .014 ZS@1** | **$4.1{\times}10^{-10}$** | **0.61 s** |
| | Online-GPA (`gesvd`, $d=768$, `meta`) | 6.75 MB | 0.264 ± .017 ZS@1 | $1.0{\times}10^{-8}$ | 7.02 s |
| | **CumNS (Full $d=768$, `meta`)** | 6.75 MB | **0.265 ± .016 ZS@1** | **$1.1{\times}10^{-9}$** | **0.84 s** (`8.4×` faster) |

*At Full dimension ($d \in \{768, 1024\}$), `CumNS` runs `8.4–9.3×` faster end-to-end than exact strict-FP32 `gesvd` SVD (`21.9–27.2×` per single call) with `3.3–15.2×` tighter orthogonality error; under mid-stream sensor rotation, `CumNS-EMA` leads drift-aware sliding-window replay (`SW-256`) by `+5.3–6.3 pp` at every checkpoint.*

---

## Repository Structure

| Path | Contents |
|---|---|
| [`src/orthosphere/`](src/orthosphere/) | Standalone JAX/NumPy library (`align.py`, `loss.py`, `mub.py`, `streaming.py`, `baselines.py`, `metrics.py`) |
| [`examples/quickstart.py`](examples/quickstart.py) | Self-contained `<5 s` CPU walkthrough (Wide-QR, hot-plugging, CumNS, 1-step NS, Theorem 1) |
| [`tests/test_orthosphere.py`](tests/test_orthosphere.py) | Unit test suite verifying quantiles, MUBs, Stiefel retractions, `CumNS`, baselines, and streaming |
| [`experiments/`](experiments/) | Reproducible scripts for theory verification (`verify_theory.py`), synthetic/streaming suites (`run_synthetic.py`, `run_streaming.py`), and public GPU benchmarks (`public_benchmarks/`) |
| [`results/`](results/) | Complete verified multi-seed JSON outputs (`synthetic_*.json`, `streaming_continual.json`, `public_*.json`, `gpu_*.json`, `verify_theory_adversarial.json`) |
| [`paper/`](paper/) | LaTeX manuscript (`main.tex`, `main.pdf`, `Makefile`, and `scripts/make_figures.py` auto-generating all tables & PDF figures from `results/*.json`) |
| [`website/`](website/) | Zero-build static interactive project page ([live site](https://coleclifford.github.io/OrthoSphere/)): Three.js 3D unit sphere, live Theorem 1 speed-limit simulator, 6-tab benchmark explorer, and `website/social/` animations |

---

## Reproducing Paper Results, Figures, and Website

```bash
# 1. Verify Theorem 1, Proposition 1 (fp64/fp32 CumNS), Lemma 1, Corollary 1, and MUB identities
JAX_PLATFORMS=cpu python experiments/verify_theory.py

# 2. Controlled synthetic suite (Exps 1-5, 5 seeds) & 12k-tick streaming hygiene ablation (5 seeds)
JAX_PLATFORMS=cpu python experiments/run_synthetic.py --exps 1 2 3 4 5 --seeds 5
JAX_PLATFORMS=cpu python experiments/run_streaming.py --seeds 5 --ticks 12000

# 3. Public foundation-backbone benchmarks (Flickr8k-Large, ModelNet40-Full, VGGSound)
#    See experiments/public_benchmarks/README.md for dataset extraction & GPU scripts.

# 4. Regenerate all LaTeX tables & vector PDF figures from results/*.json, compile, and sync PDF
python paper/scripts/make_figures.py
make -C paper all

# 5. Preview the interactive project page locally
python -m http.server 8000 --directory website
```

---

## Citation

If you use OrthoSphere in your research, please cite:

```bibtex
@article{orthosphere2026,
  title   = {OrthoSphere: Aligning Multiple Modalities by Rotating, Not Warping},
  author  = {Cole Clifford},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/ColeClifford/OrthoSphere}
}
```

## License

Released under the [MIT License](LICENSE).
