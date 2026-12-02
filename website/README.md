# OrthoSphere Interactive Project Page

A standalone, zero-build static project page for **OrthoSphere: Aligning Multiple Modalities by Rotating, Not Warping** (pure HTML, CSS, ES Modules, Canvas/SVG, and Three.js WebGL via `esm.sh`).

## Features

1. **Interactive 3D Unit Sphere Sandbox (`js/sphere3d.js`):**
   - Switch between **Unaligned**, **OrthoSphere (Rigid Rotation)** (exact quaternion SLERP with `k-NN = 1.000`, `0.000°` angle drift), and **Contrastive (Clay Warping)** (visibly stretched intra-modal neighborhood edges in vermilion).
   - **+ Hot-Plug 4th Modality** locks Modalities 1–3 (`Frozen Drift: 0.000`) and smoothly rotates only the 3D scanner into alignment.
   - **Online Step Scrubber (`t = 0 → 100%`)** animates tick-by-tick backprop-free local delta + 1-step cubic Newton–Schulz alignment.
   - Automatically upgrades to `data/sphere_real_demo.json` (real ModelNet40 embeddings projected onto $\mathbb{S}^2$) when present, falling back seamlessly to the mathematically genuine 4-modality `data/sphere_demo.json`.
2. **Live Theorem 1 Speed-Limit Simulator (`js/theorem1_sim.js`):**
   - Runs the actual rank-1 delta rule + 1-step cubic Newton–Schulz matrix recursion in $\mathbb{R}^{6 \times 6}$ with live Jacobi singular values over 200 adversarial or random steps, illustrating the exact $a = \frac{\eta}{1+\phi} \le \frac{1}{9}$ contraction threshold.
3. **Interactive RTX A6000 Benchmarks Explorer (`js/benchmarks.js`):**
   - Synced directly from `../results/gpu_*.json` into `data/benchmarks_bundle.json` (zero hand-typed numbers; strictly `mean ± SD`) across 6 interactive views: Geometry vs. Retrieval Trade-off (with the 54-config `OrthoSphere-Res` diagnostic), Unseen Indirect Bridge (`3D → Text`), Zero-Drift Hot-Plugging, 40-Class Replay-Free Streaming, Modality Scaling ($M = 2 \dots 32$), and GPU Speed & High-$d$ Scaling (`1,307×` 1-step NS vs. SVD at $d=512$).

## Sync Benchmark Data

Regenerate `data/benchmarks_bundle.json`, `data/sphere_demo.json`, and `orthosphere_paper.pdf` from the repository's verified results:

```bash
python3 website/scripts/sync_data.py
```

## Local Preview

ES modules and `fetch()` require serving over HTTP (not `file://`):

```bash
cd website
python3 -m http.server 8000
```

Then open <http://localhost:8000> in any modern browser.

## Deploying to GitHub Pages

No bundler or build step is required:

1. Push the repository to GitHub (or copy `website/` into a `gh-pages` branch / `docs/` folder).
2. In **Settings → Pages**, set the source to the branch/folder containing `index.html`.
3. Every asset (`styles.css`, `js/*.js`, `data/*.json`, `orthosphere_paper.pdf`) uses relative `./` paths and works at both root domains and project subpaths (`https://<user>.github.io/<repo>/`).
