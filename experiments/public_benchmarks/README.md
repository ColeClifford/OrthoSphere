# Public Multimodal Benchmarks for OrthoSphere

Reproducible extraction and 5-seed evaluation scripts for two complementary open,
non-gated public multimodal benchmarks using frozen independently pretrained
foundation backbones.

## Benchmark Suites

### Suite A: Flickr8k-Audio (`flickr8k_audio`, $M = 3$)
- **Dataset:** `deep9539/flickr-audio-image` (open HuggingFace Parquet; Flickr8k
  photographs + written captions + Harwath & Glass spoken audio captions).
- **Split:** 2,000 train / 1,000 held-out test unique 1-to-1 paired `(image, audio, text)` triplets.
- **Frozen Pretrained Backbones (independent single-modality pretraining, zero shared CLIP):**
  - `image`: `facebook/dinov2-small` (384D)
  - `audio`: `openai/whisper-base` encoder-only masked mean pool (512D)
  - `text`: `BAAI/bge-small-en-v1.5` (384D)
- **Shared Hypersphere:** $\mathbb{S}^{511}$ ($d = 512$, native dimensions, zero PCA).

### Suite B: ModelNet40-4Mod (`modelnet40_4mod`, $M = 4$)
- **Dataset:** `jxie/modelnet40-2048` (open HuggingFace Parquet; 40 3D CAD object classes).
- **Split:** 2,400 train / 1,200 test stratified across all 40 classes.
- **Frozen Pretrained Backbones (4 distinct architectures & modalities):**
  - `rgb`: 3-view Lambertian-shaded renders $\to$ `facebook/dinov2-small` (384D)
  - `depth`: 3-view orthogonal z-buffer depth maps $\to$ `timm/resnet34` (512D)
  - `pointcloud`: 2,048 raw XYZ points $\to$ pure-PyTorch `BAAI/Uni3D` (`uni3d-ti`, 192D pre-projection backbone)
  - `text`: 8-template class prompt ensemble $\to$ `BAAI/bge-small-en-v1.5` (384D)
- **Shared Hypersphere:** $\mathbb{S}^{511}$ ($d = 512$, native dimensions, zero PCA).

## Single-Command Reproduction

```bash
# 1. Setup isolated environment (CPU-safe by default; never disturbs occupied GPUs)
bash experiments/public_benchmarks/setup_gpu_env.sh

# 2. Extract and cache frozen embeddings once
/data/orthosphere/env/bin/python experiments/public_benchmarks/extract_flickr8k_audio.py \
  --n-train 2000 --n-test 1000 --out /data/orthosphere/cache/flickr8k_audio.npz

/data/orthosphere/env/bin/python experiments/public_benchmarks/extract_modelnet40.py \
  --n-train 2400 --n-test 1200 --out /data/orthosphere/cache/modelnet40_4mod.npz

# 3. Run full 5-seed evaluations (all 13 methods + indirect bridge + hot-plug + continual streaming)
/data/orthosphere/env/bin/python experiments/public_benchmarks/run_public_benchmarks.py \
  --cache /data/orthosphere/cache/flickr8k_audio.npz \
  --orthosphere-src src \
  --out results/public_flickr8k_audio.json

/data/orthosphere/env/bin/python experiments/public_benchmarks/run_public_benchmarks.py \
  --cache /data/orthosphere/cache/modelnet40_4mod.npz \
  --orthosphere-src src \
  --out results/public_modelnet40_4mod.json
```
