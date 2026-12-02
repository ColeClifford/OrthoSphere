#!/usr/bin/env bash
# Setup isolated OrthoSphere environment under /data/orthosphere/ only.
# Strictly respects GPU safety: never kills or disturbs existing GPU jobs,
# installs CPU-safe wheels (CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS=cpu).
set -euo pipefail

ROOT="/data/orthosphere"
mkdir -p "$ROOT/env" "$ROOT/cache" "$ROOT/datasets" "$ROOT/code" "$ROOT/results" "$ROOT/hf_cache"

export HF_HOME="$ROOT/hf_cache"
export TORCH_HOME="$ROOT/hf_cache/torch"
export CUDA_VISIBLE_DEVICES=""
export JAX_PLATFORMS="cpu"

echo "=== Host Hardware ==="
nproc
free -h
df -h "$ROOT"

echo "=== GPU Status (read-only) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
else
  echo "nvidia-smi not available"
fi

echo "=== Creating isolated venv at $ROOT/env ==="
if [ ! -x "$ROOT/env/bin/python" ]; then
  python3 -m venv "$ROOT/env"
fi

PY="$ROOT/env/bin/python"
"$PY" --version
"$PY" -m pip install --upgrade pip wheel setuptools

echo "=== Installing CPU-safe scientific + frozen-encoder dependencies ==="
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch torchvision torchaudio

"$PY" -m pip install \
  "numpy>=1.26,<2.3" \
  "scipy>=1.11" \
  "scikit-learn>=1.4" \
  "jax[cpu]" \
  "timm>=1.0" \
  "transformers>=4.44" \
  "datasets>=2.20" \
  "huggingface_hub>=0.24" \
  "soundfile" \
  "librosa" \
  "Pillow" \
  "pyarrow" \
  "pytest" \
  "tqdm"

echo "=== Verifying isolated imports (CPU-safe) ==="
"$PY" -c '
import os, numpy, scipy, sklearn, jax, torch, timm, transformers, datasets
print("numpy:", numpy.__version__)
print("scipy:", scipy.__version__)
print("jax:", jax.__version__, "devices:", jax.devices())
print("torch:", torch.__version__, "cuda_visible:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("transformers:", transformers.__version__, "timm:", timm.__version__)
print("datasets:", datasets.__version__)
'
echo "=== Setup complete ==="
