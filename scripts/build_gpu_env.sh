#!/usr/bin/env bash
# One-time builder for the GPU conda env (.conda-env-gpu) with CUDA torch + the Phase 0 stack.
# RUN ON A NODE WITH INTERNET (e.g. the login/head node) — compute nodes are often firewalled.
# The a5000 (Ampere, sm_86) cards work with the cu124 wheels. Idempotent (skips if already built).
set -euo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
ENV="$ROOT/.conda-env-gpu"
source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh

if [ -f "$ENV/.ready" ]; then
  echo "GPU env already built at $ENV"; exit 0
fi
conda create -p "$ENV" python=3.11 pip -y
"$ENV/bin/pip" install --no-input torch --index-url https://download.pytorch.org/whl/cu124
"$ENV/bin/pip" install --no-input \
  "transformers>=4.51" tokenizers accelerate safetensors huggingface_hub \
  numpy scipy pyyaml pandas wandb einops jaxtyping transformer_lens nnsight pytest matplotlib
"$ENV/bin/python" -c "import torch, transformer_lens, transformers; \
  print('torch', torch.__version__, 'cuda_build', torch.version.cuda); \
  print('transformer_lens', __import__('importlib.metadata',fromlist=['version']).version('transformer-lens'))"
touch "$ENV/.ready"
echo "GPU env ready at $ENV"
