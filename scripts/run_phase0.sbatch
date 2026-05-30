#!/bin/bash
# Canonical Phase 0 run on a GPU node: bf16 weights (handoff numerics) + full extraction
# (days + all 126 years) + the bilingual-competence gate. Produces results/phase0/*.
#
#   sbatch scripts/run_phase0.sbatch
#
# Prereq: scripts/build_gpu_env.sh has been run on a node with internet, and the Qwen3-1.7B
# weights are in .hf_cache (already downloaded on /p0, which compute nodes share).
#SBATCH --job-name=xling_phase0
#SBATCH --partition=a5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/phase0_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/phase0_%j.err

set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"
source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env-gpu"

export HF_HOME="$ROOT/.hf_cache"
export HF_HUB_OFFLINE=1        # weights are pre-cached on /p0; no network needed on the node
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd "$ROOT"

echo "host=$(hostname)  start=$(date '+%F %T')"
nvidia-smi -L 2>/dev/null | head -1
python -m src.run_phase0 --config configs/phase0_dev.yaml
echo "rc=$?  end=$(date '+%F %T')"
