#!/bin/bash
# Confirmatory EN-days elicitation diagnostic on the current dev model (Qwen3-1.7B instruct, bf16).
# Re-tests EN-day succession under raw-completion / alt-phrasing / chat-template elicitation and
# writes results/phase0/elicitation_diagnostic.md. Much cheaper than the full gate (~1 min).
#
#   sbatch scripts/diagnose_elicitation.sbatch
#
# Prereq: scripts/build_gpu_env.sh has been run; Qwen3-1.7B weights are in .hf_cache (shared /p0).
#SBATCH --job-name=xling_diag
#SBATCH --partition=a5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/diagnose_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/diagnose_%j.err

set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"
source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env-gpu"

export HF_HOME="$ROOT/.hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd "$ROOT"

echo "host=$(hostname)  start=$(date '+%F %T')"
nvidia-smi -L 2>/dev/null | head -1
python -m src.diagnose --config configs/phase0_dev.yaml
echo "rc=$?  end=$(date '+%F %T')"
