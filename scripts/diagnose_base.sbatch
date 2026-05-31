#!/bin/bash
# 1-minute check: is base+plain EN-days a phrasing artifact? Compares raw "Tomorrow is" vs the
# natural "The day after Monday is" on Qwen3-1.7B-Base (chat mode auto-skips: base has no template).
# Writes results/phase0_base/elicitation_diagnostic.md.
#   sbatch scripts/diagnose_base.sbatch
#SBATCH --job-name=xling_diag_base
#SBATCH --partition=a5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/diag_base_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/diag_base_%j.err

set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"
source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env-gpu"
export HF_HOME="$ROOT/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$ROOT"
echo "host=$(hostname)  start=$(date '+%F %T')"; nvidia-smi -L 2>/dev/null | head -1
python -m src.diagnose --config configs/phase0_base.yaml
echo "rc=$?  end=$(date '+%F %T')"
