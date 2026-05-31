#!/bin/bash
# GPU job #1: re-validate the Phase-0 gate on the Phase-1 dev model (Qwen3-1.7B-Base + plain prompts).
# Confirms all 4 cells (days/years × EN/ZH) pass before Phase 1; also the first real exercise of the
# nnsight backend. Writes results/phase0_base/sanity_report.md.
#   sbatch scripts/run_gate_base.sbatch
#SBATCH --job-name=xling_gate_base
#SBATCH --partition=a5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/gate_base_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/gate_base_%j.err

set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"
source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env-gpu"
export HF_HOME="$ROOT/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$ROOT"
echo "host=$(hostname)  start=$(date '+%F %T')"; nvidia-smi -L 2>/dev/null | head -1
python -m src.sanity --config configs/phase0_base.yaml
echo "rc=$?  end=$(date '+%F %T')"
