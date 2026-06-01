#!/bin/bash
# Phase 1 COMPARISON run: instruct + plain extraction (configs/phase1_instruct.yaml).
# Pair with run_phase1.sbatch (base+plain) to compare EN day-map geometry base-vs-instruct at 1.7B.
#   sbatch scripts/run_phase1_instruct.sbatch
#SBATCH --job-name=xling_phase1_inst
#SBATCH --partition=a5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/phase1_inst_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/phase1_inst_%j.err

set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"
source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env-gpu"
export HF_HOME="$ROOT/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
NT=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMEXPR_NUM_THREADS=$NT VECLIB_MAXIMUM_THREADS=$NT
cd "$ROOT"
echo "host=$(hostname)  start=$(date '+%F %T')"; nvidia-smi -L 2>/dev/null | head -1
python -m src.run_phase1 --config configs/phase1_instruct.yaml
echo "rc=$?  end=$(date '+%F %T')"
