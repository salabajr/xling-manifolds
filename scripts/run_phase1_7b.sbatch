#!/bin/bash
# Phase 1 (H1) CONFIRMATORY run: Qwen2.5-7B-Instruct + plain extraction (configs/phase1_7b.yaml).
# Tests the pre-registered endpoint (days held-out RSA >= 0.50 AND p < 0.001). ~20 min (extraction
# ~15 min + analysis ~4 min). Prereq: weights in .hf_cache (scripts/_download_7b.sh).
#   sbatch scripts/run_phase1_7b.sbatch
#SBATCH --job-name=xling_phase1_7b
#SBATCH --partition=a5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/phase1_7b_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/phase1_7b_%j.err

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
python -m src.run_phase1 --config configs/phase1_7b.yaml
echo "rc=$?  end=$(date '+%F %T')"
