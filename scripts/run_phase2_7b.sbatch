#!/bin/bash
# Phase 2 (H2) HEADLINE: cross-lingual steering on Qwen2.5-7B-Instruct (layer 19), years vs days,
# both directions, coef sweep, full control suite. Writes results/phase2/. ~40 min.
#SBATCH --job-name=xling_phase2_7b
#SBATCH --partition=a5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/phase2_7b_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/phase2_7b_%j.err
set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"; source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env-gpu"
export HF_HOME="$ROOT/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
NT=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMEXPR_NUM_THREADS=$NT VECLIB_MAXIMUM_THREADS=$NT
cd "$ROOT"
echo "host=$(hostname)  start=$(date '+%F %T')"; nvidia-smi -L 2>/dev/null | head -1
python -m src.run_phase2 --config configs/phase2_7b.yaml
echo "rc=$?  end=$(date '+%F %T')"
