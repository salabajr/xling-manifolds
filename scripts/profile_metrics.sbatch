#!/bin/bash
# CPU-only profiler for the Phase-1 analysis hot path (#3). No model load.
#SBATCH --job-name=xling_prof
#SBATCH --partition=a5000
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/prof_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/prof_%j.err

set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"
source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env"
NT=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMEXPR_NUM_THREADS=$NT
cd "$ROOT"
echo "host=$(hostname) start=$(date '+%T')"
python scripts/profile_metrics.py
echo "PROF_RC=$? end=$(date '+%T')"
