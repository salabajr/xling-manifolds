#!/bin/bash
# Unit tests on a compute node (CPU-only; no model loads, just mock/synthetic numpy/torch-CPU).
# Keeps CPU-heavy work off the shared login node.
#   sbatch scripts/run_tests.sbatch
#SBATCH --job-name=xling_tests
#SBATCH --partition=a5000
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/tests_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/tests_%j.err

set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"
source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env"
cd "$ROOT"
echo "host=$(hostname)  start=$(date '+%F %T')"
python -m pytest tests/ -p no:cacheprovider -v
echo "PYTEST_RC=$?  end=$(date '+%F %T')"
