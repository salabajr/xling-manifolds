#!/bin/bash
# CPU-only Phase 3 validation: mock head-to-head pipeline + steer/spherical unit tests.
#SBATCH --job-name=xling_val_p3
#SBATCH --partition=a5000
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/val_p3_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/val_p3_%j.err
set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"; source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env"
NT=${SLURM_CPUS_PER_TASK:-4}; export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
cd "$ROOT"; echo "host=$(hostname) start=$(date '+%T')"
python -m src.run_phase3 --config configs/phase3_mock.yaml ; echo "MOCK_RC=$?"
python -m pytest tests/test_spherical.py tests/test_steer.py -q -p no:cacheprovider ; echo "TEST_RC=$?"
echo "end=$(date '+%T')"
