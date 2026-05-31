#!/bin/bash
# CPU-only validation of the Phase 1 edits (dual ridge, per-concept positions, null cap) before
# spending GPU: runs the mock Phase 1 end-to-end + the align unit tests.
#   sbatch scripts/validate_phase1.sbatch
#SBATCH --job-name=xling_val_p1
#SBATCH --partition=a5000
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/val_p1_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/val_p1_%j.err

set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"
source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env"
NT=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMEXPR_NUM_THREADS=$NT
cd "$ROOT"
echo "host=$(hostname) start=$(date '+%T')"
python -m src.run_phase1 --config configs/phase1_mock.yaml ; echo "MOCK_RC=$?"
python -m pytest tests/test_align.py tests/test_models_extract.py -q -p no:cacheprovider ; echo "ALIGN_RC=$?"
echo "end=$(date '+%T')"
