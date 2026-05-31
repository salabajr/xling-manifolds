#!/bin/bash
# GPU job #2: the Phase 1 (H1) shared-geometry pipeline on Qwen3-1.7B-Base + plain prompts.
# Run ONLY after run_gate_base.sbatch passes all 4 cells AND preconditions are set in phase1_dev.yaml.
# Writes results/phase1/{h1_report.md, h1_metrics.csv, figures/*} + manifest.
#   sbatch scripts/run_phase1.sbatch
#SBATCH --job-name=xling_phase1
#SBATCH --partition=a5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/phase1_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/phase1_%j.err

set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"
source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env-gpu"
export HF_HOME="$ROOT/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# Cap BLAS/OMP threads to the allocation so numpy doesn't spawn 64 threads and thrash on a node
# shared with other jobs (the analysis phase is matmul/SVD-heavy; uncapped threads -> ~10x slowdown).
NT=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMEXPR_NUM_THREADS=$NT VECLIB_MAXIMUM_THREADS=$NT
cd "$ROOT"
echo "host=$(hostname)  start=$(date '+%F %T')"; nvidia-smi -L 2>/dev/null | head -1
python -m src.run_phase1 --config configs/phase1_dev.yaml
echo "rc=$?  end=$(date '+%F %T')"
