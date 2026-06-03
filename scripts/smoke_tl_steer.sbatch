#!/bin/bash
#SBATCH --job-name=xling_tlsmoke
#SBATCH --partition=a5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/p0/user/nathanwei/xling-manifolds/logs/tlsmoke_%j.out
#SBATCH --error=/p0/user/nathanwei/xling-manifolds/logs/tlsmoke_%j.err
set -uo pipefail
ROOT=/p0/user/nathanwei/xling-manifolds
mkdir -p "$ROOT/logs"; source /p0/user/nathanwei/miniconda3/etc/profile.d/conda.sh
conda activate "$ROOT/.conda-env-gpu"
export HF_HOME="$ROOT/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$ROOT"
python - <<'PY'
import torch
from src import models
h = models.load_model({"name":"Qwen/Qwen3-1.7B","revision":"70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                       "backend":"transformer_lens","dtype":"bf16","device":"cuda","tl_process_weights":False})
tok = h.target_token_ids(" Tuesday")[0]
WU = h.model.W_U[:, tok].detach().float().cpu().numpy()   # unembed dir for the token
prompt = "My favorite day of the week is"
base = h.get_logits(prompt)[tok].item()
steered = h.run_with_steering(prompt, WU, layer=14, coefficient=6.0, position_spec="all")[tok].item()
print(f"TL_SMOKE base={base:.3f} steered={steered:.3f} delta={steered-base:.3f}")
print("TL_STEER_OK" if steered > base + 1e-2 else "TL_STEER_FAIL")
PY
echo "rc=$?"
