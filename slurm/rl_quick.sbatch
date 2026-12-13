#!/bin/bash
# RL test on SFT models that already exist on this account: the balanced depth-8
# SFT trained with three data orders (slurm/d8_sft_seeds.sbatch), whose scores
# before RL are in results/cluster_seeds/. Fixed RL stage, 1e7 math + 1e7 code tokens
# (about 0.3% of B for a d8), then the official evaluation. One GPU per model.
#
# Build the fixed RL problems once, on the login node (CPU, a few minutes):
#   python -m scripts.prepare_data --rl
# then:
#   sbatch slurm/rl_quick.sbatch
#
#SBATCH --job-name=rl_quick
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export UV_CACHE_DIR="/scratch/$USER/uv-cache"
export OMP_NUM_THREADS=8
source .venv/bin/activate

TAGS=(d8_balanced_s1 d8_balanced_s2 d8_balanced_s3)
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}
OUT="results/rl_quick/$TAG"
mkdir -p "$OUT"
python -m scripts.chat_rl --model-tag=$TAG --math-tokens 1e7 --code-tokens 1e7 2>&1 | tee "$OUT/rl.log" | grep -v "^step"
python -m scripts.evaluate --model rl:$TAG --output "$OUT/validation.json" \
    --save-outputs "$OUT/validation_outputs.jsonl" 2>&1 | tee "$OUT/evaluation.log" | tail -12
