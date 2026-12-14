#!/bin/bash
# How much of the final score is SFT noise? Same pretrained checkpoint as the submitted
# model (base:d16_final, step 12320, from final_run.sbatch), same SFT command as
# project/runner.py, only the order of the SFT data changes (--data-seed; the submitted
# model used the default order, 42). These runs are exploration: they are not in the
# lineage of the submitted weights. One array task per seed, 1 GPU each.
#
#   sbatch slurm/d16_sft_seeds.sbatch
#
#SBATCH --job-name=d16_seeds
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                 # Kuma allows at most 8 cores per GPU
#SBATCH --mem=40G                         # at most 5.9 GB per core
#SBATCH --time=01:30:00
#SBATCH --array=1-4
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/final_cache"     # where final_run.sbatch put the d16 base checkpoint
export UV_CACHE_DIR="/scratch/$USER/uv-cache"
export OMP_NUM_THREADS=8
source .venv/bin/activate

SEED=$SLURM_ARRAY_TASK_ID
TAG=d16_final_s${SEED}                                     # never d16_final: that is the submitted model
OUT="results/d16_sft_seeds/$TAG"
[[ -f "$OUT/validation.json" ]] && { echo "$TAG already done"; exit 0; }
mkdir -p "$OUT"

# Same arguments as stage 5 of project/runner.py (see results/d16_final/recipe.json),
# plus --data-seed and --output-tag.
python -m scripts.chat_sft --source=base --model-tag=d16_final --model-step=12320 --output-tag=$TAG \
    --mixture=gsm8k:24,mbpp:64,tinygsm:0.5,metamathqa:1,magicoder:1,smoltalk:0.1 --data-seed=$SEED \
    --num-iterations=400 --batch-size=128 --device-batch-size=16 --max-seq-len=1024 --init-lr-frac=0.2 \
    --val-every=-1 --save-every=-1 --eval-tokens=1048576 --device-type=cuda 2>&1 | tee "$OUT/chat_sft.log" | tail -5
python -m scripts.evaluate --model sft:$TAG --output "$OUT/validation.json" \
    --save-outputs "$OUT/validation_outputs.jsonl" --batch-size 64 --device-type=cuda \
    2>&1 | tee "$OUT/evaluation.log" | grep "FINAL SCORE"
