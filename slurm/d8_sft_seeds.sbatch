#!/bin/bash
# How much does the SFT outcome vary? Same pretrained d8 checkpoint (from
# d8_balanced_l40s.sbatch), first and balanced SFT mixtures, 5 data orders each
# (--data-seed; 42 is the default order). Also checks the FLOP estimates of the
# ORIGINAL nanochat/gpt.py (before Marie's change) on this GPU.
#
#   sbatch slurm/d8_sft_seeds.sbatch
#
#SBATCH --job-name=d8_seeds
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export UV_CACHE_DIR="/scratch/$USER/uv-cache"
export OMP_NUM_THREADS=8
source .venv/bin/activate
REPO="$PWD"

# 1. check_flops with the original gpt.py of the starter code (commit a9f52bf)
ORIG="/scratch/$USER/starter_gpt_check"
rm -rf "$ORIG" && git worktree prune
git worktree add --detach "$ORIG" a9f52bf
(cd "$ORIG" && python -m scripts.check_flops --depth 8 --max-seq-len 1024 \
    && python -m scripts.check_flops --depth 12 --max-seq-len 1024) 2>&1 | tee "$REPO/results/check_flops_original_gpt.log" || true
git worktree remove --force "$ORIG"

# 2. SFT data-order seeds on the same base checkpoint
BASE=d8_h100   # pretrained by d8_balanced_l40s.sbatch (named before we moved to L40S)
declare -A MIX=( [first]="gsm8k:8,mbpp:16,tinygsm:1,metamathqa:0.5,magicoder:1,smoltalk:0.1"
                 [balanced]="gsm8k:24,mbpp:64,tinygsm:0.5,metamathqa:1,magicoder:1,smoltalk:0.1" )
declare -A STEPS=( [first]=200 [balanced]=400 )
declare -A LR=( [first]=0.8 [balanced]=0.2 )
for name in first balanced; do
  for seed in 42 1 2 3 4; do
    [[ "$name" == balanced && "$seed" == 42 ]] && continue   # already in results/d8_h100_sft_balanced
    TAG=d8_${name}_s${seed}
    OUT="results/cluster_seeds/$TAG"
    [[ -f "$OUT/validation.json" ]] && continue                # resume-safe
    mkdir -p "$OUT"
    python -m scripts.chat_sft --source=base --model-tag=$BASE --model-step=4000 --output-tag=$TAG \
        --mixture=${MIX[$name]} --data-seed=$seed \
        --num-iterations=${STEPS[$name]} --init-lr-frac=${LR[$name]} --batch-size=128 --device-batch-size=32 \
        --max-seq-len=1024 --eval-tokens=32768 --val-every=-1 --save-every=-1 2>&1 | tail -5
    python -m scripts.evaluate --model sft:$TAG --output "$OUT/validation.json" \
        --save-outputs "$OUT/validation_outputs.jsonl" 2>&1 | tee "$OUT/evaluation.log" | grep "FINAL SCORE"
  done
done
