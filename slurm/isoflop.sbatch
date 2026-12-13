#!/bin/bash
# Model size at a fixed pretraining compute ("isoFLOP" study).
# Each array task pretrains one depth with the same pretraining FLOPs, then runs the
# balanced SFT and the official evaluation. One GPU per task, 3 tasks in parallel.
#
#   sbatch slurm/isoflop.sbatch                                  # level 1: 2.5e17 pretraining FLOPs
#   sbatch --export=ALL,PRETRAIN_FLOPS=5e17 slurm/isoflop.sbatch  # level 2
#
# Steps are computed from the FLOPs per token of the project (Section 3 of the statement):
#   N = 12 n d^2 + V d,  F = 6 N + 12 n d T,  d = 64 n, V = 32768, T = 1024
# and check_flops verifies the estimate for each depth before training.
#
#SBATCH --job-name=isoflop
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

DEPTHS=(8 12 16)
DEVICE_BATCH=(32 32 16)          # d16 with a smaller micro-batch to fit in 48 GB; total batch stays 128
DEPTH=${DEPTHS[$SLURM_ARRAY_TASK_ID]}
DBS=${DEVICE_BATCH[$SLURM_ARRAY_TASK_ID]}
PRETRAIN_FLOPS=${PRETRAIN_FLOPS:-2.5e17}
STEPS=$(python - "$DEPTH" "$PRETRAIN_FLOPS" <<'PY'
import sys
n, C = int(sys.argv[1]), float(sys.argv[2])
d, V, T, tokens_per_step = 64 * n, 32768, 1024, 128 * 1024
N = 12 * n * d * d + V * d
F = 6 * N + 12 * n * d * T
print(round(C / (F * tokens_per_step)))
PY
)
TAG=iso_${PRETRAIN_FLOPS}_d${DEPTH}
OUT="results/isoflop/$TAG"
mkdir -p "$OUT"
echo "depth=$DEPTH steps=$STEPS pretrain_flops=$PRETRAIN_FLOPS tag=$TAG"

python -m scripts.check_flops --depth $DEPTH --max-seq-len 1024
python -m scripts.base_train --depth=$DEPTH --head-dim=128 --max-seq-len=1024 --window-pattern=L \
    --mixture=fineweb:1.0 --num-iterations=$STEPS --batch-size=128 --device-batch-size=$DBS \
    --model-tag=$TAG --sample-every=-1 --eval-every=250 --eval-tokens=1048576 --save-every=-1 \
    2>&1 | tee "$OUT/pretraining.log" | grep -v "^step"
python -m scripts.chat_sft --source=base --model-tag=$TAG --output-tag=${TAG}_sft \
    --mixture=gsm8k:24,mbpp:64,tinygsm:0.5,metamathqa:1,magicoder:1,smoltalk:0.1 \
    --num-iterations=400 --init-lr-frac=0.2 --batch-size=128 --device-batch-size=$DBS --max-seq-len=1024 \
    --eval-tokens=1048576 --val-every=-1 --save-every=-1 2>&1 | tee "$OUT/sft.log" | grep -v "^step"
python -m scripts.evaluate --model sft:${TAG}_sft --output "$OUT/validation.json" \
    --save-outputs "$OUT/validation_outputs.jsonl" 2>&1 | tee "$OUT/evaluation.log" | tail -12
