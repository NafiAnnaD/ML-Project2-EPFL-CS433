#!/bin/bash
# Completes the isoFLOP study (Hoffmann et al. 2022, Approach 2): pretraining only,
# no SFT. Adds d10 and d14 to the two existing levels and a third, smaller level,
# so that each level has enough sizes to locate the minimum of the loss.
#
#   sbatch slurm/isoflop_extra.sbatch
#
# Same settings as isoflop.sbatch (batch 128 x 1024 tokens, FineWeb, validation loss
# on 2^20 held-out tokens); the learning-rate warmdown follows each run's own length.
#
#SBATCH --job-name=isoflop_x
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export UV_CACHE_DIR="/scratch/$USER/uv-cache"
export OMP_NUM_THREADS=8
source .venv/bin/activate

#        pretraining FLOPs  depth  micro-batch
RUNS=(  "7.5e16 6 32"  "7.5e16 8 32"  "7.5e16 10 32"  "7.5e16 12 32"
        "2.5e17 10 32" "2.5e17 14 16"
        "7.5e17 10 32" "7.5e17 14 16" )
read PRETRAIN_FLOPS DEPTH DBS <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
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
