#!/bin/bash
# Reproduce the balanced depth-8 model (validation score 15.81 on Marie's Mac)
# on one L40S of Kuma, to check that cluster and Mac results are comparable.
# Same recipe as runs/reproduce_d8_sft_balanced.sh; only the per-device batch
# changes (32 instead of 2), which keeps the same total batch of 128 sequences
# through fewer gradient-accumulation steps.
#
#   sbatch slurm/d8_balanced_l40s.sbatch
#   squeue -u $USER                      # job state
#   tail -f slurm-<jobid>.out            # live log
#
#SBATCH --job-name=d8_balanced
#SBATCH --account=cs-433
#SBATCH --qos=academic            # course QOS: L40S only (h100 denies it), max 4 GPUs per user, 3 days
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
export UV_CACHE_DIR="/scratch/$USER/uv-cache"
export OMP_NUM_THREADS=8
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
nvidia-smi

TAG=d8_h100
python -m scripts.prepare_data --config configs/data/local.json --num-workers 8
python -m scripts.tok_train
python -m scripts.check_flops --depth 8 --max-seq-len 1024
python -m scripts.base_train --depth=8 --head-dim=128 --max-seq-len=1024 --window-pattern=L \
    --mixture=fineweb:1.0 --num-iterations=4000 --batch-size=128 --device-batch-size=32 \
    --model-tag=$TAG --sample-every=-1 --eval-every=500 --eval-tokens=32768 --save-every=1000
python -m scripts.chat_sft --source=base --model-tag=$TAG --model-step=4000 --output-tag=${TAG}_sft_balanced \
    --mixture=gsm8k:24,mbpp:64,tinygsm:0.5,metamathqa:1,magicoder:1,smoltalk:0.1 \
    --num-iterations=400 --init-lr-frac=0.2 --batch-size=128 --device-batch-size=32 --max-seq-len=1024 \
    --eval-tokens=32768 --val-every=-1 --save-every=-1
mkdir -p results/${TAG}_sft_balanced
python -m scripts.evaluate --model sft:${TAG}_sft_balanced \
    --output results/${TAG}_sft_balanced/validation.json \
    --save-outputs results/${TAG}_sft_balanced/validation_outputs.jsonl 2>&1 | tee results/${TAG}_sft_balanced/evaluation.log
