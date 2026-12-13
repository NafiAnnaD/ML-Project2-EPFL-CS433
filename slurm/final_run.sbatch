#!/bin/bash
# Final model: runs/experiment.sh (configs/experiments/final.json, depth 16) on 1 L40S,
# in a FRESH cache, so that this run is also the reproduction test required before
# submission (Section 5.3.7 of the statement): data, tokenizer, check_flops, pretraining,
# SFT, evaluation, make_submission and the packaged evaluation, all from repo files.
#
#   sbatch slurm/final_run.sbatch
#   # on 2 GPUs: sbatch --gres=gpu:2 --cpus-per-task=16 --mem=64G --time=08:00:00 --export=ALL,NPROC=2 slurm/final_run.sbatch
#   # if interrupted (time limit, node failure): sbatch --export=ALL,RESUME=1 slurm/final_run.sbatch
#
#SBATCH --job-name=final_d16
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                 # Kuma allows at most 8 cores per GPU
#SBATCH --mem=40G                         # at most 5.9 GB per core
#SBATCH --time=09:00:00                   # ~6h45 expected (5h45 of pretraining)

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="/scratch/$USER/uv-cache"
export NANOCHAT_BASE_DIR="/scratch/$USER/final_cache"     # fresh: nothing reused from the exploration runs
export NPROC="${NPROC:-1}"                               # must match the number of GPUs requested above
export DEVICE_BATCH_SIZE=16                                # 128 = NPROC x 16 x accumulation steps (8 on 1 GPU)
export OMP_NUM_THREADS=8
export TEAM_NAME="Marie Berbichashvili, Nafi Anna Drame"
nvidia-smi
if [[ "${RESUME:-0}" == "1" ]]; then
    bash runs/experiment.sh --resume
else
    bash runs/experiment.sh
fi
