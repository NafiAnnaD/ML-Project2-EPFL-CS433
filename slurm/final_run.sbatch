#!/bin/bash
# Final model: runs/experiment.sh (configs/experiments/final.json, depth 16) on 4 L40S,
# in a FRESH cache, so that this run is also the reproduction test required before
# submission (Section 5.3.7 of the statement): data, tokenizer, check_flops, pretraining,
# SFT, evaluation, make_submission and the packaged evaluation, all from repo files.
#
#   sbatch slurm/final_run.sbatch
#   # on 2 GPUs: sbatch --gpus=2 --cpus-per-task=16 --mem=64G --export=ALL,NPROC=2 slurm/final_run.sbatch
#   # if interrupted (time limit, node failure): sbatch --export=ALL,RESUME=1 slurm/final_run.sbatch
#
#SBATCH --job-name=final_d16
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=10:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="/scratch/$USER/uv-cache"
export NANOCHAT_BASE_DIR="/scratch/$USER/final_cache"     # fresh: nothing reused from the exploration runs
export NPROC="${NPROC:-4}"                               # 4 by default; override with --export=ALL,NPROC=2
export DEVICE_BATCH_SIZE=16                                # 128 = 4 GPUs x 16 x 2 accumulation steps
export OMP_NUM_THREADS=8
export TEAM_NAME="Marie Berbichashvili, Nafi Anna Drame"
nvidia-smi
if [[ "${RESUME:-0}" == "1" ]]; then
    bash runs/experiment.sh --resume
else
    bash runs/experiment.sh
fi
