#!/bin/bash
# Run data preparation, training, evaluation and submission packaging.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$PWD/artifacts/final}"
export NPROC="${NPROC:-1}"
if [[ "$(uname -s)" == "Darwin" || "${1:-}" == "--dry-run" ]]; then
    uv sync --frozen --extra cpu
else
    uv sync --frozen --extra gpu
fi
source .venv/bin/activate
if [[ "$(uname -s)" == "Darwin" ]]; then
    export NANOCHAT_DTYPE="${NANOCHAT_DTYPE:-bfloat16}"
    export DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-2}"
fi
python -m project.runner --config configs/experiments/final.json "$@"
