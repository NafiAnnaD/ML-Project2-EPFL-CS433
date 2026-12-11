#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$PWD/artifacts/local}"
export DEVICE_TYPE=mps
export NPROC=1
export DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-2}"
export NANOCHAT_DTYPE=bfloat16
export PYTHONUNBUFFERED=1
uv sync --frozen --extra cpu
source .venv/bin/activate
# Keep the Mac awake while plugged in; this does not override closing the lid.
caffeinate -s python -m project.local_study "$@"
