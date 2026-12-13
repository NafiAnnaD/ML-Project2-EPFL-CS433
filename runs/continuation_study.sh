#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$PWD/artifacts/local}"
export OMP_NUM_THREADS=2
export NANOCHAT_DTYPE=bfloat16
export PYTHONUNBUFFERED=1
source .venv/bin/activate
python -m scripts.prepare_data --config configs/data/simple_code.json --num-workers 2
caffeinate -s python -m project.continuation_study
