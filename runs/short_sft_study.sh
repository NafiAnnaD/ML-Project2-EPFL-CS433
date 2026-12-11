#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$PWD/artifacts/local}"
export OMP_NUM_THREADS=2
export NANOCHAT_DTYPE=bfloat16
export PYTHONUNBUFFERED=1
source .venv/bin/activate
caffeinate -s python -m project.short_sft_study
