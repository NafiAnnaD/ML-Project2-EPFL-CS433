#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$PWD/artifacts/study}"
export NPROC="${NPROC:-1}"
if [[ "$(uname -s)" == "Darwin" ]]; then uv sync --frozen --extra cpu; else uv sync --frozen --extra gpu; fi
source .venv/bin/activate
for pre in web domain; do
    for sft in base domain; do
        python -m project.runner --config "configs/experiments/pilot_${pre}_${sft}.json" --no-package
    done
done
python -m project.analyze results/d12_pilot_*/validation_outputs.jsonl --out results/analysis
