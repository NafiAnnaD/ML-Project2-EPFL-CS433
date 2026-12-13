#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$PWD/artifacts/reproduce_d12}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
if [[ "$(uname -s)" == "Darwin" ]]; then
    uv sync --frozen --extra cpu
    export NANOCHAT_DTYPE=bfloat16
else
    uv sync --frozen --extra gpu
fi
source .venv/bin/activate
NPROC="${NPROC:-1}"
LAUNCH=(python -m)
SEP=()
if [[ "$NPROC" -gt 1 ]]; then LAUNCH=(torchrun --standalone --nproc_per_node="$NPROC" -m); SEP=(--); fi
python -m scripts.prepare_data --config configs/data/local.json --num-workers 2
python -m scripts.tok_train
python -m scripts.check_flops --depth 12 --max-seq-len 1024
"${LAUNCH[@]}" scripts.base_train "${SEP[@]}" --depth=12 --head-dim=128 --max-seq-len=1024 --window-pattern=L --mixture=fineweb:1.0 --num-iterations=8000 --batch-size=128 --device-batch-size=2 --model-tag=d12_scale --eval-every=1000 --eval-tokens=32768 --sample-every=-1 --save-every=-1
"${LAUNCH[@]}" scripts.chat_sft "${SEP[@]}" --source=base --model-tag=d12_scale --model-step=8000 --output-tag=d12_scale --mixture=gsm8k:24,mbpp:64,tinygsm:0.5,metamathqa:1,magicoder:1,smoltalk:0.1 --num-iterations=400 --batch-size=128 --device-batch-size=2 --max-seq-len=1024 --init-lr-frac=0.2 --eval-tokens=32768 --val-every=-1 --save-every=-1
python -m scripts.evaluate --model sft:d12_scale --batch-size 4
python -m scripts.make_submission --model sft:d12_scale --runner runs/reproduce_d12_scale.sh --data-card configs/data_cards/d12_scale.json --out submission_d12_scale
python -m scripts.evaluate --submission submission_d12_scale --batch-size 4
