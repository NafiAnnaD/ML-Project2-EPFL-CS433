#!/bin/bash
# One-time setup on the Kuma login node (run it by hand, not with sbatch):
#   bash slurm/setup_kuma.sh
# Installs uv, puts its caches and all nanochat data on /scratch (home is small),
# and installs the CUDA environment of the project.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

mkdir -p "/scratch/$USER/nanochat" "/scratch/$USER/uv-cache"
grep -q "NANOCHAT_BASE_DIR" ~/.bashrc || cat >> ~/.bashrc <<'RC'
export PATH="$HOME/.local/bin:$PATH"
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
export UV_CACHE_DIR=/scratch/$USER/uv-cache
RC
export UV_CACHE_DIR="/scratch/$USER/uv-cache"

uv sync --frozen --extra gpu --group dev
echo "Setup done. Data and checkpoints will go to /scratch/$USER/nanochat"
