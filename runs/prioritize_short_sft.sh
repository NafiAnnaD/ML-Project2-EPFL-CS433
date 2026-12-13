#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")/.."
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$PWD/artifacts/local}"
export OMP_NUM_THREADS=2 NANOCHAT_DTYPE=bfloat16 PYTHONUNBUFFERED=1
source .venv/bin/activate
caffeinate -s python -m project.short_sft_study --before-d12
short_status=$?
echo "Short SFT finished with status $short_status; resuming d12 from its saved checkpoint."
bash runs/scale_study.sh
scale_status=$?
if [[ "$scale_status" == 0 ]]; then
python - <<'PY'
from project.optimize import result, rank
from project.sft_study import write
from project.runner import ROOT
import json
plan=json.loads((ROOT/'configs/studies/short_sft.json').read_text())
tags=['d8_sft_balanced','d12_scale']+[r['tag'] for r in plan['runs']]
valid=[t for t in tags if (ROOT/'results'/t/'validation.json').exists() and result(t)['summary']['num_problems']==638 and result(t)['budget']['within_budget']]
best=min(valid,key=rank)
write(ROOT/'results/short_sft_study/final_selection.json',{'selected':best,'candidates':[{'tag':t,'score':result(t)['summary']['final_score']} for t in valid]})
print('Final best:',best,result(best)['summary']['final_score'])
PY
fi
exit "$scale_status"
