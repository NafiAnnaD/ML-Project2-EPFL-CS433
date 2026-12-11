"""Larger d12 run with bounded disk usage and recoverable pretraining checkpoints."""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime,timezone
from pathlib import Path
from filelock import FileLock
from project.runner import ROOT,verify_protected,budget_plan,validate,data_card
from project.sft_study import sha,write

OUT=ROOT/'results/d12_scale'
CONFIG=ROOT/'configs/studies/scale.json'

def commands(c):
    pre=['scripts.base_train','--depth=12','--head-dim=128','--max-seq-len=1024','--window-pattern=L',
         '--mixture=fineweb:1.0',f'--num-iterations={c["pretrain_steps"]}','--batch-size=128',
         '--device-batch-size=2','--model-tag=d12_scale','--eval-every=1000','--eval-tokens=32768',
         '--sample-every=-1','--save-every=500','--device-type=mps']
    sft=['scripts.chat_sft','--source=base','--model-tag=d12_scale',f'--model-step={c["pretrain_steps"]}',
         '--output-tag=d12_scale',f'--mixture={c["sft_mixture"]}',f'--num-iterations={c["sft_steps"]}',
         '--batch-size=128','--device-batch-size=2','--max-seq-len=1024','--init-lr-frac=0.2',
         '--eval-tokens=32768','--val-every=-1','--save-every=-1','--device-type=mps']
    return pre,sft

def state(**values):
    write(OUT/'status.json',dict(updated_at=datetime.now(timezone.utc).isoformat(),**values))
    print(json.dumps(values),flush=True)

def prune_owned_checkpoints(folder,new_step,events):
    # Prune only the d12 resume cache, after checking the replacement checkpoint.
    if folder.name!='d12_scale' or folder.parent.name!='base_checkpoints':
        raise ValueError('Not an owned rolling cache')
    required=[folder/f'model_{new_step:06d}.pt',folder/f'optim_{new_step:06d}_rank0.pt',folder/f'meta_{new_step:06d}.json']
    if not all(p.is_file() and p.stat().st_size>0 for p in required):
        raise ValueError('Cannot prune without a complete replacement checkpoint')
    if json.loads(required[2].read_text())['step']!=new_step:raise ValueError('Replacement metadata mismatch')
    for p in required:
        with p.open('r+b') as stream:
            os.fsync(stream.fileno())
    removed=[]
    for p in folder.iterdir():
        match=re.fullmatch(r'(?:model|meta|optim)_(\d+)(?:_rank0)?\.(?:pt|json)',p.name)
        if match and int(match[1])<new_step:
            removed.append(p.name);p.unlink()
    with events.open('a') as f:f.write(json.dumps({'kept_step':new_step,'removed_rolling_files':removed})+'\n')

def run(args,log,rolling=None):
    print(shlex.join(args),flush=True)
    with log.open('a') as f:
        proc=subprocess.Popen([sys.executable,'-m',*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in proc.stdout:
                f.write(line);f.flush()
                if rolling and 'Saved optimizer state to:' in line:
                    match=re.search(r'optim_(\d+)_rank0\.pt',line)
                    if match:prune_owned_checkpoints(rolling,int(match[1]),OUT/'checkpoint_retention.jsonl')
            if proc.wait()!=0:raise subprocess.CalledProcessError(proc.returncode,proc.args)
        except BaseException:
            proc.terminate();proc.wait();raise

def reproduction(c,pre,sft):
    runner=ROOT/'runs/reproduce_d12_scale.sh'
    header='''#!/bin/bash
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
'''
    lines=[]
    for args in (pre,sft):
        # Only keep final checkpoints on a from-scratch reproduction, to bound disk use.
        args=[x for x in args if not x.startswith('--device-type=') and not x.startswith('--save-every=')]+['--save-every=-1']
        lines.append('"${LAUNCH[@]}" '+shlex.quote(args[0])+' "${SEP[@]}" '+shlex.join(args[1:]))
    lines += ['python -m scripts.evaluate --model sft:d12_scale --batch-size 4',
              'python -m scripts.make_submission --model sft:d12_scale --runner runs/reproduce_d12_scale.sh --data-card configs/data_cards/d12_scale.json --out submission_d12_scale',
              'python -m scripts.evaluate --submission submission_d12_scale --batch-size 4']
    runner.write_text(header+'\n'.join(lines)+'\n')
    write(ROOT/'configs/data_cards/d12_scale.json',data_card(c))
    subprocess.run(['bash','-n',str(runner)],check=True)

def main():
    os.chdir(ROOT);verify_protected()
    import torch
    if not torch.backends.mps.is_available():raise RuntimeError('Apple Metal unavailable')
    c=json.loads(CONFIG.read_text());validate(c,1,2);plan=budget_plan(c)
    cache=Path(os.environ['NANOCHAT_BASE_DIR']);folder=cache/'base_checkpoints/d12_scale'
    pre,sft=commands(c)
    fingerprint={'recipe':c,'commands':[pre,sft],'tokenizer_sha256':sha(cache/'tokenizer/tokenizer.pkl'),
       'code':{str(p.relative_to(ROOT)):sha(p) for name in ('nanochat','scripts','tasks','solvers') for p in (ROOT/name).glob('*.py')},
       'dtype':os.environ.get('NANOCHAT_DTYPE'),'torch':torch.__version__}
    old=OUT/'provenance.json'
    if old.exists() and json.loads(old.read_text())!=fingerprint:raise ValueError('Run provenance changed')
    write(old,fingerprint);write(OUT/'planned_compute.json',plan);write(OUT/'recipe.json',c)
    progress=OUT/'progress.json'
    done=json.loads(progress.read_text()) if progress.exists() else []
    reproduction(c,pre,sft)
    if 'pretrain' not in done:
        if shutil.disk_usage(ROOT).free<10*1024**3:raise RuntimeError('Need at least 10 GiB free for rolling checkpoints')
        ckpts=[]
        for p in folder.glob('meta_*.json'):
            step=int(p.stem.split('_')[1])
            if (folder/f'model_{step:06d}.pt').exists() and (folder/f'optim_{step:06d}_rank0.pt').exists():ckpts.append(step)
        if ckpts:pre += [f'--resume-from-step={max(ckpts)}']
        state(status='pretraining',steps=c['pretrain_steps'],resume_from=max(ckpts) if ckpts else 0)
        run(pre,OUT/'pretraining.log',rolling=folder)
        done.append('pretrain');write(progress,done)
    if 'sft' not in done:
        if shutil.disk_usage(ROOT).free<7*1024**3:raise RuntimeError('Need at least 7 GiB free for SFT checkpoint')
        state(status='fine_tuning',steps=c['sft_steps'])
        run(sft,OUT/'sft.log');done.append('sft');write(progress,done)
    if 'evaluation' not in done:
        state(status='evaluating')
        run(['scripts.evaluate','--model','sft:d12_scale','--device-type=mps','--batch-size=4',
             '--output',str(OUT/'validation.json'),'--save-outputs',str(OUT/'validation_outputs.jsonl')],OUT/'evaluation.log')
        result=json.loads((OUT/'validation.json').read_text())
        if result['summary']['num_problems']!=638 or result['budget']['total_flops']>3e18:raise ValueError('Invalid full evaluation')
        done.append('evaluation');write(progress,done)
    result=json.loads((OUT/'validation.json').read_text())
    reference=json.loads((ROOT/'results/d8_sft_balanced/validation.json').read_text())
    improved=result['summary']['final_score']>reference['summary']['final_score']
    subprocess.run([sys.executable,'-m','project.analyze',str(ROOT/'results/d8_sft_balanced/validation_outputs.jsonl'),
                    str(OUT/'validation_outputs.jsonl'),'--out',str(OUT/'analysis')],check=True)
    if improved and 'packaging' not in done:
        state(status='packaging_improved_model',score=result['summary']['final_score'])
        run(['scripts.make_submission','--model','sft:d12_scale','--runner','runs/reproduce_d12_scale.sh',
             '--data-card','configs/data_cards/d12_scale.json','--out',str(OUT/'submission')],OUT/'packaging.log')
        manifests=json.loads((OUT/'submission/data_manifest.json').read_text())
        if manifests['problems']:raise ValueError('Data manifest warnings')
        run(['scripts.evaluate','--submission',str(OUT/'submission'),'--device-type=mps','--batch-size=4',
             '--output',str(OUT/'packaged_validation.json')],OUT/'packaged_evaluation.log')
        done.append('packaging');write(progress,done)
    state(status='complete',score=result['summary']['final_score'],improved=improved,
          best='d12_scale' if improved else 'd8_sft_balanced')

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'run.lock'),timeout=0):
        try:main()
        except BaseException as e:
            state(status='failed_or_interrupted',error=repr(e));raise
