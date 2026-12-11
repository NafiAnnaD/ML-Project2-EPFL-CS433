"""Bounded local optimization campaign with immutable parents and best-model packaging."""
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from filelock import FileLock
from project.runner import ROOT, verify_protected
from project.sft_study import sha, write

OUT=ROOT/'results/optimization'
PLAN=ROOT/'configs/studies/optimization.json'

def status(**values):
    write(OUT/'status.json',dict(updated_at=datetime.now(timezone.utc).isoformat(),**values))
    print(json.dumps(values),flush=True)

def command(r):
    if r['stage']=='pretrain':
        return ['scripts.base_train',f'--init-from={r["parent"]}:{r["parent_step"]}',f'--model-tag={r["tag"]}',
                f'--num-iterations={r["steps"]}',f'--mixture={r["mixture"]}','--batch-size=128',
                '--device-batch-size=2','--sample-every=-1','--eval-every=400','--eval-tokens=32768','--save-every=-1']
    return ['scripts.chat_sft','--source=base',f'--model-tag={r["parent"]}',f'--model-step={r["parent_step"]}',
            f'--output-tag={r["tag"]}',f'--num-iterations={r["steps"]}',f'--mixture={r["mixture"]}',
            f'--init-lr-frac={r["lr"]}','--batch-size=128','--device-batch-size=2','--max-seq-len=1024',
            '--eval-tokens=32768','--val-every=-1','--save-every=-1']

def run(args,log):
    print(shlex.join(args),flush=True)
    with log.open('a') as f:subprocess.run([sys.executable,'-m',*args],check=True,stdout=f,stderr=subprocess.STDOUT)

def result(tag):
    return json.loads((ROOT/'results'/tag/'validation.json').read_text())

def rank(tag):
    r=result(tag)
    return (-r['summary']['final_score'],r['budget']['total_flops'],tag)

def base_command():
    commands=json.loads((ROOT/'results/d8_local_final/provenance.json').read_text())['commands']
    cmd=next(c for c in commands if 'scripts.base_train' in c)
    return [v for v in cmd[cmd.index('scripts.base_train'):] if not v.startswith('--device-type')]

def lineage(tag,plan):
    original=base_command()
    if tag=='d8_sft_balanced':
        c=json.loads((ROOT/'results/d8_sft_balanced/train_command.json').read_text())
        return [original,[x for x in c[c.index('scripts.chat_sft'):] if not x.startswith('--device-type')]]
    by_tag={r['tag']:r for r in plan['runs']};r=by_tag[tag]
    chain=[original]
    if r['parent']!='d8_local_final':chain.append(command(by_tag[r['parent']]))
    chain.append(command(r));return chain

def package(tag,plan,cache):
    dest=OUT/'packages'/tag
    if (dest/'verified.json').exists():return
    dest.mkdir(parents=True,exist_ok=True)
    chain=lineage(tag,plan)
    runner=ROOT/'runs'/f'reproduce_{tag}.sh'
    header='''#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$PWD/artifacts/reproduce}"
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
if [[ "$NPROC" -gt 1 ]]; then
    LAUNCH=(torchrun --standalone --nproc_per_node="$NPROC" -m)
    SEP=(--)
fi
python -m scripts.prepare_data --config configs/data/local.json --num-workers 2
python -m scripts.tok_train
python -m scripts.check_flops --depth 8 --max-seq-len 1024
'''
    lines=[]
    for c in chain:lines.append('"${LAUNCH[@]}" '+shlex.quote(c[0])+' "${SEP[@]}" '+shlex.join(c[1:]))
    # Record each source and its weight across the training stages.
    notes={}
    for c in chain:
        mix=next(x.split('=',1)[1] for x in c if x.startswith('--mixture='))
        for part in mix.split(','):
            name,weight=part.split(':')
            notes.setdefault(name,[]).append(('pretraining weight ' if c[0].endswith('base_train') else 'SFT source repeats ')+weight)
    card={'team':'Team identity not fully supplied; confirmed member: Nafi Dramé',
          'sources':[{'name':k,'how_used':'; '.join(v)} for k,v in notes.items()],
          'notes':'Catalog data only, official fixed tokenizer and preparation, no synthetic data, no neural selection (C_data=0), no RL. Exact parent lineage is in the experiment runner. Selected on released validation; original model retained.'}
    cardpath=ROOT/'configs/data_cards'/f'{tag}.json';write(cardpath,card)
    relcard=str(cardpath.relative_to(ROOT));relrunner=str(runner.relative_to(ROOT))
    lines += [f'python -m scripts.evaluate --model sft:{tag} --batch-size 4',
              f'python -m scripts.make_submission --model sft:{tag} --runner {relrunner} --data-card {relcard} --out submission_{tag}',
              f'python -m scripts.evaluate --submission submission_{tag} --batch-size 4']
    runner.write_text(header+'\n'.join(lines)+'\n')
    subprocess.run(['bash','-n',str(runner)],check=True)
    run(['scripts.make_submission','--model',f'sft:{tag}','--runner',relrunner,'--data-card',relcard,'--out',str(dest/'submission')],dest/'packaging.log')
    manifests=json.loads((dest/'submission/data_manifest.json').read_text())
    if manifests['problems']:raise ValueError('Submission data warnings')
    run(['scripts.evaluate','--submission',str(dest/'submission'),'--device-type=mps','--batch-size=4',
         '--output',str(dest/'validation.json')],dest/'evaluation.log')
    r=json.loads((dest/'validation.json').read_text())
    if r['summary']['num_problems']!=638 or r['budget']['total_flops']>3e18:raise ValueError('Invalid packaged result')
    write(dest/'verified.json',{'score':r['summary']['final_score'],'budget':r['budget']})

def main():
    os.chdir(ROOT);verify_protected()
    plan=json.loads(PLAN.read_text());cache=Path(os.environ['NANOCHAT_BASE_DIR'])
    fingerprint={'plan':plan,'code':{str(p.relative_to(ROOT)):sha(p) for folder in ('nanochat','scripts','tasks','solvers') for p in (ROOT/folder).glob('*.py')},
                 'base':sha(cache/'base_checkpoints/d8_local_final/model_004000.pt'),
                 'base_optimizer':sha(cache/'base_checkpoints/d8_local_final/optim_004000_rank0.pt'),
                 'base_metadata':sha(cache/'base_checkpoints/d8_local_final/meta_004000.json'),
                 'tokenizer':sha(cache/'tokenizer/tokenizer.pkl'),'dtype':os.environ.get('NANOCHAT_DTYPE')}
    path=OUT/'provenance.json'
    if path.exists() and json.loads(path.read_text())!=fingerprint:raise ValueError('Campaign provenance changed')
    write(path,fingerprint)
    incumbent=plan['reference'];evaluated=[incumbent]
    status(status='packaging_reference',best=incumbent)
    package(incumbent,plan,cache)
    from nanochat.gpt import GPT,GPTConfig
    import torch
    for r in plan['runs']:
        if shutil.disk_usage(ROOT).free<7*1024**3:raise RuntimeError('Less than 7 GiB free; preserving all checkpoints and stopping')
        parent=cache/'base_checkpoints'/r['parent']/f'meta_{r["parent_step"]:06d}.json'
        meta=json.loads(parent.read_text())
        with torch.device('meta'):model=GPT(GPTConfig(**meta['model_config']))
        upper=meta['compute_ledger']['train_flops']+model.estimate_flops()*128*1024*r['steps']
        if upper>3e18:raise ValueError('Budget exceeded')
        dest=ROOT/'results'/r['tag'];dest.mkdir(parents=True,exist_ok=True)
        progress=dest/'optimization_progress.json'
        state=json.loads(progress.read_text()) if progress.exists() else {'trained':False,'evaluated':False}
        write(dest/'recipe.json',r)
        if not state['trained']:
            status(status='training',variant=r['tag'],stage=r['stage'],steps=r['steps'],best=incumbent)
            c=command(r)+['--device-type=mps'];write(dest/'train_command.json',c)
            run(c,dest/'training.log');state['trained']=True;write(progress,state)
        if r['stage']=='pretrain':continue
        if not state['evaluated']:
            status(status='evaluating',variant=r['tag'],best=incumbent)
            run(['scripts.evaluate','--model',f'sft:{r["tag"]}','--device-type=mps','--batch-size=4',
                 '--output',str(dest/'validation.json'),'--save-outputs',str(dest/'validation_outputs.jsonl')],dest/'evaluation.log')
            res=result(r['tag'])
            if res['summary']['num_problems']!=638 or res['budget']['total_flops']>3e18:raise ValueError('Invalid result')
            state['evaluated']=True;write(progress,state)
        evaluated.append(r['tag']);incumbent=min(evaluated,key=rank)
        write(OUT/'ranking.json',{'best':incumbent,'candidates':[{'tag':t,'score':result(t)['summary']['final_score'],
              'budget':result(t)['budget']} for t in sorted(evaluated,key=rank)],
              'note':'Exploratory validation selection, not an unbiased hidden-test estimate.'})
    status(status='analyzing',best=incumbent)
    subprocess.run([sys.executable,'-m','project.analyze',*[str(ROOT/'results'/t/'validation_outputs.jsonl') for t in evaluated],
                    '--out',str(OUT/'analysis')],check=True)
    status(status='packaging_best',best=incumbent)
    package(incumbent,plan,cache)
    status(status='complete',best=incumbent,score=result(incumbent)['summary']['final_score'],
           submission=str(OUT/'packages'/incumbent/'submission'))

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'campaign.lock'),timeout=0):
        try:main()
        except BaseException as e:
            status(status='failed_or_interrupted',error=repr(e));raise
