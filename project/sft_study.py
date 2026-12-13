"""Three controlled SFT experiments from the saved, immutable base checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from filelock import FileLock
from project.runner import ROOT, verify_protected
from project.analyze import read_records, summarize

OUT=ROOT/'results/sft_study'
CONFIG=ROOT/'configs/studies/sft.json'

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def status(**values):
    write(OUT/'status.json',dict(updated_at=datetime.now(timezone.utc).isoformat(),**values))
    print(json.dumps(values),flush=True)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def train_command(v):
    return [sys.executable,'-m','scripts.chat_sft','--source=base','--model-tag=d8_local_final',
        '--model-step=4000',f'--output-tag={v["tag"]}',f'--mixture={v["sft_mixture"]}',
        f'--num-iterations={v["sft_steps"]}',f'--init-lr-frac={v["sft_init_lr_frac"]}',
        '--batch-size=128','--device-batch-size=2','--max-seq-len=1024','--device-type=mps',
        '--eval-tokens=32768','--val-every=-1','--save-every=-1']

def main():
    os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads(CONFIG.read_text());verify_protected()
    import torch
    if not torch.backends.mps.is_available():raise RuntimeError('Apple Metal unavailable')
    base=Path(os.environ['NANOCHAT_BASE_DIR'])
    parent=base/'base_checkpoints/d8_local_final'
    meta=json.loads((parent/'meta_004000.json').read_text())
    from nanochat.gpt import GPT, GPTConfig
    with torch.device('meta'):
        measured_model=GPT(GPTConfig(**meta['model_config']))
    flops_per_token=measured_model.estimate_flops()
    for v in config['variants']:
        for pair in v['sft_mixture'].split(','):
            name,weight=pair.split(':')
            if float(weight)<=0 or not (base/'data/sft'/name/'manifest.json').exists():
                raise ValueError(f'Missing or invalid source: {pair}')
    baseline=ROOT/'results/d8_local_final/validation_outputs.jsonl'
    provenance={'recipe':config,'parent_model_sha256':sha(parent/'model_004000.pt'),
        'parent_meta_sha256':sha(parent/'meta_004000.json'),
        'parent_optimizer_sha256':sha(parent/'optim_004000_rank0.pt'),
        'reference_outputs_sha256':sha(baseline),
        'code_sha256':{str(p.relative_to(ROOT)):sha(p) for folder in ('nanochat','scripts','tasks','solvers')
                       for p in (ROOT/folder).glob('*.py')},
        'dtype':os.environ.get('NANOCHAT_DTYPE'),'torch':torch.__version__}
    old=OUT/'provenance.json'
    if old.exists() and json.loads(old.read_text())!=provenance:
        raise ValueError('Study provenance changed; refusing to mix experiments')
    write(old,provenance)
    records=[str(baseline)];comparisons=[]
    for v in config['variants']:
        # The exact inherited ledger is used; only this branch's SFT counts toward its budget.
        upper=meta['compute_ledger']['train_flops']+v['sft_steps']*128*1024*flops_per_token
        if upper>3e18:raise ValueError('Over-budget variant')
        dest=ROOT/'results'/v['tag'];dest.mkdir(parents=True,exist_ok=True)
        statepath=dest/'study_progress.json'
        state=json.loads(statepath.read_text()) if statepath.exists() else {'trained':False,'evaluated':False}
        write(dest/'recipe.json',v)
        if not state['trained']:
            status(status='training',variant=v['tag'],steps=v['sft_steps'])
            command=train_command(v);write(dest/'train_command.json',command)
            with (dest/'training.log').open('a') as log:
                subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
            state['trained']=True;write(statepath,state)
        if not state['evaluated']:
            status(status='evaluating',variant=v['tag'])
            command=[sys.executable,'-m','scripts.evaluate','--model',f'sft:{v["tag"]}',
                     '--device-type=mps','--batch-size=4','--output',str(dest/'validation.json'),
                     '--save-outputs',str(dest/'validation_outputs.jsonl')]
            write(dest/'evaluation_command.json',command)
            with (dest/'evaluation.log').open('a') as log:
                subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
            result=json.loads((dest/'validation.json').read_text())
            if not summarize(read_records(dest/'validation_outputs.jsonl'))['full_validation']:
                raise ValueError('Incomplete evaluation')
            if not result['budget']['within_budget']:raise ValueError('Measured budget violation')
            state['evaluated']=True;write(statepath,state)
        result=json.loads((dest/'validation.json').read_text())
        comparisons.append({'tag':v['tag'],'score':result['summary']['final_score'],
                            'budget':result['budget'],'subsets':result['summary']['subsets']})
        records.append(str(dest/'validation_outputs.jsonl'))
        write(OUT/'completed_variants.json',comparisons)
    status(status='analyzing')
    subprocess.run([sys.executable,'-m','project.analyze',*records,'--out',str(OUT/'analysis')],check=True)
    reference=json.loads((ROOT/'results/d8_local_final/validation.json').read_text())
    candidates=[{'tag':'d8_local_final','score':reference['summary']['final_score'],'budget':reference['budget']},*comparisons]
    best=sorted(candidates,key=lambda r:(-r['score'],r['budget']['total_flops'],r['tag']))[0]
    write(OUT/'selection.json',{'rule':'Highest complete validation score; ties use lower lineage FLOPs. Reference retained as a candidate.',
        'candidates':candidates,'selected':best,'note':'Selection on validation is exploratory; uncertainty does not include repeated model selection or seed variation. Original submission is unchanged.'})
    status(status='complete',selected=best['tag'],score=best['score'],original_submission='preserved')

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'study.lock'),timeout=0):
        try:main()
        except BaseException as error:
            status(status='failed_or_interrupted',error=repr(error));raise
