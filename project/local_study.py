"""Run the local factorial pilots, choose by validation, then train/package the winner."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from filelock import FileLock
from project.runner import ROOT

STATE=ROOT/'results/local_study_state.json'

def state(**values):
    values['updated_at_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(values,indent=2));tmp.replace(STATE)
    print(json.dumps(values),flush=True)


def run_recipe(path,package=False):
    c=json.loads(path.read_text());out=ROOT/'results'/c['tag']
    if (out/'progress.json').exists() and json.loads((out/'progress.json').read_text())['status']=='complete':
        return out
    cmd=[sys.executable,'-m','project.runner','--config',str(path.relative_to(ROOT))]
    if not package:cmd.append('--no-package')
    if out.exists():cmd.append('--resume')
    subprocess.run(cmd,check=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait-pid',type=int)
    args=p.parse_args()
    os.chdir(ROOT)
    if args.wait_pid:
        state(status='waiting_for_initial_data_preparation',pid=args.wait_pid)
        while True:
            try:os.kill(args.wait_pid,0)
            except ProcessLookupError:break
            time.sleep(10)
    paths=[ROOT/f'configs/experiments/local_pilot_{pre}_{sft}.json'
           for pre in ('web','domain') for sft in ('base','domain')]
    candidates=[];outputs=[]
    for path in paths:
        state(status='running_pilot',recipe=str(path.relative_to(ROOT)))
        out=run_recipe(path)
        result=json.loads((out/'validation.json').read_text())
        if result['summary']['num_problems'] != 638:
            raise ValueError('Selection requires the complete validation suite')
        candidates.append({'recipe':str(path.relative_to(ROOT)),
            'score':result['summary']['final_score'],'flops':result['budget']['total_flops']})
        outputs.append(str(out/'validation_outputs.jsonl'))
    subprocess.run([sys.executable,'-m','project.analyze',*outputs,'--out','results/local_analysis'],check=True)
    # Predeclared rule: largest complete score, then least actual compute, then recipe name.
    best=sorted(candidates,key=lambda x:(-x['score'],x['flops'],x['recipe']))[0]
    candidate=json.loads((ROOT/'configs/experiments/local_candidate.json').read_text())
    winner=json.loads((ROOT/best['recipe']).read_text())
    candidate.update(pretrain_mixture=winner['pretrain_mixture'],sft_mixture=winner['sft_mixture'],
                     tag='d8_local_final',status='Recipe selected by complete local pilot validation')
    target=ROOT/'configs/experiments/final.json'
    archive=ROOT/'configs/experiments/original_d12_candidate.json'
    if not archive.exists():archive.write_text(target.read_text())
    text=json.dumps(candidate,indent=2)+'\n'
    if not target.exists() or target.read_text()!=text:target.write_text(text)
    (ROOT/'results/local_selection.json').write_text(json.dumps({'rule':'maximum complete validation score, then minimum actual compute','candidates':candidates,'selected':best},indent=2))
    state(status='running_final',selection=best)
    out=run_recipe(target,package=True)
    subprocess.run([sys.executable,'-m','project.analyze',str(out/'validation_outputs.jsonl'),'--out','results/local_final_analysis'],check=True)
    state(status='training_and_packaging_complete',submission=str(out/'submission'),report='Empirical analysis and final course-template report still require completion')

if __name__=='__main__':
    try:
        with FileLock(str(ROOT/'results/local_study.lock'), timeout=0):
            main()
    except BaseException as error:
        state(status='stopped_with_error',error=repr(error))
        raise
