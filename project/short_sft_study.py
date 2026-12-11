"""Queued, resumable shorter-SFT experiments after the active d12 campaign."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from filelock import FileLock, Timeout
from project.runner import ROOT, verify_protected
from project.sft_study import sha, write
from project.optimize import command, run, package, rank, result
from project.analyze import read_records, summarize, paired_bootstrap

OUT = ROOT/'results/short_sft_study'
PLAN = ROOT/'configs/studies/short_sft.json'


def state(**values):
    write(OUT/'status.json', values)
    print(json.dumps(values), flush=True)


def execute(plan):
    verify_protected()
    cache = Path(os.environ['NANOCHAT_BASE_DIR'])
    parent = cache/'base_checkpoints/d8_local_final'
    provenance = {
        'plan': plan,
        'parent_model': sha(parent/'model_004000.pt'),
        'parent_optimizer': sha(parent/'optim_004000_rank0.pt'),
        'tokenizer': sha(cache/'tokenizer/tokenizer.pkl'),
        'code': {str(p.relative_to(ROOT)): sha(p) for folder in ('nanochat','scripts','tasks','solvers')
                 for p in (ROOT/folder).glob('*.py')},
        'dtype': os.environ.get('NANOCHAT_DTYPE'),
    }
    path = OUT/'provenance.json'
    if path.exists() and json.loads(path.read_text()) != provenance:
        raise ValueError('Short-SFT provenance changed')
    write(path, provenance)
    candidates = ['d8_sft_balanced']
    if (ROOT/'results/d12_scale/validation_outputs.jsonl').exists() and (ROOT/'results/d12_scale/validation.json').exists():
        candidates.append('d12_scale')
    for tag in candidates:
        if not summarize(read_records(ROOT/'results'/tag/'validation_outputs.jsonl'))['full_validation']:
            raise ValueError('Incomplete reference evaluation')
    incumbent = min(candidates, key=rank)
    for recipe in plan['runs']:
        if recipe['parent'] != 'd8_local_final' or not 0 < recipe['steps'] <= 400:
            raise ValueError('This study must use a shorter branch of the verified d8 lineage')
        if not result('d8_sft_balanced')['budget']['within_budget']:
            raise ValueError('Reference lineage is not within budget')
        # Same architecture/batch/parent, fewer steps: reference cost is an upper bound.
        if shutil.disk_usage(ROOT).free < 5*1024**3:
            raise RuntimeError('Need 5 GiB free before starting another candidate')
        tag = recipe['tag']; dest = ROOT/'results'/tag; dest.mkdir(parents=True, exist_ok=True)
        progress = dest/'study_progress.json'
        done = json.loads(progress.read_text()) if progress.exists() else []
        write(dest/'recipe.json', recipe)
        if 'trained' not in done:
            state(status='training', tag=tag, steps=recipe['steps'])
            cmd = command(recipe)+['--device-type=mps']
            write(dest/'train_command.json', [sys.executable, '-m', *cmd])
            run(cmd, dest/'training.log')
            done.append('trained'); write(progress, done)
        if 'evaluated' not in done:
            state(status='evaluating', tag=tag)
            run(['scripts.evaluate','--model',f'sft:{tag}','--device-type=mps','--batch-size=4',
                 '--output',str(dest/'validation.json'),'--save-outputs',str(dest/'validation_outputs.jsonl')],
                dest/'evaluation.log')
            if not summarize(read_records(dest/'validation_outputs.jsonl'))['full_validation']:
                raise ValueError('Incomplete candidate evaluation')
            if not result(tag)['budget']['within_budget']:
                raise ValueError('Measured budget violation')
            done.append('evaluated'); write(progress, done)
        candidates.append(tag)
        comparison = paired_bootstrap(read_records(ROOT/'results'/incumbent/'validation_outputs.jsonl'),
                                      read_records(dest/'validation_outputs.jsonl'), draws=5000)
        write(dest/'comparison.json', {'reference': incumbent, **comparison})
        # Keep the incumbent on tied scores, without replacing its existing package.
        if result(tag)['summary']['final_score'] > result(incumbent)['summary']['final_score']:
            incumbent = tag
        write(OUT/'selection.json', {'selected':incumbent,
              'candidates':[{ 'tag':t, 'score':result(t)['summary']['final_score']} for t in candidates],
              'note':'Exploratory validation selection; original models retained.'})
    if incumbent in [r['tag'] for r in plan['runs']]:
        state(status='packaging', tag=incumbent)
        package(incumbent, plan, cache)
        packaged = json.loads((ROOT/'results/optimization/packages'/incumbent/'verified.json').read_text())
        if abs(packaged['score']-result(incumbent)['summary']['final_score']) > 1e-10:
            raise ValueError('Packaged score differs from candidate score')
    state(status='complete', selected=incumbent, score=result(incumbent)['summary']['final_score'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before-d12', action='store_true', help='Run after GPU lock release, even if d12 is unfinished')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text())
    with FileLock(str(OUT/'run.lock'), timeout=0):
        state(status='queued', waiting_for='d12_scale complete', planned_steps=[r['steps'] for r in plan['runs']])
        # The same lock as scale_study serializes GPU use; release it if d12 needs resuming.
        while True:
            lock = FileLock(str(ROOT/'results/d12_scale/run.lock'))
            try:
                lock.acquire(timeout=1)
            except Timeout:
                time.sleep(30); continue
            try:
                status = json.loads((ROOT/'results/d12_scale/status.json').read_text())
                if status['status'] == 'complete' or args.before_d12:
                    execute(plan)
                    return
            finally:
                lock.release()
            time.sleep(30)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        state(status='failed_or_interrupted', error=repr(error))
        raise
