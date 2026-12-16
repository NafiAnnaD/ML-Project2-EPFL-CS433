"""Reproducible orchestration around the unmodified course training scripts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 3e18


def verify_protected():
    expected = json.loads((ROOT / 'project/protected_hashes.json').read_text())
    changed = [p for p, digest in expected.items()
               if not (ROOT / p).is_file() or hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != digest]
    if changed:
        raise ValueError(f'Official files changed or missing: {changed}')
    return len(expected)


def validate(c, nproc, microbatch):
    for key in ('depth', 'head_dim', 'sequence_length', 'batch_size', 'pretrain_steps', 'sft_steps'):
        if type(c[key]) is not int or c[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if nproc <= 0 or microbatch <= 0 or c['batch_size'] % (nproc * microbatch):
        raise ValueError('batch_size must be divisible by NPROC * DEVICE_BATCH_SIZE')
    if not c['tag'].replace('_', '').isalnum():
        raise ValueError('tag must contain only letters, digits and underscores')
    data = json.loads((ROOT / c['data_config']).read_text())
    if data['pretrain']['fineweb'] != {'registry': 'fineweb', 'num_shards': 4}:
        raise ValueError('The fixed tokenizer needs the exact baseline FineWeb source')
    mixture = c['pretrain_mixture']
    if not mixture or any(k not in data['pretrain'] or v <= 0 for k, v in mixture.items()):
        raise ValueError('Invalid pretraining mixture')
    if abs(sum(mixture.values()) - 1) > 1e-8:
        raise ValueError('Pretraining mixture must sum to one')
    for part in c['sft_mixture'].split(','):
        name, epochs = part.split(':')
        if name not in data['sft'] or float(epochs) <= 0:
            raise ValueError(f'Invalid SFT source: {part}')


def budget_plan(c):
    from scripts.plan_budget import build_model
    model = build_model({'depth': c['depth'], 'head_dim': c['head_dim'],
                         'max_seq_len': c['sequence_length'], 'window_pattern': 'L'})
    f = model.estimate_flops()
    per_step = f * c['batch_size'] * c['sequence_length']
    pre, sft = per_step * c['pretrain_steps'], per_step * c['sft_steps']
    if pre + sft > BUDGET:
        raise ValueError(f'Planned compute {pre+sft:.4e} exceeds {BUDGET:.4e}')
    return {'status': 'planned upper bound, not measured', 'flops_per_token': f,
            'pretrain_tokens': c['pretrain_steps'] * c['batch_size'] * c['sequence_length'],
            'sft_tokens_upper_bound': c['sft_steps'] * c['batch_size'] * c['sequence_length'],
            'pretrain_flops': pre, 'sft_flops_upper_bound': sft, 'rl_flops': 0,
            'data_flops': 0, 'total_flops_upper_bound': pre+sft,
            'fraction_of_budget_upper_bound': (pre+sft)/BUDGET,
            'note': 'SFT may stop before its step cap if its mixture is exhausted.'}


def commands(c, nproc, microbatch, out, package, device=None):
    py = [sys.executable, '-m']
    launch = py if nproc == 1 else [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                                   f'--nproc_per_node={nproc}', '-m']
    def distributed(module, args):
        return launch + [module] + (['--'] if nproc > 1 else []) + args + ([f'--device-type={device}'] if device else [])
    tag = c['tag']
    mixture = ','.join(f'{k}:{v}' for k,v in c['pretrain_mixture'].items())
    result = [py + ['scripts.prepare_data', '--config', c['data_config'], '--num-workers', str(c.get('data_workers', 2))],
              py + ['scripts.tok_train'],
              py + ['scripts.check_flops', '--depth', str(c['depth']), '--head-dim', str(c['head_dim']),
                    '--max-seq-len', str(c['sequence_length'])],
              distributed('scripts.base_train', [f'--depth={c["depth"]}', f'--head-dim={c["head_dim"]}',
                  f'--max-seq-len={c["sequence_length"]}', '--window-pattern=L', f'--mixture={mixture}',
                  f'--num-iterations={c["pretrain_steps"]}', f'--batch-size={c["batch_size"]}',
                  f'--device-batch-size={microbatch}', f'--model-tag={tag}', '--sample-every=-1',
                  f'--eval-every={c.get("eval_every", 250)}', f'--eval-tokens={c.get("eval_tokens", 10485760)}',
                  f'--save-every={c.get("save_every", -1)}']),
              distributed('scripts.chat_sft', [f'--model-tag={tag}', f'--mixture={c["sft_mixture"]}',
                  f'--num-iterations={c["sft_steps"]}', f'--batch-size={c["batch_size"]}',
                  f'--device-batch-size={microbatch}', f'--max-seq-len={c["sequence_length"]}',
                  f'--init-lr-frac={c["sft_init_lr_frac"]}', '--val-every=-1', '--save-every=-1', f'--eval-tokens={c.get("eval_tokens", 5242880)}']),
              distributed('scripts.evaluate', ['--model', f'sft:{tag}', '--output', str(out/'validation.json'),
                                              '--save-outputs', str(out/'validation_outputs.jsonl'), '--batch-size', str(c.get('evaluation_batch_size', 256))])]
    if package:
        result += [py + ['scripts.make_submission', '--model', f'sft:{tag}', '--runner', 'runs/experiment.sh',
                         '--data-card', str(out/'data_card_narrative.json'), '--out', str(out/'submission')],
                   distributed('scripts.evaluate', ['--submission', str(out/'submission'),
                                                     '--output', str(out/'packaged_validation.json'), '--batch-size', str(c.get('evaluation_batch_size', 256))])]
    return result


def data_card(c):
    sources = [{'name': n, 'how_used': f'Pretraining: token sampling weight {w:g}; official deduplication and decontamination.'}
               for n,w in c['pretrain_mixture'].items()]
    sources += [{'name': p.split(':')[0], 'how_used': f'SFT: mixture multiplier {p.split(":")[1]} before shuffling and applying the global step cap.'}
                for p in c['sft_mixture'].split(',')]
    return {'team': os.environ.get('TEAM_NAME', 'Marie Berbichashvili, Nafi Anna Drame'), 'sources': sources,
            'notes': 'Trained from random initialization. Official fixed FineWeb tokenizer; catalog data only. '
                     'No additional data generation or neural data selection (C_data=0). Official deduplication, '
                     'decontamination and splits. No RL. Exact recipe and execution metadata accompany results. '
                     'FineWeb is also used for the fixed tokenizer, even when absent from a training mixture. '
                     'Research use only. Verify answers independently and run generated code only in an isolated sandbox.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/experiments/final.json')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--no-package', action='store_true')
    p.add_argument('--resume', action='store_true', help='Continue the same recorded recipe after an interruption')
    args = p.parse_args()
    os.chdir(ROOT)
    c = json.loads(Path(args.config).read_text())
    import torch
    device = os.environ.get('DEVICE_TYPE') or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    nproc = int(os.environ.get('NPROC', '1'))
    microbatch = int(os.environ.get('DEVICE_BATCH_SIZE', '2' if device == 'mps' else '16'))
    if device != 'cuda' and nproc != 1:
        raise ValueError('Apple Metal and CPU runs require NPROC=1')
    verify_protected()
    validate(c, nproc, microbatch)
    plan = budget_plan(c)
    # The packaged runner has a fixed config; prevent a misleading reproduction command.
    is_final = Path(args.config).resolve() == (ROOT/'configs/experiments/final.json').resolve()
    if not args.no_package and not is_final:
        raise ValueError('Only final.json can be packaged by runs/experiment.sh. Use --no-package for pilots.')
    # A fresh clone already contains the published final run. Keep each reproduction
    # with its own cache, while preserving the paths used by the pilot analyses.
    base = Path(os.environ.get('NANOCHAT_BASE_DIR', ROOT/'artifacts/final')).resolve()
    out = (base if is_final else ROOT)/'results'/c['tag']
    cmds = commands(c,nproc,microbatch,out,not args.no_package,device)
    print(json.dumps(plan,indent=2), flush=True)
    for cmd in cmds:
        print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if device == 'cuda' and (not torch.cuda.is_available() or torch.cuda.device_count() < nproc):
        raise RuntimeError('Requested CUDA GPUs unavailable')
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Apple Metal unavailable')
    if device not in ('mps', 'cuda'):
        raise RuntimeError('Choose an available GPU: DEVICE_TYPE=mps or cuda')
    os.environ['NANOCHAT_BASE_DIR'] = str(base)
    for kind in (() if args.resume else ('base_checkpoints','chatsft_checkpoints')):
        if (base/kind/c['tag']).exists():
            raise FileExistsError(f'Checkpoint tag already exists under {base/kind}; choose a fresh cache or tag.')
    if args.resume:
        if not (out/'recipe.json').exists() or json.loads((out/'recipe.json').read_text()) != c:
            raise ValueError('Resume requires an existing, identical recipe')
    hashes = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
              for folder in ('nanochat','scripts','project','tasks','solvers','configs','runs')
              for f in (ROOT/folder).rglob('*') if f.suffix in ('.py','.json','.sh') and '__pycache__' not in str(f)}
    provenance={'source_sha256':hashes,'commands':cmds,'nproc':nproc,
        'device_batch_size':microbatch,'torch':torch.__version__,'device':device,
        'gpu':torch.cuda.get_device_name() if device == 'cuda' else 'Apple Metal',
        'compute_dtype':os.environ.get('NANOCHAT_DTYPE', 'auto'),
        'python':sys.version,'cache':str(base)}
    if args.resume:
        old=json.loads((out/'provenance.json').read_text())
        for key in ('source_sha256','commands','nproc','device_batch_size','compute_dtype','cache'):
            if old[key] != provenance[key]:
                raise ValueError(f'Resume provenance changed: {key}')
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out/'recipe.json').write_text(json.dumps(c,indent=2))
        (out/'planned_compute.json').write_text(json.dumps(plan,indent=2))
        (out/'data_card_narrative.json').write_text(json.dumps(data_card(c),indent=2))
        (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    state_path=out/'progress.json'
    state=json.loads(state_path.read_text()) if args.resume and state_path.exists() else {'completed':[]}
    def save_state():
        tmp=state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state,indent=2));tmp.replace(state_path)
    for i,original_cmd in enumerate(cmds):
        if i in state['completed']:
            continue
        cmd=list(original_cmd)
        tokenizer_stamp=base/'tokenizer/official_build.json'
        def tokenizer_signature():
            source=json.loads((base/'data/fineweb/manifest.json').read_text())
            return {'fineweb':source['fingerprint'],
                    'tokenizer_sha256':hashlib.sha256((base/'tokenizer/tokenizer.pkl').read_bytes()).hexdigest(),
                    'token_bytes_sha256':hashlib.sha256((base/'tokenizer/token_bytes.pt').read_bytes()).hexdigest(),
                    'recipe':'official defaults: 2B chars, 32768 vocabulary'}
        if 'scripts.tok_train' in cmd and tokenizer_stamp.exists():
            try:
                reusable=json.loads(tokenizer_stamp.read_text()) == tokenizer_signature()
            except (OSError, ValueError, KeyError):
                reusable=False
            if reusable:
                print('Reusing verified official tokenizer from this cache',flush=True)
                state['completed'].append(i);save_state();continue
        if args.resume and 'scripts.base_train' in cmd:
            ckpt=base/'base_checkpoints'/c['tag']
            candidates=[]
            for meta in ckpt.glob('meta_*.json'):
                step=int(meta.stem.split('_')[1])
                if (ckpt/f'model_{step:06d}.pt').is_file() and (ckpt/f'optim_{step:06d}_rank0.pt').is_file():
                    candidates.append(step)
            if candidates:
                cmd += [f'--resume-from-step={max(candidates)}']
        module=next((x for x in cmd if x.startswith('scripts.')), 'stage')
        state.update(active_stage=module, status='running');save_state()
        with (out/f'{i:02d}_{module.replace(".","_")}.log').open('a' if args.resume else 'w') as log:
            print(f'Starting stage {i+1}/{len(cmds)}: {shlex.join(cmd)}', flush=True)
            try:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            except BaseException:
                state.update(status='interrupted_or_failed');save_state();raise
            if 'scripts.tok_train' in cmd:
                tokenizer_stamp.write_text(json.dumps(tokenizer_signature(),indent=2))
            state['completed'].append(i);save_state()
            print(f'Completed stage {i+1}/{len(cmds)}', flush=True)
    if not args.no_package:
        manifests=json.loads((out/'submission/data_manifest.json').read_text())
        result=json.loads((out/'packaged_validation.json').read_text())
        if manifests['problems'] or result['budget']['total_flops'] > BUDGET:
            raise RuntimeError('Submission failed strict data/budget verification; inspect artifacts.')
    state.update(status='complete',active_stage=None);save_state()
    print(f'Finished: {out}',flush=True)


if __name__ == '__main__':
    main()
