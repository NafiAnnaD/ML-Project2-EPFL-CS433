"""Collect evaluation scores and compute costs for completed runs."""
import ast
import csv
import json
from pathlib import Path
import numpy as np
from nanochat.compute import train_flops_by_term
from tasks.eval_suite import load_suite
from project.runner import ROOT
from project.analyze import SUBSETS, read_records, paired_bootstrap

out=ROOT/'report/evidence';out.mkdir(parents=True,exist_ok=True)
rows=[]
for path in sorted((ROOT/'results').glob('d8_*/validation.json')):
    result=json.loads(path.read_text())
    if result['summary']['num_problems']!=638:continue
    rows.append({'tag':path.parent.name,'score':result['summary']['final_score'],
                 'subsets':{k:v['accuracy'] for k,v in result['summary']['subsets'].items()},
                 'budget':result['budget'],'path':str(path.relative_to(ROOT))})
# Include completed evaluations only. Deduplicate shared pretraining stages
# when summing the inherited compute ledgers.
metas=[]
for row in rows:
    tag=ROOT/'artifacts/local/chatsft_checkpoints'/row['tag']
    files=sorted(tag.glob('meta_*.json'))
    if not files:
        raise ValueError(f"Missing checkpoint metadata for {row['tag']}")
    meta=json.loads(files[-1].read_text())
    if abs(meta['compute_ledger']['train_flops']-row['budget']['total_flops']) > 1e5:
        raise ValueError(f"Evaluated budget differs from stored checkpoint: {row['tag']}")
    metas.append(meta)
compute=train_flops_by_term(metas)
best=max(rows,key=lambda r:r['score'])
records=read_records(ROOT/'results'/best['tag']/'validation_outputs.jsonl')
rng=np.random.default_rng(1337)
boot=[]
for _ in range(5000):
    means=[]
    for key in SUBSETS:
        values=np.array([int(r['correct']) for r in records if f'{r["family"]}/{r["subset"]}'==key])
        means.append(rng.choice(values,len(values),replace=True).mean())
    boot.append(float(np.mean(means)))
items={r['id']:r for r in load_suite(str(ROOT/'data/val'))}
errors={'syntax_invalid':0,'expected_function_missing':0,'expected_function_present_but_failed':0}
examples=[]
for r in records:
    if r['subset']!='mbpp_easy':continue
    try:tree=ast.parse(r['output'])
    except (SyntaxError,ValueError):errors['syntax_invalid']+=1;continue
    names=[x.name for x in tree.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))]
    key='expected_function_present_but_failed' if items[r['id']]['entry_point'] in names else 'expected_function_missing'
    if not r['correct']:errors[key]+=1
    if len(examples)<6:examples.append({'id':r['id'],'expected_function':items[r['id']]['entry_point'],'output':r['output']})
base=read_records(ROOT/'results/d8_local_final/validation_outputs.jsonl')
paired=paired_bootstrap(base,records,draws=5000)
manifests=json.loads((ROOT/'results/optimization/packages/d8_sft_balanced/submission/data_manifest.json').read_text())
data=[{'name':m['name'],'kind':m['kind'],'counts':m['counts'],'fingerprint':m['fingerprint']} for m in manifests['sources']]
summary={'completed_full_evaluations':len(rows),'runs':rows,'best':best,'best_score_conditional_ci95':np.quantile(boot,[.025,.975]).tolist(),
 'paired_vs_initial':paired,'unique_completed_local_lineage_flops':compute,
 'compute_caveat':'Checkpoint metadata for fully evaluated d8 lineages only, deduplicated by ledger stage UID. In-progress d12 excluded. Includes selected lineage once and completed exploration. Excludes smoke runs, diagnostics, inference, data work and any interrupted work not retained in a checkpoint.',
 'mbpp_error_counts':errors,'examples':examples,'selected_data_manifests':data,
 'statistical_limit':'Bootstrap is conditional on the fitted models and repeatedly used validation suite. It is not a hidden-test confidence interval and excludes training-seed and model-selection uncertainty.'}
(out/'empirical.json').write_text(json.dumps(summary,indent=2)+'\n')
with (out/'all_scores.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['model','score_percent',*SUBSETS,'training_flops'])
    for r in rows:w.writerow([r['tag'],100*r['score'],*[100*r['subsets'][k] for k in SUBSETS],r['budget']['total_flops']])
print(json.dumps({k:summary[k] for k in ['completed_full_evaluations','best_score_conditional_ci95','paired_vs_initial','unique_completed_local_lineage_flops','mbpp_error_counts']},indent=2))
