"""Summarize official outputs, with paired stratified bootstrap comparisons."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import statistics

SUBSETS = ('math/arithmetic', 'math/gsm8k_easy', 'code/python_math', 'code/mbpp_easy')
EXPECTED = dict(zip(SUBSETS, (200,147,200,91)))


def read_records(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Records must be nonempty with unique IDs')
    for r in rows:
        if type(r['correct']) is not bool or f'{r["family"]}/{r["subset"]}' not in SUBSETS:
            raise ValueError('Invalid official record')
    return rows


def summarize(rows):
    groups = {key:[r for r in rows if f'{r["family"]}/{r["subset"]}' == key] for key in SUBSETS}
    stats = {k:{'n':len(rs),'correct':sum(r['correct'] for r in rs),
                'accuracy':statistics.mean(r['correct'] for r in rs) if rs else None}
             for k,rs in groups.items()}
    complete = all(stats[k]['n'] == EXPECTED[k] for k in SUBSETS)
    # The final score requires all four complete subsets.
    score = statistics.mean(v['accuracy'] for v in stats.values()) if complete else None
    return {'full_validation':complete,'final_score':score,'subsets':stats,
            'mean_tokens':statistics.mean(r.get('tokens',0) for r in rows),
            'over_allowance':sum(r.get('over_allowance',False) for r in rows),
            'empty_outputs':sum(not r.get('output','').strip() for r in rows)}


def paired_bootstrap(left, right, draws=2000, seed=1337):
    a,b = {r['id']:r for r in left},{r['id']:r for r in right}
    if a.keys() != b.keys():
        raise ValueError('Paired comparison requires the exact same problem IDs')
    deltas = {k:[] for k in SUBSETS}
    for id,r in a.items():
        s=b[id]
        if (r['family'],r['subset']) != (s['family'],s['subset']):
            raise ValueError('Subset mismatch')
        deltas[f'{r["family"]}/{r["subset"]}'].append(int(s['correct'])-int(r['correct']))
    if any(not d for d in deltas.values()):
        raise ValueError('All four subsets required for comparisons')
    rng=random.Random(seed)
    samples=sorted(statistics.mean(statistics.mean(rng.choices(d,k=len(d))) for d in deltas.values())
                   for _ in range(draws))
    return {'delta_right_minus_left':statistics.mean(statistics.mean(d) for d in deltas.values()),
            'ci95':[samples[int(.025*draws)],samples[min(draws-1,int(.975*draws))]],
            'draws':draws,'seed':seed,
            'note':'Problem-sampling uncertainty conditional on these trained models; not training-seed uncertainty.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('outputs',nargs='+')
    p.add_argument('--out',default='results/analysis')
    args=p.parse_args()
    dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
    all_rows={str(Path(path)):read_records(path) for path in args.outputs}
    results={path:summarize(rows) for path,rows in all_rows.items()}
    comparisons={}
    first=next(iter(all_rows))
    for path,rows in list(all_rows.items())[1:]:
        if results[first]['full_validation'] and results[path]['full_validation']:
            comparisons[path]=paired_bootstrap(all_rows[first],rows)
    (dest/'summary.json').write_text(json.dumps({'runs':results,'reference':first,'paired_comparisons':comparisons},indent=2))
    with (dest/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['run','complete','final_score_percent',*SUBSETS])
        for path,s in results.items():
            pct=lambda x: '' if x is None else 100*x
            writer.writerow([path,s['full_validation'],pct(s['final_score']),*[pct(s['subsets'][k]['accuracy']) for k in SUBSETS]])
    with (dest/'errors.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['run','id','subset','tokens','over_allowance','output'])
        for path,rows in all_rows.items():
            for r in rows:
                if not r['correct']:
                    writer.writerow([path,r['id'],r['subset'],r.get('tokens'),r.get('over_allowance'),r.get('output')])
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
