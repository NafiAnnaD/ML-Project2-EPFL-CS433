"""Compare train and held-out loss on matched samples.

Both splits use the same assistant-token mask, context cap and token-weighted NLL.
Train means the training partition, not a guarantee each row was seen in training.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random


def select_indices(size, count, seed):
    """Return reproducible unique sample indices without replacement."""
    if size <= 0 or count <= 0:
        raise ValueError('Nonempty data and positive sample count required')
    return sorted(random.Random(seed).sample(range(size), min(size, count)))


def shifted_targets(ids, mask):
    """Align assistant supervision with next-token targets, excluding prompts."""
    if len(ids) != len(mask) or len(ids) < 2:
        raise ValueError('Token IDs and mask must have equal length >= 2')
    return ids[:-1], [token if active else -1 for token, active in zip(ids[1:], mask[1:])]


def aggregate(rows):
    """Compute cross entropy weighted by the number of supervised tokens."""
    n = sum(r['supervised_tokens'] for r in rows)
    if n == 0:
        raise ValueError('No supervised tokens in sample')
    nll = sum(r['nll_sum'] for r in rows) / n
    return {'examples': len(rows), 'supervised_tokens': n,
            'nll_nats_per_token': nll, 'perplexity': math.exp(nll),
            'truncated_examples': sum(r['truncated'] for r in rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--sources', nargs='+', default=['gsm8k', 'mbpp'])
    p.add_argument('--examples', type=int, default=64)
    p.add_argument('--seed', type=int, default=1274)
    p.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    if Path(args.out).exists():
        raise FileExistsError('Use a fresh output path to preserve diagnostic history')
    if args.examples <= 0 or args.threads <= 0:
        p.error('examples and threads must be positive')
    import torch
    from nanochat.checkpoint_manager import load_model_spec
    from nanochat.datapipe import fingerprints
    from tasks.registry import build_task
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, tokenizer, meta = load_model_spec(args.model, device, phase='eval')
    context = model.config.sequence_len
    records, summaries = [], {}
    source_fingerprints = fingerprints(args.sources, 'sft')
    with torch.inference_mode():
        for source in args.sources:
            train, val = build_task(source)
            if val is None:
                raise ValueError('A genuine held-out split is required: ' + source)
            hashes = {}
            summaries[source] = {}
            # Equal example counts per source, with independent deterministic draws.
            count = min(args.examples, len(train), len(val))
            for split, data in [('train', train), ('val', val)]:
                selected = []
                seed = int.from_bytes(hashlib.sha256(f'{args.seed}/{source}/{split}'.encode()).digest()[:8], 'big')
                for index in select_indices(len(data), count, seed):
                    conversation = data[index]
                    digest = hashlib.sha256(json.dumps(conversation, sort_keys=True).encode()).hexdigest()
                    hashes.setdefault(split, set()).add(digest)
                    ids, mask = tokenizer.render_conversation(conversation, max_tokens=context+2)
                    truncated = len(ids) > context+1
                    x, y = shifted_targets(ids[:context+1], mask[:context+1])
                    inputs = torch.tensor([x], dtype=torch.long, device=device)
                    targets = torch.tensor([y], dtype=torch.long, device=device)
                    n = sum(t != -1 for t in y)
                    if n == 0:
                        raise ValueError(f'No assistant targets: {source}/{split}/{index}')
                    losses = model(inputs, targets, loss_reduction='none').reshape_as(targets)
                    total = losses[targets != -1].float().sum().item()
                    row = dict(source=source, split=split, index=index, sha256=digest,
                               supervised_tokens=n, nll_sum=total, truncated=truncated)
                    records.append(row); selected.append(row)
                summaries[source][split] = aggregate(selected)
                print(source, split, summaries[source][split], flush=True)
            if hashes['train'] & hashes['val']:
                raise ValueError('Exact sampled conversation overlaps train/val: ' + source)
            summaries[source]['val_minus_train_nll'] = (
                summaries[source]['val']['nll_nats_per_token'] - summaries[source]['train']['nll_nats_per_token'])
    out = Path(args.out)
    if out.exists():
        raise FileExistsError('Use a fresh output path to preserve diagnostic history')
    out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(model=args.model, checkpoint_step=meta.get('step'), args=vars(args),
                  context=context, dtype=str(next(model.parameters()).dtype),
                  source_fingerprints=source_fingerprints, summaries=summaries, records=records,
                  limitations=['Diagnostic only; not the official task score or an independent test.',
                               'Train partition membership does not prove actual exposure.',
                               'Single model seed; small samples do not establish overfitting.',
                               'Both splits use identical truncation and assistant-only masking.'])
    out.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
