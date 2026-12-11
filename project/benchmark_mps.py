"""Disposable random-token hardware benchmark; no training data or checkpoint is saved."""
import argparse
import json
from pathlib import Path
import time
import statistics
import torch
from nanochat.gpt import GPT, GPTConfig

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--depth',type=int,default=12)
p.add_argument('--batch',type=int,default=1)
p.add_argument('--steps',type=int,default=4)
p.add_argument('--seq',type=int,default=1024)
p.add_argument('--out',required=True)
p.add_argument('--compile',action='store_true')
a=p.parse_args()
assert torch.backends.mps.is_available()
torch.manual_seed(42)
dim=((a.depth*64+127)//128)*128
with torch.device('meta'):
 model=GPT(GPTConfig(sequence_len=a.seq,vocab_size=32768,n_layer=a.depth,n_head=dim//128,n_kv_head=dim//128,n_embd=dim,window_pattern='L'))
model.to_empty(device='mps');model.init_weights()
optimizer=model.setup_optimizer()
if a.compile:model=torch.compile(model,dynamic=False)
x=torch.randint(0,32768,(a.batch,a.seq),device='mps')
y=torch.randint(0,32768,(a.batch,a.seq),device='mps')
rows=[]
for i in range(a.steps):
 torch.mps.synchronize();start=time.perf_counter()
 loss=model(x,y);loss.backward()
 torch.mps.synchronize();fb=time.perf_counter()-start
 optimizer.step();optimizer.zero_grad(set_to_none=True)
 torch.mps.synchronize();elapsed=time.perf_counter()-start
 row={'step':i,'seconds':elapsed,'forward_backward_seconds':fb,'loss':float(loss.detach().cpu()),'allocated_gb':torch.mps.current_allocated_memory()/1e9,'driver_gb':torch.mps.driver_allocated_memory()/1e9}
 rows.append(row);print(json.dumps(row),flush=True)
steady=rows[1:]
seconds=statistics.median(r['seconds'] for r in steady)
fb=statistics.median(r['forward_backward_seconds'] for r in steady)
result={'diagnostic_only':True,'depth':a.depth,'sequence_length':a.seq,'microbatch':a.batch,'rows':rows,'tokens_per_second_including_optimizer':a.batch*a.seq/seconds,'forward_backward_tokens_per_second':a.batch*a.seq/fb,'flops_per_token':model.estimate_flops(),'estimated_hours_for_3e18_forward_backward':3e18/model.estimate_flops()/(a.batch*a.seq/fb)/3600,'note':'Short synchronized benchmark. No checkpoint retained. Sustained thermal performance, data loading and evaluation may be slower.'}
Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
