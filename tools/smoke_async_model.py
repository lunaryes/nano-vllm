"""Real-model smoke: mixed/chunked/prefix scheduling plus actual graph replay."""
import argparse
import json
from pathlib import Path
import torch
from nanovllm import LLM, SamplingParams
import flash_attn_2_cuda as extension

p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--backend',default='flash_async');p.add_argument('--kv-dtype',choices=['bf16','fp8'],default='fp8');p.add_argument('--out',default='experiments/results/model_smoke.json');a=p.parse_args()
llm=LLM(a.model,fp8_decode_backend=a.backend,kv_cache_dtype=a.kv_dtype,enforce_eager=False,max_model_len=512,
        max_num_batched_tokens=64,max_num_seqs=8,gpu_memory_utilization=.75)
runner=llm.model_runner
first={};graph_calls=[0];finite_rows=[0]
original_logits=runner.model.compute_logits
def checked_logits(hidden):
    logits=original_logits(hidden)
    assert torch.isfinite(logits).all(), 'non-finite model logits'
    finite_rows[0]+=logits.shape[0]
    return logits
runner.model.compute_logits=checked_logits
original_prefill=runner.prepare_prefill
original_run=runner.run_model
def prefill(seqs):
    for seq in seqs:first.setdefault(seq.seq_id,seq.num_cached_tokens)
    return original_prefill(seqs)
def run(ids,positions,is_uniform):
    if is_uniform and not runner.enforce_eager and ids.size(0)<=512:graph_calls[0]+=1
    return original_run(ids,positions,is_uniform)
runner.prepare_prefill=prefill;runner.run_model=run
prompts=['Explain what a GPU does in one sentence.','Explain memory bandwidth. '*90,'Describe a cache. '*40]
rounds=[]
for index in range(2):
    first.clear();before=graph_calls[0]
    outputs=llm.generate(prompts,SamplingParams(temperature=.6,max_tokens=4,ignore_eos=True),use_tqdm=False)
    assert all(len(x['token_ids'])==4 for x in outputs)
    row=dict(round=index,initial_cached_tokens=list(first.values()),graph_calls=graph_calls[0]-before,outputs=outputs)
    rounds.append(row);print(json.dumps(row),flush=True)
assert graph_calls[0]>0
assert max(rounds[1]['initial_cached_tokens'])>=256,'prefix cache was not exercised'
result=dict(extension=extension.__file__,model=a.model,kv_dtype=a.kv_dtype,backend=a.backend,finite_logit_rows=finite_rows[0],graph_calls=graph_calls[0],rounds=rounds)
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2))
print('MODEL/GRAPH/PREFIX SMOKE PASS',flush=True)
