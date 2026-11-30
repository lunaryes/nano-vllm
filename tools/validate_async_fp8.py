"""Long-context, shuffled-page and dtype regression: async FP8 vs scalar FP8."""
import json
import os
import importlib.util
import unittest
from pathlib import Path
import torch
import flash_attn_2_cuda as ext

root=Path(__file__).resolve().parents[1]
os.environ['NANOVLLM_TEST_FLASH_FP8']='1'
spec=importlib.util.spec_from_file_location('async_gpu_gates',root/'tests/test_fp8_kvcache.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
if not m.AVAILABLE:raise SystemExit('CUDA required; skipped GPU tests are not a pass')
m.flash_backend.flash_paged_decode=m.flash_backend.flash_async_paged_decode
m.kernels.paged_decode=m.flash_backend.flash_async_paged_decode
result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(m))
if not result.wasSuccessful():raise SystemExit(1)

rows=[]
for dim in [64,128]:
 for group in [1,2,4]:
  for length in [1,33,257,512,4096]:
   torch.manual_seed(1234)
   h,page,batch=2,256,3
   counts=[(length+255)//256,((max(1,length//2))+255)//256,0]
   total=sum(counts);width=max(counts)
   pool=torch.randperm(total,device='cuda').int()
   tables=torch.full((batch,width),-1,device='cuda',dtype=torch.int32)
   offset=0
   for i,n in enumerate(counts):tables[i,:n]=pool[offset:offset+n];offset+=n
   lens=torch.tensor([length,max(1,length//2),0],device='cuda',dtype=torch.int32)
   k=torch.randn(total,page,h,dim,device='cuda',dtype=torch.bfloat16)
   v=torch.randn_like(k);ks=torch.linspace(.01,.05,dim,device='cuda')
   vs=v.float().abs().amax(-1).clamp_min(1e-8)/448
   kq=(k.float()/ks).clamp(-448,448).to(torch.float8_e4m3fn)
   vq=(v.float()/vs[...,None]).clamp(-448,448).to(torch.float8_e4m3fn)
   for dtype in [torch.bfloat16,torch.float16]:
    q=torch.randn(batch,1,h*group,dim,device='cuda',dtype=dtype)
    for splits in [0,1,2]:
     args=[q,kq,vq,None,None,lens,None,None,None,None,tables,None,None,dim**-.5,False,-1,-1,0.,False,splits,ks,vs]
     old=ext.fwd_kvcache_fp8(*args)[0]
     new=ext.fwd_kvcache_fp8_async(*args)[0]
     error=(old[:2].float()-new[:2].float()).abs()
     row=dict(dim=dim,group=group,length=length,dtype=str(dtype),splits=splits,max_abs=error.max().item(),mismatches=int((old[:2]!=new[:2]).sum()))
     rows.append(row)
     torch.testing.assert_close(new[:2],old[:2],atol=2e-3,rtol=2e-2)
     assert torch.isfinite(new).all()
p=Path('experiments/results/async_fp8_matrix.json');p.parent.mkdir(parents=True,exist_ok=True)
p.write_text(json.dumps(dict(extension=ext.__file__,rows=rows),indent=2))
print('PASS',len(rows),'cases; bitwise differing cases:',sum(r['mismatches']!=0 for r in rows),'max error:',max(r['max_abs'] for r in rows))
