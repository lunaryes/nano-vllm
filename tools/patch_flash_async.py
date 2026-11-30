"""Incrementally add async FP8 to the A/B/C patched v2.7.4.post1 source tree."""
import argparse
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
def patch(root):
    paths={n:root/'csrc/flash_attn'/n for n in ['flash_api.cpp','src/flash.h','src/flash_fwd_kernel.h','src/flash_fwd_launch_template.h']}
    data={n:p.read_text(encoding='utf-8') for n,p in paths.items()}
    if 'kNanollmLoadAsyncFp8' in data['src/flash.h']:
        raise ValueError('already patched')
    if 'kNanollmLoadScalarBf16' not in data['src/flash.h']:
        raise ValueError('apply the A/B/C patch at revision 53dd633 first')
    data['src/flash.h']=data['src/flash.h'].replace('constexpr int kNanollmLoadScalarBf16 = 2;', 'constexpr int kNanollmLoadScalarBf16 = 2;\nconstexpr int kNanollmLoadAsyncFp8 = 3;')
    api=data['flash_api.cpp']
    start=api.index('std::vector<at::Tensor>\nmha_fwd_kvcache_fp8(')
    begin=api.index(') {',start)+2
    level=1;end=begin+1
    while level:
        level+=(api[end]=='{')-(api[end]=='}');end+=1
    clone=api[start:end].replace('mha_fwd_kvcache_fp8(', 'mha_fwd_kvcache_fp8_async(',1)
    clone=clone.replace('    params.nanovllm_k_scale =', '    params.nanovllm_load_mode = kNanollmLoadAsyncFp8;\n    params.nanovllm_k_scale =',1)
    clone=clone.replace('    const auto sizes = q.sizes();', '    TORCH_CHECK(q.size(3) == 64 || q.size(3) == 128, "async FP8 supports head dimensions 64/128");\n    const auto sizes = q.sizes();',1)
    api=api[:end]+'\n'+clone+'\n'+api[end:]
    mark='    m.def("fwd_kvcache_fp8",'
    i=api.index(mark)
    api=api[:i]+'    m.def("fwd_kvcache_fp8_async", &FLASH_NAMESPACE::mha_fwd_kvcache_fp8_async, "Async staged FP8 decode");\n'+api[i:]
    data['flash_api.cpp']=api
    kernel=data['src/flash_fwd_kernel.h']
    start=kernel.index('inline __device__ void compute_attn_1rowblock_splitkv(')
    end=kernel.index('inline __device__ void combine_attn_seqk_parallel',start)
    body=kernel[start:end]
    marker='    Tensor sVt = make_tensor(sV.data(),'
    body=body.replace(marker,'    auto nanovllm_raw = reinterpret_cast<unsigned char *>(smem_) + Kernel_traits::kSmemSize;\n'+marker,1)
    pattern=r'if \(params.nanovllm_k_scale != nullptr\) \{\s*nanovllm_load_fp8_tile\(params, s([KV]), bidb, bidh, (n_block(?: - 1)?), binfo.actual_seqlen_k, (false|true)\);'
    def load(m):
        return ('if (params.nanovllm_load_mode == kNanollmLoadAsyncFp8) {\n'
            f'            nanovllm_prefetch_fp8<kBlockN,kHeadDim>(params, nanovllm_raw, bidb, bidh, {m[2]}, binfo.actual_seqlen_k, {m[3]});\n'
            '        } else '+m[0])
    body,n=re.subn(pattern,load,body)
    if n!=6:raise ValueError(f'expected six FP8 loads, got {n}')
    begin=body.index('    int n_block = n_block_max - 1;')
    finish=body.index('    // Epilogue',begin)
    loop=body[begin:finish]
    pat=r'(?m)^(        FLASH_NAMESPACE::cp_async_wait<0>\(\);\n        __syncthreads\(\);)'
    stages=iter(['K','V','K','V'])
    def decode(m):
        kind=next(stages)
        return m[0]+f'\n        if (params.nanovllm_load_mode == kNanollmLoadAsyncFp8) {{\n            nanovllm_decode_fp8<kBlockN,kHeadDim>(params, nanovllm_raw, t{kind}s{kind}, tKVcKV, bidb, bidh, n_block, binfo.actual_seqlen_k, {str(kind=="V").lower()});\n        }}'
    loop,n=re.subn(pat,decode,loop)
    if n!=4:raise ValueError(f'expected four consumption barriers, got {n}')
    body=body[:begin]+loop+body[finish:]
    kernel=kernel[:start]+body+kernel[end:]
    kernel=kernel.replace('#include "nanovllm_fp8_load.h"','#include "nanovllm_fp8_load.h"\n#include "nanovllm_async_fp8_load.h"',1)
    data['src/flash_fwd_kernel.h']=kernel
    launch=data['src/flash_fwd_launch_template.h']
    start=launch.index('void run_flash_splitkv_fwd(');end=launch.index('\ntemplate<typename T, int Headdim',start)
    body=launch[start:end]
    body=body.replace('constexpr size_t smem_size = Kernel_traits::kSmemSize;', '''constexpr size_t raw_size = Kernel_traits::kHeadDim <= 128 ? Kernel_traits::kBlockN * Kernel_traits::kHeadDim : 0;
    constexpr size_t smem_capacity = Kernel_traits::kSmemSize + raw_size;
    const size_t smem_size = Kernel_traits::kSmemSize + (params.nanovllm_load_mode == kNanollmLoadAsyncFp8 ? raw_size : 0);''',1)
    # Use a stable capacity across all entries, so replaying a captured async graph
    # still works after an A/B/C eager launch changes the same kernel attribute.
    body=body.replace('if (smem_size >= 48 * 1024)', 'if (smem_capacity >= 48 * 1024)').replace('cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size','cudaFuncAttributeMaxDynamicSharedMemorySize, smem_capacity')
    data['src/flash_fwd_launch_template.h']=launch[:start]+body+launch[end:]
    result={paths[n]:s for n,s in data.items()}
    result[paths['src/flash.h'].parent/'nanovllm_async_fp8_load.h']=(ROOT/'cuda/nanovllm_async_fp8_load.h').read_text()
    return result

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('checkout',type=Path);a=p.parse_args()
    changes=patch(a.checkout)
    for path,s in changes.items():
        if path.exists():path.with_suffix(path.suffix+'.before-async').write_bytes(path.read_bytes())
        path.write_text(s,encoding='utf-8')
    print('Patched async FP8 path. Rebuild for SM89 and run the GPU gates.')
if __name__=='__main__':main()
