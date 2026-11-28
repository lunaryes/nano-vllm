"""Patch a clean FlashAttention v2.7.4.post1 checkout in place.

Usage: python tools/patch_flash_attention.py /path/to/flash-attention
No downloading or installing occurs here. All edits are validated before writes.
"""
import argparse
from pathlib import Path
import re
import subprocess

TAG = 'v2.7.4.post1'
ROOT = Path(__file__).resolve().parents[1]

def patch_sources(root):
    api_path = root / 'csrc/flash_attn/flash_api.cpp'
    kernel_path = root / 'csrc/flash_attn/src/flash_fwd_kernel.h'
    params_path = root / 'csrc/flash_attn/src/flash.h'
    api, kernel, params = [p.read_text() for p in (api_path, kernel_path, params_path)]
    if 'mha_fwd_kvcache_fp8' in api:
        raise ValueError('checkout is already patched; use a clean checkout')
    start = api.index('std::vector<at::Tensor>\nmha_fwd_kvcache(')
    end = api.index('\n} // namespace', start)
    original = api[start:end]
    # Separate entry point: preserve the upstream Python and CUDA ABI.
    fp8 = original.replace('mha_fwd_kvcache(', 'mha_fwd_kvcache_fp8(', 1)
    fp8, count = re.subn(r'int num_splits\s*\)',
        'int num_splits, const at::Tensor &fp8_k_scale, const at::Tensor &fp8_v_scale\n                 )', fp8, count=1)
    if count != 1:
        raise ValueError('unexpected upstream kvcache signature')
    for cache in ('kcache', 'vcache'):
        pattern = rf'TORCH_CHECK\({cache}\.dtype\(\) == q_dtype, [^;]+;'
        fp8, count = re.subn(pattern,
            f'TORCH_CHECK({cache}.scalar_type() == at::ScalarType::Float8_e4m3fn, "FP8 E4M3FN cache required");', fp8)
        if count != 1:
            raise ValueError('unexpected cache dtype check')
    marker = '    const auto sizes = q.sizes();'
    checks = '''    TORCH_CHECK(paged_KV && seqlens_k_.has_value(), "FP8 requires paged KV and device lengths");
    TORCH_CHECK(q.size(1) == 1 && q.size(3) % 8 == 0, "FP8 decode requires one query and head_dim divisible by 8");
    TORCH_CHECK(!k_.has_value() && !v_.has_value() && !rotary_cos_.has_value() && !rotary_sin_.has_value(), "write cache / RoPE before FP8 decode");
    TORCH_CHECK(!leftpad_k_.has_value() && !alibi_slopes_.has_value() && window_size_left == -1 && window_size_right == -1 && softcap == 0, "unsupported FP8 decode options");
    TORCH_CHECK(kcache.is_contiguous() && vcache.is_contiguous(), "FP8 caches must be contiguous");
    for (const auto &scale : {fp8_k_scale, fp8_v_scale}) {
        TORCH_CHECK(scale.is_cuda() && scale.device() == q.device() && scale.scalar_type() == at::ScalarType::Float && scale.is_contiguous(), "scales must be contiguous CUDA FP32 on Q device");
    }
    TORCH_CHECK(kcache.device() == q.device() && vcache.device() == q.device() && block_table.device() == q.device() && seqlens_k_.value().device() == q.device(), "all tensors must be on Q device");
    CHECK_SHAPE(fp8_k_scale, q.size(3));
    CHECK_SHAPE(fp8_v_scale, kcache.size(0), kcache.size(1), kcache.size(2));
'''
    assert fp8.count(marker) == 1
    fp8 = fp8.replace(marker, checks + marker)
    marker = '    at::Tensor k, v, k_padded, v_padded;'
    assert fp8.count(marker) == 1
    fp8 = fp8.replace(marker, '''    params.nanovllm_k_scale = fp8_k_scale.data_ptr<float>();
    params.nanovllm_v_scale = fp8_v_scale.data_ptr<float>();
''' + marker)
    api = api[:end] + '\n' + fp8 + api[end:]
    binding = '    m.def("fwd_kvcache",'
    index = api.index(binding)
    api = api[:index] + '    m.def("fwd_kvcache_fp8", &FLASH_NAMESPACE::mha_fwd_kvcache_fp8, "Nano-vLLM FP8 paged decode");\n' + api[index:]
    # All ordinary forward/backward calls initialize these fields to null via params = {}.
    marker = 'struct Flash_fwd_params'
    index = params.index('{', params.index(marker)) + 1
    params = params[:index] + '\n    const float *nanovllm_k_scale;\n    const float *nanovllm_v_scale;\n' + params[index:]
    start = kernel.index('inline __device__ void compute_attn_1rowblock_splitkv(')
    end = kernel.index('inline __device__ void combine_attn_seqk_parallel', start)
    body = kernel[start:end]
    pattern = r'FLASH_NAMESPACE::copy<[^;]+?>\(\s*gmem_tiled_copy_QKV, t([KV])g\1, t\1s\1, tKVcKV, tKVpKV(?:,[^;]*?)?\s*\);'
    matches = list(re.finditer(pattern, body))
    if len(matches) != 6:
        raise ValueError(f'expected 6 split-KV K/V loads, found {len(matches)}; wrong upstream version')
    def replace(match):
        kind = match.group(1)
        # Prefetch K loads target the preceding block; the prologue uses n_block.
        previous = kind == 'K' and '/*Is_even_MN=*/true' in match.group()
        tile = 'n_block - 1' if previous else 'n_block'
        return (f'if (params.nanovllm_k_scale != nullptr) {{\n'
                f'            nanovllm_load_fp8_tile(params, s{kind}, bidb, bidh, {tile}, binfo.actual_seqlen_k, {str(kind == "V").lower()});\n'
                f'        }} else {{\n            {match.group()}\n        }}')
    body = re.sub(pattern, replace, body)
    kernel = kernel[:start] + body + kernel[end:]
    kernel = kernel.replace('#include "softmax.h"', '#include "softmax.h"\n#include "nanovllm_fp8_load.h"')
    return {api_path: api, kernel_path: kernel, params_path: params,
            kernel_path.parent / 'nanovllm_fp8_load.h': (ROOT / 'cuda/nanovllm_fp8_load.h').read_text()}

def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('checkout', type=Path)
    args = parser.parse_args()
    tag = subprocess.check_output(['git', '-C', str(args.checkout), 'describe', '--tags', '--exact-match'], text=True).strip()
    if tag != TAG:
        raise SystemExit(f'expected {TAG}, got {tag}')
    changes = patch_sources(args.checkout)
    for path, content in changes.items():
        path.write_text(content)
    print('Patched FlashAttention CUDA sources; rebuild with FLASH_ATTENTION_FORCE_BUILD=TRUE.')

if __name__ == '__main__':
    main()
