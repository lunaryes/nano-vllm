# Experimental async FP8 FlashAttention backend

Implemented against FlashAttention **v2.7.4.post1**. Select it with
`fp8_decode_backend="flash_async"`; the default remains `triton`. The scalar
CUDA backend is still available as `flash`. A missing async entry raises an error.

## Supported validation build

RTX 4060 (SM89), PyTorch 2.8.0+cu128, CUDA 12.8. The isolated build is
forward-only for aligned head_dim 64/128; ALiBi, local windows, softcap,
dropout and uneven-K templates are disabled. It is not a full FlashAttention
release. The installed library is not overwritten.

See [the Qwen3-1.7B report](../docs/fp8_kv_cache_report.md) for correctness,
capacity, throughput and costs, and [experiment commands](../tools/README.md).

## Loading design

```text
Paged FP8 global memory
  -> 16-byte cp.async into one raw shared tile
  -> original K/V wait point
  -> packed conversion + existing scales
  -> 16-byte writes into the original BF16/FP16 swizzled shared tile
  -> original shared/register copy, MMA, online softmax, split combine
```

The raw staging buffer is reused by K and V, adds 16 KiB, and never holds a full
cache. Next-K prefetch remains before current PV computation. A CTA barrier
at the end of conversion prevents staging reuse before all readers finish.
Only async launches allocate the extra dynamic bytes. Maximum dynamic capacity
is stable across A/B/C/D so an A launch cannot lower the limit needed by a
previously captured D graph. K scale remains in K conversion in this version;
Q scaling and softmax/PV formulas are unchanged.

The new CUDA entry requires contiguous E4M3FN caches, per-dim FP32 K scale,
per-slot/head FP32 V scale, paged addressing with page size divisible by 256,
head_dim 64/128 and one Query token. Append-KV, RoPE, ALiBi, local windows,
left padding and softcap are rejected; RoPE/cache writes occur in nano-vLLM.

## Reproduce from a clean checkout

Use project-supported Python 3.10–3.12, compatible PyTorch, CUDA/nvcc, ninja,
wheel, setuptools and psutil. Do not replace the installed FlashAttention to test.
From the nano-vLLM root on Linux:

```sh
ROOT=$PWD
git clone --depth 1 --branch v2.7.4.post1 --recurse-submodules --shallow-submodules \
  https://github.com/Dao-AILab/flash-attention.git third_party/flash-attention
python tools/patch_flash_attention.py third_party/flash-attention
python tools/patch_flash_async.py third_party/flash-attention
python tools/prepare_flash_validation.py third_party/flash-attention third_party/fa_async_validation
(cd third_party/fa_async_validation && \
  CUDA_HOME=/usr/local/cuda FLASH_ATTENTION_FORCE_BUILD=TRUE \
  FLASH_ATTN_CUDA_ARCHS=89 TORCH_CUDA_ARCH_LIST=8.9 \
  MAX_JOBS=2 NVCC_THREADS=1 \
  "$ROOT/.venv/bin/python" setup.py build_ext --inplace)
```

Alternatively apply `cuda/flash-attention-v2.7.4.post1-fp8.patch` to a clean
upstream tree instead of running the two patch generators. It includes A/B/C
and async D and passed `git apply --check` against the official PyPI sdist.
Do not apply both methods. The official sdist includes CUTLASS, useful where
GitHub cloning is unavailable. `tools/export_flash_async_patch.py` regenerates
and apply-checks this combined patch from the official sdist archive.

The preparation script creates a separate validation tree, leaves the input
checkout unchanged, and records disabled templates in `VALIDATION_SCOPE.txt`.
Verify actual nvcc flags include `compute_89,code=sm_89`.

## Run checks / inference

```sh
export PYTHONPATH="$PWD/third_party/fa_async_validation:$PWD"
.venv/bin/python tools/validate_async_fp8.py
.venv/bin/python tools/bench_async_fp8_decode.py
.venv/bin/python tools/smoke_async_model.py --model /path/to/Qwen3-1.7B
```

With that same PYTHONPATH, construct:

```python
llm = LLM(model_path, fp8_decode_backend="flash_async")
```
