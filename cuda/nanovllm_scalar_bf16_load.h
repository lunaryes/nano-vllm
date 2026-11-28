// Control experiment for the FP8 loader: identical scalar load path (thread
// striping, token/dim/paged-slot math, head mapping, shared-memory writes,
// bounds masking) but reading BF16 directly -- no FP8 type, no dequant, no
// scale read/multiply, no rounding. Included by the patched split-KV kernel.
#pragma once

// params.nanovllm_load_mode == kNanollmLoadScalarBf16 (declared in flash.h)
// selects this loader.

template<class Params, class SharedTensor>
__device__ __forceinline__ void nanovllm_load_scalar_bf16_tile(
    Params const &p, SharedTensor dst, int batch, int head,
    int block, int actual_length, bool is_value) {
    using Element = typename SharedTensor::value_type;
    const int rows = cute::size<0>(dst);
    const int cols = cute::size<1>(dst);
    const int kv_head = head / p.h_h_k_ratio;
    auto src = reinterpret_cast<Element const *>(is_value ? p.v_ptr : p.k_ptr);
    for (int i = threadIdx.x; i < rows * cols; i += blockDim.x) {
        const int row = i / cols, dim = i % cols;
        const int token = block * rows + row;
        Element value(0.f);
        if (token < actual_length && dim < p.d) {
            const int page = p.block_table[batch * p.block_table_batch_stride + token / p.page_block_size];
            const int64_t slot = int64_t(page) * p.page_block_size + token % p.page_block_size;
            const int64_t index = (slot * p.h_k + kv_head) * p.d + dim;
            value = src[index];
        }
        dst(row, dim) = value;
    }
}
