// Loaded by the patched FlashAttention 2 split-KV forward kernel.
// Keep the original shared-memory layout and MMA/softmax/combine code.
#pragma once
#include <cutlass/float8.h>

template<class Params, class SharedTensor>
__device__ __forceinline__ void nanovllm_load_fp8_tile(
    Params const &p, SharedTensor dst, int batch, int head,
    int block, int actual_length, bool is_value) {
    using Element = typename SharedTensor::value_type;
    const int rows = cute::size<0>(dst);
    const int cols = cute::size<1>(dst);
    const int kv_head = head / p.h_h_k_ratio;
    auto src = reinterpret_cast<cutlass::float_e4m3_t const *>(is_value ? p.v_ptr : p.k_ptr);
    auto scales = is_value ? p.nanovllm_v_scale : p.nanovllm_k_scale;
    for (int i = threadIdx.x; i < rows * cols; i += blockDim.x) {
        const int row = i / cols, dim = i % cols;
        const int token = block * rows + row;
        float value = 0.f;
        if (token < actual_length && dim < p.d) {
            const int page = p.block_table[batch * p.block_table_batch_stride + token / p.page_block_size];
            const int64_t slot = int64_t(page) * p.page_block_size + token % p.page_block_size;
            const int64_t index = (slot * p.h_k + kv_head) * p.d + dim;
            const float scale = is_value ? scales[slot * p.h_k + kv_head] : scales[dim];
            value = float(src[index]) * scale;
        }
        dst(row, dim) = Element(value);
    }
}
