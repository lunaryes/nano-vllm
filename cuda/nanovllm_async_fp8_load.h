#pragma once
#include <cutlass/float8.h>
#include <cutlass/numeric_conversion.h>

// The page size is a multiple of 256 and Rows is 128 or 256: a tile never
// crosses a page. All addresses are computed once per 16-byte vector.
template<int Rows, int Cols, class Params>
__device__ __forceinline__ void nanovllm_prefetch_fp8(
    Params const &p, unsigned char *raw, int batch, int head,
    int block, int length, bool value) {
    const int first = block * Rows;
    const int kv_head = head / p.h_h_k_ratio;
    const int page = first < length ? p.block_table[batch * p.block_table_batch_stride + first / p.page_block_size] : 0;
    const int64_t slot = int64_t(page) * p.page_block_size + first % p.page_block_size;
    const auto src = reinterpret_cast<unsigned char const *>(value ? p.v_ptr : p.k_ptr);
    #pragma unroll
    for (int vec = threadIdx.x; vec < Rows * Cols / 16; vec += blockDim.x) {
        const int row = vec / (Cols / 16), col = (vec % (Cols / 16)) * 16;
        const int valid = first + row < length && col < p.d ? 16 : 0;
        const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(raw + vec * 16));
        auto source = src + ((slot + row) * p.h_k + kv_head) * p.d + col;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                     "r"(shared), "l"(source), "r"(valid) : "memory");
    }
}

// Reuse upstream's copy partition. Unroll the vector axis, keep the row
// fragment loop rolled, and write with the original 16-byte copy granularity.
template<int Rows, int Cols, class Params, class Dest, class Coords>
__device__ __forceinline__ void nanovllm_decode_fp8(
    Params const &p, unsigned char const *raw, Dest dst, Coords coord,
    int batch, int head, int block, int length, bool value) {
    using Element = typename Dest::value_type;
    constexpr int Pack = decltype(cute::size<0>(dst))::value;
    const int first = block * Rows;
    const int kv_head = head / p.h_h_k_ratio;
    const int page = first < length ? p.block_table[batch * p.block_table_batch_stride + first / p.page_block_size] : 0;
    const int64_t first_slot = int64_t(page) * p.page_block_size + first % p.page_block_size;
    #pragma unroll 1
    for (int m = 0; m < cute::size<1>(dst); ++m) {
        #pragma unroll
        for (int k = 0; k < cute::size<2>(dst); ++k) {
            cutlass::Array<cutlass::float_e4m3_t, Pack> input;
            #pragma unroll
            for (int v = 0; v < Pack; ++v) {
                const int row = cute::get<0>(coord(v,m,k));
                const int dim = cute::get<1>(coord(v,m,k));
                input[v] = cutlass::float_e4m3_t::bitcast(raw[row * Cols + dim]);
            }
            auto decoded = cutlass::NumericArrayConverter<float, cutlass::float_e4m3_t, Pack>{}(input);
            alignas(16) cutlass::Array<Element, Pack> converted;
            #pragma unroll
            for (int v = 0; v < Pack; ++v) {
                const int row = cute::get<0>(coord(v,m,k));
                const int dim = cute::get<1>(coord(v,m,k));
                float scale = 0.f;
                if (dim < p.d && first + row < length) {
                    scale = value ? p.nanovllm_v_scale[(first_slot + row) * p.h_k + kv_head] : p.nanovllm_k_scale[dim];
                }
                converted[v] = Element(decoded[v] * scale);
            }
            static_assert(Pack == 8 && sizeof(Element) == 2, "16-byte BF16/FP16 copy atom required");
            auto registers = cute::make_tensor(converted.data(), cute::make_layout(cute::Int<Pack>{}));
            cute::copy(cute::Copy_Atom<cute::UniversalCopy<cute::uint128_t>, Element>{},
                       registers, dst(cute::_,m,k));
        }
    }
    // All raw-tile readers must finish before the next K/V prefetch reuses it.
    __syncthreads();
}
