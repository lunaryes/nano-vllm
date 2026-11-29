import torch
from torch import nn
from flash_attn import flash_attn_varlen_func

from nanovllm.layers.fp8_kvcache import store_kvcache, paged_decode, gather_kvcache
from nanovllm.utils.context import get_context


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.decode_backend = "triton"
        self.kv_dtype = "fp8"
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = self.v_scale = torch.tensor([])
        self.register_buffer('k_scale', torch.ones(head_dim, dtype=torch.float32), persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        if self.kv_dtype == "bf16":
            return self.forward_bf16(q, k, v)
        decode = paged_decode
        if self.decode_backend == "flash":
            from nanovllm.layers.flash_fp8 import flash_paged_decode
            decode = flash_paged_decode
        elif self.decode_backend == "flash_async":
            from nanovllm.layers.flash_fp8 import flash_async_paged_decode
            decode = flash_async_paged_decode
        context = get_context()
        cached = self.k_cache.numel() > 0
        if cached:
            store_kvcache(k, v, self.k_cache, self.v_cache, self.v_scale,
                          self.k_scale, context.slot_mapping)
        if not context.is_prefill:
            return decode(q, self.k_cache, self.v_cache, self.v_scale,
                                self.k_scale, context.block_tables,
                                context.context_lens, self.scale)

        if context.mixed_attention is not None:
            part = context.mixed_attention
            dt, ds = part["decode_tokens"], part["decode_seqs"]
            out = torch.empty_like(q)
            decoded = decode(
                q.index_select(0, dt), self.k_cache, self.v_cache, self.v_scale,
                self.k_scale, context.block_tables.index_select(0, ds),
                context.context_lens.index_select(0, ds), self.scale)
            out.index_copy_(0, dt, decoded)
            pt, ps = part["prefill_tokens"], part["prefill_seqs"]
            if pt.numel():
                pq = q.index_select(0, pt)
                if part["needs_cache"]:
                    pk, pv = gather_kvcache(
                        self.k_cache, self.v_cache, self.v_scale, self.k_scale,
                        context.block_tables.index_select(0, ps), part["cu_k"],
                        part["max_k"], part["total_k"], q.dtype)
                else:
                    pk, pv = k.index_select(0, pt), v.index_select(0, pt)
                prefetched = flash_attn_varlen_func(
                    pq, pk, pv, cu_seqlens_q=part["cu_q"], cu_seqlens_k=part["cu_k"],
                    max_seqlen_q=part["max_q"], max_seqlen_k=part["max_k"],
                    softmax_scale=self.scale, causal=True)
                out.index_copy_(0, pt, prefetched)
            return out

        # No prefix: use the original, unquantized K/V. Chunked/prefix
        # prefill gathers only the logical tokens needed by FlashAttention.
        if context.block_tables is not None:
            k, v = gather_kvcache(
                self.k_cache, self.v_cache, self.v_scale, self.k_scale,
                context.block_tables, context.cu_seqlens_k,
                context.max_seqlen_k, context.total_seqlen_k, q.dtype)
        return flash_attn_varlen_func(
            q, k, v,
            max_seqlen_q=context.max_seqlen_q,cu_seqlens_q=context.cu_seqlens_q,
            max_seqlen_k=context.max_seqlen_k,cu_seqlens_k=context.cu_seqlens_k,
            softmax_scale=self.scale, causal=True)

    def forward_bf16(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """Same scheduling semantics, BF16 cache, no scale metadata."""
        from nanovllm.layers.bf16_kvcache import (bf16_paged_decode,
                                                   gather_kvcache_bf16,
                                                   store_kvcache_bf16)
        context = get_context()
        if self.k_cache.numel() > 0:
            store_kvcache_bf16(k, v, self.k_cache, self.v_cache,
                               context.slot_mapping)
        if not context.is_prefill:
            return bf16_paged_decode(q, self.k_cache, self.v_cache,
                                     context.block_tables, context.context_lens,
                                     self.scale)

        if context.mixed_attention is not None:
            part = context.mixed_attention
            dt, ds = part["decode_tokens"], part["decode_seqs"]
            out = torch.empty_like(q)
            decoded = bf16_paged_decode(
                q.index_select(0, dt), self.k_cache, self.v_cache,
                context.block_tables.index_select(0, ds),
                context.context_lens.index_select(0, ds), self.scale)
            out.index_copy_(0, dt, decoded)
            pt, ps = part["prefill_tokens"], part["prefill_seqs"]
            if pt.numel():
                pq = q.index_select(0, pt)
                if part["needs_cache"]:
                    pk, pv = gather_kvcache_bf16(
                        self.k_cache, self.v_cache,
                        context.block_tables.index_select(0, ps), part["cu_k"],
                        part["max_k"], part["total_k"], q.dtype)
                else:
                    pk, pv = k.index_select(0, pt), v.index_select(0, pt)
                prefetched = flash_attn_varlen_func(
                    pq, pk, pv, cu_seqlens_q=part["cu_q"], cu_seqlens_k=part["cu_k"],
                    max_seqlen_q=part["max_q"], max_seqlen_k=part["max_k"],
                    softmax_scale=self.scale, causal=True)
                out.index_copy_(0, pt, prefetched)
            return out

        if context.block_tables is not None:
            k, v = gather_kvcache_bf16(
                self.k_cache, self.v_cache, context.block_tables,
                context.cu_seqlens_k, context.max_seqlen_k,
                context.total_seqlen_k, q.dtype)
        return flash_attn_varlen_func(
            q, k, v,
            max_seqlen_q=context.max_seqlen_q,cu_seqlens_q=context.cu_seqlens_q,
            max_seqlen_k=context.max_seqlen_k,cu_seqlens_k=context.cu_seqlens_k,
            softmax_scale=self.scale, causal=True)
