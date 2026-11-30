"""Decode against the separately built, patched FlashAttention 2 extension."""

def flash_paged_decode(q, k_cache, v_cache, v_scale, k_scale, tables, lengths,
                       scale, num_splits=0):
    try:
        import flash_attn_2_cuda as extension
    except ImportError as error:
        raise RuntimeError('Build the patched FlashAttention backend; see cuda/README.md') from error
    if not hasattr(extension, 'fwd_kvcache_fp8'):
        raise RuntimeError('Installed FlashAttention lacks fwd_kvcache_fp8; rebuild using cuda/README.md')
    # Cache writes and RoPE have already run; scale pointers remain stable for graphs.
    out, _ = extension.fwd_kvcache_fp8(
        q.unsqueeze(1), k_cache, v_cache, None, None, lengths,
        None, None, None, None, tables, None, None,
        scale, False, -1, -1, 0.0, True, num_splits, k_scale, v_scale)
    return out.squeeze(1)


def flash_async_paged_decode(q, k_cache, v_cache, v_scale, k_scale, tables, lengths,
                       scale, num_splits=0):
    try:
        import flash_attn_2_cuda as extension
    except ImportError as error:
        raise RuntimeError('Build the patched FlashAttention backend; see cuda/README.md') from error
    if not hasattr(extension, 'fwd_kvcache_fp8_async'):
        raise RuntimeError('Installed FlashAttention lacks fwd_kvcache_fp8_async; rebuild using cuda/README.md')
    # Cache writes and RoPE have already run; scale pointers remain stable for graphs.
    out, _ = extension.fwd_kvcache_fp8_async(
        q.unsqueeze(1), k_cache, v_cache, None, None, lengths,
        None, None, None, None, tables, None, None,
        scale, False, -1, -1, 0.0, True, num_splits, k_scale, v_scale)
    return out.squeeze(1)
