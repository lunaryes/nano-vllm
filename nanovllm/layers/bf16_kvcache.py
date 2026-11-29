"""True BF16 KV cache: byte-for-byte copies in, native paged decode out.

This is the baseline half of the BF16-vs-FP8 capacity experiment. It exists
because the FP8 backend is baked into the rest of the engine: `store_kvcache`
always quantises, and `allocate_kv_cache` budgets one byte per element plus a
per-slot V scale. Neither is a BF16 cache, so a BF16 arm built on top of them
would silently inherit FP8's block count and FP8's numerics.

Decode uses `fwd_kvcache`, the upstream entry compiled into the same patched
extension as the FP8 entries, so the two arms differ only in cache dtype.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _store(K, V, KC, VC, Slots, KSTR: tl.constexpr, VSTR: tl.constexpr,
           H: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    token, head = tl.program_id(0), tl.program_id(1)
    slot = tl.load(Slots + token)
    if slot >= 0:
        d = tl.arange(0, BD)
        k = tl.load(K + token * KSTR + head * D + d, d < D, 0.0)
        v = tl.load(V + token * VSTR + head * D + d, d < D, 0.0)
        offsets = (slot * H + head) * D + d
        tl.store(KC + offsets, k, d < D)
        tl.store(VC + offsets, v, d < D)


def store_kvcache_bf16(key, value, k_cache, v_cache, slots):
    n, h, d = key.shape
    assert value.shape == key.shape and slots.numel() == n
    assert key.stride(-1) == value.stride(-1) == 1
    assert key.stride(1) == value.stride(1) == d
    if n:
        _store[(n, h)](key, value, k_cache, v_cache, slots, key.stride(0),
                       value.stride(0), h, d, triton.next_power_of_2(d))


@triton.jit
def _gather(KC, VC, Tables, CU, K, V, TS: tl.constexpr, H: tl.constexpr,
            D: tl.constexpr, PAGE: tl.constexpr, BD: tl.constexpr,
            BT: tl.constexpr):
    seq, chunk, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    begin, end = tl.load(CU + seq), tl.load(CU + seq + 1)
    t = chunk * BT + tl.arange(0, BT)
    d = tl.arange(0, BD)
    valid = t < end - begin
    page = tl.load(Tables + seq * TS + t // PAGE, valid, 0)
    slot = page * PAGE + t % PAGE
    src = (slot[:, None] * H + head) * D + d[None, :]
    mask = valid[:, None] & (d[None, :] < D)
    k = tl.load(KC + src, mask, 0.0)
    v = tl.load(VC + src, mask, 0.0)
    dst = ((begin + t[:, None]) * H + head) * D + d[None, :]
    tl.store(K + dst, k, mask)
    tl.store(V + dst, v, mask)


def gather_kvcache_bf16(k_cache, v_cache, tables, cu_lens, max_len,
                        total_tokens, dtype):
    h, d = k_cache.shape[2:]
    k = torch.empty((total_tokens, h, d), device=k_cache.device, dtype=dtype)
    v = torch.empty_like(k)
    if total_tokens:
        _gather[(tables.shape[0], triton.cdiv(max_len, 32), h)](
            k_cache, v_cache, tables, cu_lens, k, v, tables.stride(0), h, d,
            k_cache.shape[1], triton.next_power_of_2(d), 32)
    return k, v


def bf16_paged_decode(q, k_cache, v_cache, tables, lengths, scale,
                      num_splits=0):
    """Native FlashAttention paged decode against a BF16 cache."""
    try:
        import flash_attn_2_cuda as extension
    except ImportError as error:
        raise RuntimeError(
            'Build the patched FlashAttention backend; see cuda/README.md'
        ) from error
    # Same argument order as flash_paged_decode; the extra scale tensors and
    # the load-mode switch belong to the FP8 entries only.
    out, _ = extension.fwd_kvcache(
        q.unsqueeze(1), k_cache, v_cache, None, None, lengths,
        None, None, None, None, tables, None, None,
        scale, False, -1, -1, 0.0, False, num_splits)
    return out.squeeze(1)
