import torch
import triton
import triton.language as tl


@triton.jit
def _store(K, V, KC, VC, VS, KS, Slots, KSTR: tl.constexpr,
           VSTR: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
           BD: tl.constexpr):
    token, head = tl.program_id(0), tl.program_id(1)
    slot = tl.load(Slots + token)
    if slot >= 0:
        d = tl.arange(0, BD)
        k = tl.load(K + token * KSTR + head * D + d, d < D, 0).to(tl.float32)
        v = tl.load(V + token * VSTR + head * D + d, d < D, 0).to(tl.float32)
        ks = tl.load(KS + d, d < D, 1)
        vs = tl.maximum(tl.max(tl.abs(v), 0), 1.e-8) / 448.
        offsets = (slot * H + head) * D + d
        tl.store(KC + offsets, tl.minimum(tl.maximum(k / ks, -448.), 448.), d < D)
        tl.store(VC + offsets, tl.minimum(tl.maximum(v / vs, -448.), 448.), d < D)
        tl.store(VS + slot * H + head, vs)


def store_kvcache(key, value, k_cache, v_cache, v_scale, k_scale, slots):
    n, h, d = key.shape
    assert value.shape == key.shape and slots.numel() == n
    assert key.stride(-1) == value.stride(-1) == 1
    assert key.stride(1) == value.stride(1) == d
    if n:
        _store[(n, h)](key, value, k_cache, v_cache, v_scale, k_scale, slots,
                       key.stride(0), value.stride(0), h, d, triton.next_power_of_2(d))


@triton.jit
def _decode(Q, KC, VC, VS, KS, Tables, Lengths, O,
            QS: tl.constexpr, TS: tl.constexpr, H: tl.constexpr,
            G: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
            SCALE: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    batch, head = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, BD)
    ks = tl.load(KS + d, d < D, 1)
    # Two queries share every K/V and V-scale load. Odd groups use a masked lane.
    for pair in range(tl.cdiv(G, 2)):
        h0 = head * G + pair * 2
        h1 = h0 + 1
        q0 = tl.load(Q + batch * QS + h0 * D + d, d < D, 0).to(tl.float32) * ks
        q1 = tl.load(Q + batch * QS + h1 * D + d,
                     (d < D) & (pair * 2 + 1 < G), 0).to(tl.float32) * ks
        m0 = tl.full((), -float('inf'), tl.float32)
        m1 = tl.full((), -float('inf'), tl.float32)
        l0 = tl.full((), 0., tl.float32)
        l1 = tl.full((), 0., tl.float32)
        a0 = tl.full((BD,), 0., tl.float32)
        a1 = tl.full((BD,), 0., tl.float32)
        length = tl.load(Lengths + batch)
        for start in range(0, length, BT):
            t = start + tl.arange(0, BT)
            page = tl.load(Tables + batch * TS + t // PAGE, t < length, 0)
            slot = page * PAGE + t % PAGE
            off = (slot[:, None] * H + head) * D + d[None, :]
            mask = (t[:, None] < length) & (d[None, :] < D)
            k = tl.load(KC + off, mask, 0.0).to(tl.float32)
            v = tl.load(VC + off, mask, 0.0).to(tl.float32)
            vs = tl.load(VS + slot * H + head, t < length, 0)
            s0 = tl.where(t < length, tl.sum(k * q0[None, :], 1) * SCALE, -float('inf'))
            s1 = tl.where(t < length, tl.sum(k * q1[None, :], 1) * SCALE, -float('inf'))
            n0 = tl.maximum(m0, tl.max(s0, 0))
            n1 = tl.maximum(m1, tl.max(s1, 0))
            p0 = tl.exp(s0 - n0)
            p1 = tl.exp(s1 - n1)
            r0 = tl.exp(m0 - n0)
            r1 = tl.exp(m1 - n1)
            a0 = a0 * r0 + tl.sum(v * (p0 * vs)[:, None], 0)
            a1 = a1 * r1 + tl.sum(v * (p1 * vs)[:, None], 0)
            l0 = l0 * r0 + tl.sum(p0, 0)
            l1 = l1 * r1 + tl.sum(p1, 0)
            m0, m1 = n0, n1
        tl.store(O + (batch * H * G + h0) * D + d, a0 / tl.maximum(l0, 1.e-20), d < D)
        tl.store(O + (batch * H * G + h1) * D + d, a1 / tl.maximum(l1, 1.e-20),
                 (d < D) & (pair * 2 + 1 < G))


def paged_decode(q, k_cache, v_cache, v_scale, k_scale, tables, lengths, scale):
    batch, heads, d = q.shape
    h = k_cache.shape[2]
    assert heads % h == 0
    assert q.stride(-1) == 1 and q.stride(1) == d
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    _decode[(batch, h)](q, k_cache, v_cache, v_scale, k_scale, tables, lengths, out,
                        q.stride(0), tables.stride(0), h, heads // h, d,
                        k_cache.shape[1], scale, triton.next_power_of_2(d), 32)
    return out


@triton.jit
def _gather(KC, VC, VS, KS, Tables, CU, K, V, TS: tl.constexpr,
            H: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
            BD: tl.constexpr, BT: tl.constexpr):
    seq, chunk, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    begin, end = tl.load(CU + seq), tl.load(CU + seq + 1)
    t = chunk * BT + tl.arange(0, BT)
    d = tl.arange(0, BD)
    valid = t < end - begin
    page = tl.load(Tables + seq * TS + t // PAGE, valid, 0)
    slot = page * PAGE + t % PAGE
    src = (slot[:, None] * H + head) * D + d[None, :]
    mask = valid[:, None] & (d[None, :] < D)
    ks = tl.load(KS + d, d < D, 1)
    vs = tl.load(VS + slot * H + head, valid, 0)
    k = tl.load(KC + src, mask, 0.0).to(tl.float32) * ks[None, :]
    v = tl.load(VC + src, mask, 0.0).to(tl.float32) * vs[:, None]
    dst = ((begin + t[:, None]) * H + head) * D + d[None, :]
    tl.store(K + dst, k, mask)
    tl.store(V + dst, v, mask)


def gather_kvcache(k_cache, v_cache, v_scale, k_scale, tables, cu_lens,
                    max_len, total_tokens, dtype):
    h, d = k_cache.shape[2:]
    k = torch.empty((total_tokens, h, d), device=k_cache.device, dtype=dtype)
    v = torch.empty_like(k)
    _gather[(tables.shape[0], triton.cdiv(max_len, 32), h)](
        k_cache, v_cache, v_scale, k_scale, tables, cu_lens, k, v,
        tables.stride(0), h, d, k_cache.shape[1], triton.next_power_of_2(d), 32)
    return k, v
