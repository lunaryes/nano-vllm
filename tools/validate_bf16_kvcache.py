"""Bit-level checks for the BF16 cache path: store, gather, paged decode.

The decode check is the one that matters end to end: it compares the native
FlashAttention paged kernel reading the BF16 cache against a plain PyTorch
attention over the same tensors, so a wrong page/slot mapping cannot hide.
"""

import json
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from nanovllm.layers.bf16_kvcache import (bf16_paged_decode,
                                          gather_kvcache_bf16,
                                          store_kvcache_bf16)

PAGE = 256


def make_cache(blocks, heads=8, dim=128, dtype=torch.bfloat16):
    k = torch.zeros(blocks, PAGE, heads, dim, device='cuda', dtype=dtype)
    v = torch.zeros_like(k)
    return k, v


def test_store(tokens=600, heads=8, dim=128):
    gen = torch.Generator(device='cuda').manual_seed(7)
    k_cache, v_cache = make_cache(8, heads, dim)
    key = torch.randn(tokens, heads, dim, device='cuda', dtype=torch.bfloat16,
                      generator=gen)
    value = torch.randn(tokens, heads, dim, device='cuda', dtype=torch.bfloat16,
                        generator=gen)
    slots = torch.randperm(8 * PAGE, generator=gen, device='cuda')[:tokens].to(torch.int32)
    store_kvcache_bf16(key, value, k_cache, v_cache, slots)
    flat_k = k_cache.view(-1, heads, dim)
    flat_v = v_cache.view(-1, heads, dim)
    same_k = torch.equal(flat_k[slots.long()], key)
    same_v = torch.equal(flat_v[slots.long()], value)
    return dict(tokens=tokens, k_bitwise_equal=same_k, v_bitwise_equal=same_v)


def test_gather():
    gen = torch.Generator(device='cuda').manual_seed(11)
    blocks, heads, dim = 12, 8, 128
    k_cache, v_cache = make_cache(blocks, heads, dim)
    k_cache.normal_(generator=gen)
    v_cache.normal_(generator=gen)
    lengths = [PAGE, 700, 33, 1]
    tables = torch.randperm(blocks, generator=gen, device='cuda')[:sum(
        (n + PAGE - 1) // PAGE for n in lengths)].to(torch.int32)
    rows, cursor = [], 0
    for n in lengths:
        need = (n + PAGE - 1) // PAGE
        rows.append(tables[cursor:cursor + need])
        cursor += need
    width = max(len(r) for r in rows)
    table = torch.stack([torch.cat([r, torch.full((width - len(r),), -1,
                                                  dtype=torch.int32, device='cuda')])
                         for r in rows])
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lengths), 0).tolist()),
                      dtype=torch.int32, device='cuda')
    total = int(cu[-1])
    k, v = gather_kvcache_bf16(k_cache, v_cache, table, cu, max(lengths), total,
                               torch.bfloat16)
    reference = torch.empty_like(k)
    for index, n in enumerate(lengths):
        slots = (table[index, :(n + PAGE - 1) // PAGE].long()[:, None] * PAGE
                 + torch.arange(PAGE, device='cuda')[None, :]).reshape(-1)[:n]
        reference[cu[index]:cu[index + 1]] = k_cache.view(-1, heads, dim)[slots]
    reference_v = torch.empty_like(v)
    for index, n in enumerate(lengths):
        slots = (table[index, :(n + PAGE - 1) // PAGE].long()[:, None] * PAGE
                 + torch.arange(PAGE, device='cuda')[None, :]).reshape(-1)[:n]
        reference_v[cu[index]:cu[index + 1]] = v_cache.view(-1, heads, dim)[slots]
    same_k = torch.equal(k, reference)
    same_v = torch.equal(v, reference_v)
    return dict(lengths=lengths, k_bitwise_equal=same_k, v_bitwise_equal=same_v,
                max_abs=(k.float() - reference.float()).abs().max().item())


def reference_decode(q, k_cache, v_cache, table, lengths, scale):
    heads_q, dim = q.shape[1], q.shape[2]
    heads_kv = k_cache.shape[2]
    group = heads_q // heads_kv
    out = torch.zeros_like(q, dtype=torch.float32)
    flat_k = k_cache.view(-1, heads_kv, dim).float()
    flat_v = v_cache.view(-1, heads_kv, dim).float()
    for row, n in enumerate(lengths):
        pages = (n + PAGE - 1) // PAGE
        slots = (table[row, :pages].long()[:, None] * PAGE
                 + torch.arange(PAGE, device='cuda')[None, :]).reshape(-1)[:n]
        k = flat_k[slots]
        v = flat_v[slots]
        for head in range(heads_q):
            kv = head // group
            scores = (k[:, kv, :] @ q[row, head].float()) * scale
            probs = torch.softmax(scores, dim=-1)
            out[row, head] = probs @ v[:, kv, :]
    return out


def test_decode(group=2, lengths=(300, 1, 1024), heads_kv=8, dim=128):
    gen = torch.Generator(device='cuda').manual_seed(13)
    heads_q = heads_kv * group
    blocks = 16
    k_cache, v_cache = make_cache(blocks, heads_kv, dim)
    k_cache.normal_(generator=gen)
    v_cache.normal_(generator=gen)
    width = max((n + PAGE - 1) // PAGE for n in lengths)
    table = torch.stack([
        torch.cat([torch.randperm(blocks, generator=gen, device='cuda')
                   [: (n + PAGE - 1) // PAGE].to(torch.int32),
                   torch.full((width - (n + PAGE - 1) // PAGE,), -1,
                              dtype=torch.int32, device='cuda')])
        for n in lengths])
    q = torch.randn(len(lengths), heads_q, dim, device='cuda',
                    dtype=torch.bfloat16, generator=gen)
    lens = torch.tensor(lengths, dtype=torch.int32, device='cuda')
    scale = dim ** -0.5
    out = bf16_paged_decode(q, k_cache, v_cache, table, lens, scale)
    ref = reference_decode(q, k_cache, v_cache, table, lengths, scale)
    diff = (out.float() - ref).abs()
    return dict(group=group, lengths=list(lengths), dim=dim,
                max_abs=diff.max().item(), mean_abs=diff.mean().item())


def main():
    torch.cuda.init()
    rows = dict(store=[test_store(tokens, h, d)
                       for tokens, h, d in ((600, 8, 128), (37, 8, 64))],
                gather=test_gather(),
                decode=[test_decode(group=g, dim=d, heads_kv=h, lengths=n)
                        for g, d, h, n in ((1, 128, 8, (300, 1, 1024)),
                                           (2, 128, 8, (300, 1, 1024)),
                                           (4, 128, 8, (33, 512, 700)),
                                           (2, 64, 8, (257, 1, 4096)))])
    out = pathlib.Path('experiments/results/kvcap/bf16_kv_unit.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))
    assert all(r['k_bitwise_equal'] and r['v_bitwise_equal'] for r in rows['store'])
    assert rows['gather']['k_bitwise_equal'] and rows['gather']['v_bitwise_equal']
    assert all(r['max_abs'] < 0.02 for r in rows['decode']), 'decode mismatch'
    print('BF16 KV UNIT PASS')


if __name__ == '__main__':
    main()
