"""Interleaved A/B/C/D Decode timing in one patched FlashAttention extension.
A=upstream BF16, B=scalar BF16, C=scalar FP8, D=async staged FP8.
Operator-only CUDA Graph timing; allocation and quantization are excluded.
Run from repository root with PYTHONPATH pointing at the validation build.
"""
import argparse
import hashlib
import importlib
import json
import math
import statistics
import subprocess
from pathlib import Path

import torch

PAGE = 256
ROOT = Path(__file__).resolve().parents[1]
BUILD_CMD = ("FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=89 "
             "TORCH_CUDA_ARCH_LIST=8.9 CUDA_HOME=/usr/local/cuda MAX_JOBS=2 "
             "NVCC_THREADS=1 .venv/bin/python setup.py build_ext --inplace")


def num_splits_heuristic(batch_nheads_mblocks, num_SMs, num_n_blocks, max_splits=128):
    """Mirror of flash_api.cpp:263 (report only; behaviour is checked separately)."""
    if batch_nheads_mblocks >= 0.8 * num_SMs:
        return 1
    max_splits = min(max_splits, num_SMs, num_n_blocks)
    if max_splits < 1:
        return 1
    ceildiv = lambda a, b: (a + b - 1) // b
    eff = []
    best = 0.0
    for k in range(1, max_splits + 1):
        if k > 1 and ceildiv(num_n_blocks, k) == ceildiv(num_n_blocks, k - 1):
            eff.append(0.0)
            continue
        waves = float(batch_nheads_mblocks * k) / num_SMs
        e = waves / math.ceil(waves)
        best = max(best, e)
        eff.append(e)
    for k in range(1, max_splits + 1):
        if eff[k - 1] and eff[k - 1] >= 0.85 * best:
            return k
    return 1


def expected_splits(batch, heads_kv, group, length, dim, sm):
    # Host swaps (b,1,h,d) -> (b,h_kv,group,d) before set_params_splitkv.
    heads, max_seqlen_q = heads_kv, group
    block_n = 256 if dim <= 64 else (128 if dim <= 128 else 64)
    num_n_blocks = (length + block_n - 1) // block_n
    num_m_blocks = (max_seqlen_q + 64 - 1) // 64
    return num_splits_heuristic(batch * heads * num_m_blocks, sm * 2, num_n_blocks)


def fwd(ext, entry, q, kcache, vcache, tables, lengths, scale, num_splits,
        k_scale=None, v_scale=None):
    args = [q[:, None], kcache, vcache, None, None, lengths, None, None, None,
            None, tables, None, None, scale, False, -1, -1, 0.0, False, num_splits]
    if entry == 'a':
        out, _ = ext.fwd_kvcache(*args)
    elif entry == 'b':
        out, _ = ext.fwd_kvcache_scalar_bf16(*args)
    elif entry == 'c':
        out, _ = ext.fwd_kvcache_fp8(*args, k_scale, v_scale)
    else:
        out, _ = ext.fwd_kvcache_fp8_async(*args, k_scale, v_scale)
    return out[:, 0]


def make_graph(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


def one_group(graph, iters):
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def mismatch(x, y):
    both_nan = torch.isnan(x) & torch.isnan(y)
    return int(((x != y) & ~both_nan).sum().item())


def gpu_state():
    query = ('name,driver_version,temperature.gpu,clocks.sm,clocks.max.sm,'
             'power.draw,memory.used,memory.total,utilization.gpu')
    try:
        text = subprocess.run(['nvidia-smi', f'--query-gpu={query}', '--format=csv,noheader'],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception as error:  # noqa: BLE001
        text = f'unavailable: {error}'
    return text


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batches', default='1,8,32')
    parser.add_argument('--lengths', default='512,4096')
    parser.add_argument('--groups', default='2,4')
    parser.add_argument('--dims', default='128')
    parser.add_argument('--heads-kv', type=int, default=8)
    parser.add_argument('--split-modes', default='1,2,0')
    parser.add_argument('--iters', type=int, default=50)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--with-fp8', action='store_true',
                        help='also time the FP8 entry (C) on the same shapes')
    parser.add_argument('--out', default='experiments/results/async_fp8_bench.json')
    args = parser.parse_args()
    args.with_fp8 = True

    ext = importlib.import_module('flash_attn_2_cuda')
    props = torch.cuda.get_device_properties(0)
    print(f'extension={ext.__file__}\ndevice={props.name} sm={props.multi_processor_count}', flush=True)
    before = gpu_state()

    rows = []
    for d in [int(x) for x in args.dims.split(',')]:
        for batch in [int(x) for x in args.batches.split(',')]:
            for length in [int(x) for x in args.lengths.split(',')]:
                for group in [int(x) for x in args.groups.split(',')]:
                    heads = args.heads_kv * group
                    gen = torch.Generator(device='cuda').manual_seed(1234 + batch)
                    per_row = (length + PAGE - 1) // PAGE
                    nblocks = batch * per_row
                    pages = torch.randperm(nblocks, generator=gen, device='cuda').to(torch.int32)
                    tables = pages.view(batch, per_row).contiguous()
                    kc = torch.randn(nblocks, PAGE, args.heads_kv, d, device='cuda',
                                     dtype=torch.bfloat16, generator=gen)
                    vc = torch.randn(nblocks, PAGE, args.heads_kv, d, device='cuda',
                                     dtype=torch.bfloat16, generator=gen)
                    q = torch.randn(batch, heads, d, device='cuda', dtype=torch.bfloat16, generator=gen)
                    lengths = torch.full((batch,), length, device='cuda', dtype=torch.int32)
                    scale = d ** -0.5
                    for mode in [int(x) for x in args.split_modes.split(',')]:
                        row = dict(batch=batch, length=length, group=group, dim=d,
                                   split_mode=mode,
                                   expected_splits=expected_splits(
                                       batch, args.heads_kv, group, length, d,
                                       props.multi_processor_count) if mode == 0 else mode)
                        try:
                            out_a = fwd(ext, 'a', q, kc, vc, tables, lengths, scale, mode).clone()
                            out_b = fwd(ext, 'b', q, kc, vc, tables, lengths, scale, mode).clone()
                            row['a_vs_b_mismatch'] = mismatch(out_a, out_b)
                            row['a_vs_b_max_abs'] = (out_a.float() - out_b.float()).abs().max().item()
                            if mode == 0:
                                # Empirical splits: the graph output equals the fixed-splits run bitwise.
                                # The split count is inferable bitwise: combine order depends on it.
                                for k in sorted({1, 2, row['expected_splits']}):
                                    same = mismatch(out_a, fwd(ext, 'a', q, kc, vc, tables,
                                                               lengths, scale, k).clone()) == 0
                                    row[f'auto_equals_splits{k}'] = same
                            if args.with_fp8:
                                # Quantise outside the timed region, in chunks, so the
                                # fp32 temporaries never exceed one chunk.
                                ks = torch.full((d,), 0.02, device='cuda', dtype=torch.float32)
                                vs = (vc.abs().amax(-1).float().clamp_min(1e-8) / 448).contiguous()
                                kq = torch.empty(kc.shape, device='cuda', dtype=torch.float8_e4m3fn)
                                vq = torch.empty(vc.shape, device='cuda', dtype=torch.float8_e4m3fn)
                                for start in range(0, nblocks, 64):
                                    stop = min(start + 64, nblocks)
                                    kq[start:stop] = (kc[start:stop].float() / ks).clamp(-448, 448)
                                    vq[start:stop] = (vc[start:stop].float()
                                                      / vs[start:stop][..., None]).clamp(-448, 448)
                                gc, _oc = make_graph(lambda: fwd(ext, 'c', q, kq, vq, tables, lengths,
                                                                 scale, mode, ks, vs))
                                gd, od = make_graph(lambda: fwd(ext, 'd', q, kq, vq, tables, lengths, scale, mode, ks, vs))
                                row['c_vs_d_mismatch'] = mismatch(_oc, od)
                                torch.testing.assert_close(od, _oc, atol=2e-3, rtol=2e-2)
                            ga, oa = make_graph(lambda: fwd(ext, 'a', q, kc, vc, tables, lengths, scale, mode))
                            gb, ob = make_graph(lambda: fwd(ext, 'b', q, kc, vc, tables, lengths, scale, mode))
                            samples = {'a': [], 'b': []} if not args.with_fp8 else {'a': [], 'b': [], 'c': [], 'd': []}
                            for round_index in range(args.rounds):
                                if round_index % 2 == 0:
                                    samples['a'].append(one_group(ga, args.iters))
                                    samples['b'].append(one_group(gb, args.iters))
                                    if args.with_fp8:
                                        samples['c'].append(one_group(gc, args.iters))
                                        samples['d'].append(one_group(gd, args.iters))
                                else:
                                    if args.with_fp8:
                                        samples['d'].append(one_group(gd, args.iters))
                                        samples['c'].append(one_group(gc, args.iters))
                                    samples['b'].append(one_group(gb, args.iters))
                                    samples['a'].append(one_group(ga, args.iters))
                            row['a_us'] = statistics.median(samples['a'])
                            row['b_us'] = statistics.median(samples['b'])
                            row['a_samples'] = samples['a']
                            row['b_samples'] = samples['b']
                            row['b_over_a'] = row['b_us'] / row['a_us']
                            if args.with_fp8:
                                row['c_us'] = statistics.median(samples['c'])
                                row['c_samples'] = samples['c']
                                row['c_over_a'] = row['c_us'] / row['a_us']
                                row['c_over_b'] = row['c_us'] / row['b_us']
                                row['d_us'] = statistics.median(samples['d'])
                                row['d_samples'] = samples['d']
                                row['d_over_a'] = row['d_us'] / row['a_us']
                                row['d_over_c'] = row['d_us'] / row['c_us']
                                del gc, gd, _oc, od
                            # Graph output must equal the eager output for both entries.
                            row['graph_mismatch_a'] = mismatch(oa, out_a)
                            row['graph_mismatch_b'] = mismatch(ob, out_b)
                            del ga, gb, oa, ob
                        except Exception as error:  # noqa: BLE001 - record, never mask
                            row['error'] = f'{type(error).__name__}: {error}'
                        rows.append(row)
                        print(json.dumps({k: v for k, v in row.items()
                                          if not k.endswith('_samples')}), flush=True)
    after = gpu_state()

    ext_path = Path(ext.__file__).resolve()
    sources = ['third_party/flash_attn-2.7.4.post1/csrc/flash_attn/flash_api.cpp',
               'third_party/flash_attn-2.7.4.post1/csrc/flash_attn/src/flash.h',
               'third_party/flash_attn-2.7.4.post1/csrc/flash_attn/src/flash_fwd_kernel.h',
               'third_party/flash_attn-2.7.4.post1/csrc/flash_attn/src/nanovllm_fp8_load.h',
               'third_party/flash_attn-2.7.4.post1/csrc/flash_attn/src/nanovllm_scalar_bf16_load.h',
               'third_party/flash_attn-2.7.4.post1/csrc/flash_attn/src/nanovllm_async_fp8_load.h',
               'third_party/flash_attn-2.7.4.post1/csrc/flash_attn/src/flash_fwd_launch_template.h']
    sources = [str(ext_path.parent / Path(p).relative_to('third_party/flash_attn-2.7.4.post1')) for p in sources]
    sources.append(str(ext_path.parent / 'csrc/flash_attn/src/static_switch.h'))
    scope = ext_path.parent / 'VALIDATION_SCOPE.txt'
    payload = dict(
        validation_scope=scope.read_text() if scope.exists() else 'full optional-feature build',
        extension=str(ext_path),
        extension_md5=md5(ext_path),
        extension_bytes=ext_path.stat().st_size,
        build_command=BUILD_CMD,
        device=props.name, sm=props.multi_processor_count,
        total_memory_mb=props.total_memory / 2 ** 20,
        page=PAGE, iters=args.iters, rounds=args.rounds,
        timing=f'CUDA graph replay, CUDA events, median of {args.rounds} groups of {args.iters}, A/B/C/D interleaved',
        gpu_before=before, gpu_after=after,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        sources={p: md5(p) for p in sources},
        rows=rows,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f'\nwrote {out} ({len(rows)} rows)', flush=True)
    if any('error' in r or r.get('a_vs_b_mismatch', 0) or r.get('graph_mismatch_a', 0) or r.get('graph_mismatch_b', 0) for r in rows):
        raise SystemExit('Benchmark validation failed; inspect the saved JSON')


if __name__ == '__main__':
    main()
