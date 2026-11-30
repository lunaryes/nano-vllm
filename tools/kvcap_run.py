"""One measurement round: one backend, one length, one submitted-wave size.

A fresh process per round is deliberate: the block manager's prefix-cache hash
table and the CUDA allocator both carry state across waves, and the protocol
requires each round to start clean. The controller (`kvcap_sweep.py`) is what
spawns this.
"""

import argparse
import hashlib
import json
import pathlib
import subprocess
import time

import torch


def gpu_state():
    try:
        raw = subprocess.run(
            ['nvidia-smi',
             '--query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=20).stdout.strip()
        fields = [x.strip() for x in raw.split(',')]
        names = ['temperature_c', 'clock_mhz', 'power_w', 'memory_used_mib',
                 'utilization_pct']

        def number(text):
            # A laptop 4060 reports [N/A] for power and clocks under some
            # driver states; keep the raw string instead of dropping the sample.
            try:
                return float(text)
            except ValueError:
                return text

        return {name: number(value) for name, value in zip(names, fields)}
    except Exception as error:  # nvidia-smi is optional for the verdict
        return dict(error=f'{type(error).__name__}: {error}')


def md5_of(path):
    digest = hashlib.md5()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def percentiles(values, points):
    if not values:
        return {}
    ordered = sorted(values)
    out = {}
    for name, q in points:
        # Nearest-rank: with ~8-32 samples anything fancier would be theatre.
        index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
        out[name] = ordered[index]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--backend', choices=['bf16', 'fp8'], required=True)
    parser.add_argument('--length', type=int, required=True)
    parser.add_argument('--concurrency', type=int, required=True)
    parser.add_argument('--dataset', default='experiments/results/kvcap_dataset.json')
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--budget', type=int, default=16384)
    parser.add_argument('--max-num-seqs', type=int, default=64)
    parser.add_argument('--util', type=float, default=0.9)
    parser.add_argument('--block-cap', type=int, default=0,
                        help='clamp the KV block count (0 = uncapped); used to '
                             'compare backends at equal token capacity')
    parser.add_argument('--eager', action='store_true')
    parser.add_argument('--sampling', choices=['forced', 'normal'], default='forced')
    parser.add_argument('--repeat', type=int, default=0)
    parser.add_argument('--tag', default='main')
    parser.add_argument('--warmup-tokens', type=int, default=256)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    row = dict(model=args.model, tag=args.tag, backend=args.backend, length=args.length,
               concurrency=args.concurrency, repeat=args.repeat,
               sampling=args.sampling, enforce_eager=args.eager,
               block_cap=args.block_cap,
               max_tokens=args.max_tokens, status='started')
    started = time.perf_counter()

    from nanovllm import LLM, SamplingParams

    # Must cover prompt + generated tokens: the captured Graph allocates its
    # block-table buffer from max_model_len, and a wider table at replay time
    # fails the copy rather than growing it.
    kwargs = dict(max_model_len=args.length + args.max_tokens + 128,
                  max_num_batched_tokens=args.budget,
                  max_num_seqs=args.max_num_seqs,
                  gpu_memory_utilization=args.util,
                  kvcache_block_cap=args.block_cap,
                  enforce_eager=args.eager)
    if args.backend == 'fp8':
        # Same patched extension for both arms; only cache dtype differs.
        kwargs['fp8_decode_backend'] = 'flash_async'
        kwargs['kv_cache_dtype'] = 'fp8'
    else:
        kwargs['kv_cache_dtype'] = 'bf16'
    try:
        llm = LLM(args.model, **kwargs)
    except torch.cuda.OutOfMemoryError as error:
        row.update(status='oom', error=f'engine init: {type(error).__name__}: {error}')
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(row, indent=1))
        print(json.dumps(row), flush=True)
        return 0

    import flash_attn_2_cuda as extension
    runner = llm.model_runner
    row['extension'] = extension.__file__
    row['extension_md5'] = md5_of(extension.__file__)
    row['capacity'] = runner.kv_cache_report()
    row['engine_init_s'] = time.perf_counter() - started

    # Prove the decode Graph is really replayed, and count the mix of steps.
    graph_calls = [0]
    mix = dict(steps=0, mixed=0, prefill_only=0, decode_only=0)
    original_run_model = runner.run_model

    def run_model(input_ids, positions, is_uniform):
        if is_uniform and not runner.enforce_eager and input_ids.size(0) <= 512:
            graph_calls[0] += 1
        return original_run_model(input_ids, positions, is_uniform)

    runner.run_model = run_model
    original_step = llm.step

    def step():
        outputs, prefill, decode = original_step()
        mix['steps'] += 1
        if prefill and decode:
            mix['mixed'] += 1
        elif prefill:
            mix['prefill_only'] += 1
        elif decode:
            mix['decode_only'] += 1
        return outputs, prefill, decode

    llm.step = step

    def request(ids, forced, meta, max_tokens):
        return dict(prompt=ids, forced=forced, meta=meta,
                    sampling=SamplingParams(temperature=1.0,
                                            max_tokens=max_tokens,
                                            ignore_eos=True))

    # Independent warmup: compile the Triton kernels and touch the decode Graph
    # before the timed wave. Its tokens are synthetic, so it cannot share a
    # cache page with any measured request.
    torch.manual_seed(1234)
    warm_ids = torch.randint(1000, 50000, (args.warmup_tokens,)).tolist()
    llm.run_wave([request(warm_ids, list(range(1000, 1004)), dict(warmup=True), 4)])
    llm.reset_trace()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    dataset = json.loads(pathlib.Path(args.dataset).read_text())
    pool = dataset['pool'][str(args.length)]
    if args.sampling == 'forced' and any(len(item['forced']) < args.max_tokens for item in pool):
        raise ValueError('dataset forced continuation is shorter than --max-tokens')
    if args.concurrency > len(pool):
        row.update(status='skipped', error=f'pool has {len(pool)} requests, '
                                           f'need {args.concurrency}')
        pathlib.Path(args.out).write_text(json.dumps(row, indent=1))
        print(json.dumps(row), flush=True)
        return 0
    chosen = pool[:args.concurrency]

    gpu_before = gpu_state()
    graph_before = graph_calls[0]
    mix.update(steps=0, mixed=0, prefill_only=0, decode_only=0)
    requests = [request(item['ids'],
                        item['forced'] if args.sampling == 'forced' else None,
                        dict(request_id=item['request_id']), args.max_tokens)
                for item in chosen]

    try:
        wall = llm.run_wave(requests)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as error:
        row.update(status='oom', error=f'wave: {type(error).__name__}: {error}')
        pathlib.Path(args.out).write_text(json.dumps(row, indent=1))
        print(json.dumps(row), flush=True)
        return 0

    gpu_after = gpu_state()
    origin = llm.scheduler.t0
    rows = []
    for entry in llm.trace.values():
        submit, first, last = entry['submit'], entry['first'], entry['last']
        latency = (last - submit) if last else None
        ttft = (first - submit) if first else None
        tpot = ((last - first) / (entry['output_tokens'] - 1)
                if first and last and entry['output_tokens'] > 1 else None)
        rows.append(dict(request_id=entry['meta'].get('request_id'),
                         prompt_tokens=entry['prompt_tokens'],
                         output_tokens=entry['output_tokens'],
                         finished=entry['finished'],
                         submit_ms=(submit - origin) * 1e3,
                         ttft_ms=None if ttft is None else ttft * 1e3,
                         latency_ms=None if latency is None else latency * 1e3,
                         tpot_ms=None if tpot is None else tpot * 1e3))

    # Event times are absolute perf_counter values; make them wave-relative.
    events = [{k: ((v - origin) * 1e3 if k == 't' else v) for k, v in event.items()}
              for event in llm.scheduler.events]
    stats = llm.scheduler.snapshot_stats()
    output_tokens = sum(item['output_tokens'] for item in rows)
    finished = sum(1 for item in rows if item['finished'])
    latencies = [item['latency_ms'] for item in rows if item['latency_ms'] is not None]
    ttfts = [item['ttft_ms'] for item in rows if item['ttft_ms'] is not None]
    tpots = [item['tpot_ms'] for item in rows if item['tpot_ms'] is not None]
    peak = dict(allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                reserved_mib=torch.cuda.max_memory_reserved() / 2**20)

    row.update(
        status='ok' if finished == args.concurrency else 'incomplete',
        finished=finished, output_tokens=output_tokens,
        wall_s=wall, output_throughput=output_tokens / wall,
        ttft_p50=percentiles(ttfts, [('p50', .5)]).get('p50'),
        ttft_p95=percentiles(ttfts, [('p95', .95)]).get('p95'),
        latency_p50=percentiles(latencies, [('p50', .5)]).get('p50'),
        latency_p95=percentiles(latencies, [('p95', .95)]).get('p95'),
        latency_max=max(latencies) if latencies else None,
        tpot_p50=percentiles(tpots, [('p50', .5)]).get('p50'),
        tpot_p95=percentiles(tpots, [('p95', .95)]).get('p95'),
        scheduler=stats, steps=mix, graph_calls=graph_calls[0] - graph_before,
        peak_memory=peak, gpu_before=gpu_before, gpu_after=gpu_after,
        requests=rows, preempt_events=events,
        capacity_after=runner.kv_cache_report(),
        elapsed_s=time.perf_counter() - started,
        graph_used=graph_calls[0] - graph_before > 0)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=1))
    print(json.dumps({k: v for k, v in row.items()
                      if k not in ('requests', 'preempt_events')}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
