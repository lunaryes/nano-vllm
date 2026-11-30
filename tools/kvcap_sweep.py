"""Drive the concurrency sweep: one subprocess per (backend, length, C, repeat).

Rounds alternate the backend order so neither arm systematically runs on a
hotter or colder GPU, and a timeout is recorded as a result rather than dropped.
"""

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def run_one(backend, length, concurrency, repeat, args):
    stem = f'{args.tag}_{backend}_L{length}_C{concurrency}_r{repeat}'
    out = ROOT / args.outdir / f'{stem}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(ROOT / 'tools/kvcap_run.py'),
               '--model', args.model,
               '--backend', backend, '--length', str(length),
               '--concurrency', str(concurrency), '--repeat', str(repeat),
               '--dataset', args.dataset, '--out', str(out),
               '--tag', args.tag, '--budget', str(args.budget),
               '--max-num-seqs', str(args.max_num_seqs),
               '--util', str(args.util), '--max-tokens', str(args.max_tokens),
               '--sampling', args.sampling]
    if args.eager:
        command.append('--eager')
    env = dict(os.environ)
    env['PYTHONPATH'] = f'{ROOT / "third_party/fa_async_validation"}:{ROOT}'
    started = time.perf_counter()
    try:
        finished = subprocess.run(command, cwd=ROOT, env=env, timeout=args.timeout,
                                  capture_output=True, text=True)
        elapsed = time.perf_counter() - started
        if out.exists():
            row = json.loads(out.read_text())
        else:
            row = dict(status='crashed', returncode=finished.returncode,
                       error=(finished.stderr or '')[-3000:],
                       stdout=(finished.stdout or '')[-2000:])
    except subprocess.TimeoutExpired as error:
        row = dict(status='timeout', error=f'exceeded {args.timeout}s',
                   stdout=(error.stdout or b'').decode('utf-8', 'replace')[-2000:]
                   if isinstance(error.stdout, bytes) else (error.stdout or '')[-2000:])
        elapsed = time.perf_counter() - started
    row.update(backend=backend, length=length, concurrency=concurrency,
               repeat=repeat, argv=command[:-2], wall_clock_s=elapsed)
    out.write_text(json.dumps(row, indent=1))
    status = row.get('status')
    detail = ''
    if status == 'ok':
        detail = (f"thr={row['output_throughput']:.1f} tok/s "
                  f"ttft95={row['ttft_p95']:.0f}ms lat95={row['latency_p95']:.0f}ms "
                  f"preempt={row['scheduler']['preemptions']}")
    print(f'[{time.strftime("%H:%M:%S")}] {stem:34s} {status:10s} {detail}', flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backends', default='bf16,fp8')
    parser.add_argument('--model', default='/home/ll/huggingface/Qwen3-0.6B')
    parser.add_argument('--lengths', default='4096,8192')
    parser.add_argument('--concurrency', default='1,2,4,8,16')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--budget', type=int, default=16384)
    parser.add_argument('--max-num-seqs', type=int, default=64)
    parser.add_argument('--util', type=float, default=0.9)
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--sampling', choices=['forced', 'normal'], default='forced')
    parser.add_argument('--eager', action='store_true')
    parser.add_argument('--dataset', default='experiments/results/kvcap_dataset.json')
    parser.add_argument('--tag', default='main')
    parser.add_argument('--outdir', default='experiments/results/kvcap/runs')
    parser.add_argument('--summary', default='experiments/results/kvcap/summary.json')
    args = parser.parse_args()

    backends = args.backends.split(',')
    lengths = [int(x) for x in args.lengths.split(',')]
    concurrencies = [int(x) for x in args.concurrency.split(',')]
    rows = []
    for length in lengths:
        for concurrency in concurrencies:
            for repeat in range(args.repeats):
                order = backends if (concurrency + repeat) % 2 == 0 else backends[::-1]
                for backend in order:
                    rows.append(run_one(backend, length, concurrency, repeat, args))

    summary = pathlib.Path(ROOT / args.summary)
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1))

    # One line per (length, C, backend): median over repeats, instability visible.
    table = {}
    for row in rows:
        key = (row['length'], row['concurrency'], row['backend'])
        table.setdefault(key, []).append(row)
    print('\n len    C backend  n  status      thr(tok/s)  ttft95  lat95  preempt  recompute')
    for key in sorted(table):
        group = table[key]
        ok = [r for r in group if r.get('status') == 'ok']
        stat = ','.join(sorted({r.get('status', '?') for r in group}))
        if ok:
            median = lambda field: statistics.median([r[field] for r in ok])
            preempts = statistics.median([r['scheduler']['preemptions'] for r in ok])
            recompute = statistics.median([r['scheduler']['recomputed_tokens'] for r in ok])
            print(f'{key[0]:5d} {key[1]:3d} {key[2]:>6s} {len(ok)}  {stat:10s} '
                  f'{median("output_throughput"):9.1f} '
                  f'{median("ttft_p95"):7.0f} {median("latency_p95"):6.0f} '
                  f'{preempts:7.0f} {recompute:9.0f}')
        else:
            print(f'{key[0]:5d} {key[1]:3d} {key[2]:>6s} 0  {stat:10s} '
                  f'{"-":>9s} {"-":>7s} {"-":>6s}')
    print('\nsummary ->', summary)


if __name__ == '__main__':
    main()
