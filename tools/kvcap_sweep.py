"""Randomized, fresh-process BF16/FP8 concurrency and block-cap sweeps."""
import argparse
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--backends', default='bf16,fp8')
    p.add_argument('--lengths', default='4096,8192')
    p.add_argument('--concurrency', default='1,2,4,8')
    p.add_argument('--caps-bf16', default='0')
    p.add_argument('--caps-fp8', default='0')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--budget', type=int, default=16384)
    p.add_argument('--max-num-seqs', type=int, default=64)
    p.add_argument('--util', type=float, default=.9)
    p.add_argument('--max-tokens', type=int, default=128)
    p.add_argument('--sampling', choices=['forced', 'normal'], default='forced')
    p.add_argument('--eager', action='store_true')
    p.add_argument('--dataset', default='experiments/results/kvcap_dataset.json')
    p.add_argument('--tag', default='main')
    p.add_argument('--outdir', default='experiments/results/kvcap/runs')
    p.add_argument('--summary', default='experiments/results/kvcap/summary.json')
    a = p.parse_args()
    ints = lambda value: [int(x) for x in value.split(',')]
    backends = a.backends.split(',')
    if not set(backends) <= {'bf16', 'fp8'}:
        p.error('--backends must contain bf16 and/or fp8')
    caps = {'bf16': ints(a.caps_bf16), 'fp8': ints(a.caps_fp8)}
    cells = [(b, length, c, cap) for b in backends for length in ints(a.lengths)
             for c in ints(a.concurrency) for cap in caps[b]]
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'third_party/fa_async_validation'),
                                       str(ROOT), env.get('PYTHONPATH', '')])
    rows = []
    for repeat in range(a.repeats):
        order = list(cells)
        random.Random(a.seed + repeat).shuffle(order)
        for backend, length, concurrency, cap in order:
            out = ROOT / a.outdir / f'{a.tag}_{backend}_L{length}_C{concurrency}_cap{cap}_r{repeat}.json'
            out.parent.mkdir(parents=True, exist_ok=True)
            # Do not mistake a stale successful JSON for a crashed rerun.
            if out.exists():
                p.error(f'output already exists: {out}; use a new --tag')
            command = [sys.executable, str(ROOT / 'tools/kvcap_run.py'),
                       '--model', a.model, '--backend', backend, '--length', str(length),
                       '--concurrency', str(concurrency), '--block-cap', str(cap),
                       '--repeat', str(repeat), '--dataset', a.dataset, '--out', str(out),
                       '--tag', a.tag, '--budget', str(a.budget),
                       '--max-num-seqs', str(a.max_num_seqs), '--util', str(a.util),
                       '--max-tokens', str(a.max_tokens), '--sampling', a.sampling]
            if a.eager:
                command.append('--eager')
            try:
                process = subprocess.run(command, cwd=ROOT, env=env, timeout=a.timeout,
                                         capture_output=True, text=True)
                row = json.loads(out.read_text()) if out.exists() else {
                    'status': 'crashed', 'error': process.stderr[-3000:]}
                row['returncode'] = process.returncode
                if process.returncode and row.get('status') == 'ok':
                    row['status'] = 'crashed'
            except subprocess.TimeoutExpired:
                row = {'status': 'timeout', 'error': f'exceeded {a.timeout}s'}
            row.update(backend=backend, length=length, concurrency=concurrency,
                       block_cap=cap, repeat=repeat, argv=command)
            out.write_text(json.dumps(row, indent=1))
            rows.append(row)
            print(out.name, row['status'], row.get('output_throughput'), flush=True)
    summary = ROOT / a.summary
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps({'args': vars(a), 'rows': rows}, indent=1))
    groups = {}
    for row in rows:
        key = (row['length'], row['concurrency'], row['backend'], row['block_cap'])
        groups.setdefault(key, []).append(row)
    print('length C backend cap successful/total median_output_tok_s')
    for key, group in sorted(groups.items()):
        ok = [x for x in group if x.get('status') == 'ok']
        median = statistics.median(x['output_throughput'] for x in ok) if ok else None
        print(*key, f'{len(ok)}/{len(group)}', median)
    if any(row.get('status') != 'ok' for row in rows):
        raise SystemExit('Some runs failed; see raw JSONs')


if __name__ == '__main__':
    main()
