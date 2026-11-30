"""Build the fixed request pool for the BF16-vs-FP8 capacity experiment.

Every prompt is a disjoint window of one long natural-text token stream, and the
window is only accepted if none of its 256-token pages appears anywhere else in
the pool. That makes prefix sharing structurally impossible, so the KV capacity
each arm sees is a function of cache dtype alone. The check is re-run at the end
over the finished material and written into the JSON.
"""

import argparse
import glob
import json
import pathlib
import sys

from transformers import AutoTokenizer

TEXT_SOURCES = [
    '/usr/share/common-licenses/GPL-3',
    '/home/ll/.local/node/CHANGELOG.md',
]


def load_stream(sources=None):
    paths = list(TEXT_SOURCES)
    paths += sorted(glob.glob('/usr/lib/python3.12/*.py'))
    paths += sorted(glob.glob('/usr/lib/python3.12/*/*.py'))
    paths += sorted(glob.glob('/home/ll/.vscode-server/extensions/*/*.md'))[:20]
    if sources:
        paths = sources
    chunks, used = [], []
    for path in paths:
        try:
            text = pathlib.Path(path).read_text(errors='ignore')
        except OSError:
            continue
        if len(text) < 512:
            continue
        chunks.append(text)
        used.append(path)
    return '\n\n'.join(chunks), used


def pages_unique(ids, page, seen):
    for start in range(0, len(ids) - page + 1, page):
        key = tuple(ids[start:start + page])
        if key in seen:
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--lengths', default='4096,8192')
    parser.add_argument('--per-length', type=int, default=32)
    parser.add_argument('--output-tokens', type=int, default=128)
    parser.add_argument('--page', type=int, default=256)
    parser.add_argument('--out', default='experiments/results/kvcap_dataset.json')
    parser.add_argument('--text-source', action='append', help='UTF-8 corpus file; repeat for multiple files')
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    text, used = load_stream(args.text_source)
    stream = []
    for chunk in text.split('\n\n'):
        if not chunk.strip():
            continue
        stream.extend(tokenizer.encode(chunk, add_special_tokens=False))
    print(f'stream tokens: {len(stream)} from {len(used)} files', flush=True)

    import random
    rng = random.Random(20261129)
    lengths = [int(x) for x in args.lengths.split(',')]
    seen_pages = set()
    pool = {}
    cursor = 0
    for length in sorted(lengths, reverse=True):
        requests = []
        for index in range(args.per_length):
            # Shift until every one of this window's pages is globally unique.
            while True:
                if cursor + length > len(stream):
                    raise SystemExit(f'ran out of text at length {length} '
                                     f'({len(requests)} requests built)')
                window = stream[cursor:cursor + length]
                if pages_unique(window, args.page, seen_pages):
                    for start in range(0, length - args.page + 1, args.page):
                        seen_pages.add(tuple(window[start:start + args.page]))
                    cursor += length
                    break
                cursor += args.page // 2
            forced = [rng.randrange(1000, tokenizer.vocab_size - 1000)
                      for _ in range(args.output_tokens)]
            requests.append(dict(request_id=index, length=length, ids=window,
                                 forced=forced))
        pool[str(length)] = requests
        print(f'length {length}: {len(requests)} requests, cursor {cursor}', flush=True)

    checks = {}
    for length, requests in pool.items():
        first_pages = [tuple(r['ids'][:args.page]) for r in requests]
        all_pages = [tuple(r['ids'][s:s + args.page])
                     for r in requests
                     for s in range(0, int(length) - args.page + 1, args.page)]
        checks[length] = dict(
            requests=len(requests),
            first_page_distinct=len(set(first_pages)) == len(first_pages),
            page_count=len(all_pages),
            distinct_pages=len(set(all_pages)),
            duplicate_pages=len(all_pages) - len(set(all_pages)),
            actual_token_lengths=sorted({len(r['ids']) for r in requests}),
            forced_token_lengths=sorted({len(r['forced']) for r in requests}))
        print(length, checks[length], flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        model=args.model, tokenizer=tokenizer.name_or_path,
        stream_tokens=len(stream), text_sources=used,
        page_size=args.page, output_tokens=args.output_tokens,
        seed=20261129, checks=checks, pool=pool), indent=1))
    print('wrote', out, f'{out.stat().st_size / 2**20:.1f} MiB', flush=True)
    broken = [k for k, v in checks.items()
              if not v['first_page_distinct'] or v['duplicate_pages']]
    if broken:
        raise SystemExit(f'prefix sharing present at lengths {broken}')


if __name__ == '__main__':
    sys.exit(main())
