#!/usr/bin/env python3
"""Sequential paired prefix-cache benchmark for vLLM OpenAI completions."""
import argparse
import csv
import json
import random
import re
import statistics
import time
from pathlib import Path

import requests


def counters(session, base):
    r = session.get(base + '/metrics', timeout=30)
    r.raise_for_status()
    totals = {}
    for key in ('prefix_cache_queries', 'prefix_cache_hits'):
        pattern = rf'^vllm:{key}(?:_total)?(?:\{{[^\n]*\}})?\s+([\d.eE+-]+)(?:\s|$)'
        vals = re.findall(pattern, r.text, re.M)
        totals[key] = sum(map(float, vals)) if vals else None
    return totals, r.text


def request(session, base, prompt):
    payload = dict(model='qwen-prefix', prompt=prompt, max_tokens=1,
                   temperature=0, ignore_eos=True, stream=True,
                   stream_options={'include_usage': True})
    first = None
    usage = None
    finish = None
    t0 = time.perf_counter_ns()
    with session.post(base + '/v1/completions', json=payload, stream=True,
                      timeout=(10, 180)) as resp:
        resp.raise_for_status()
        for raw in resp.iter_lines(chunk_size=1):
            if not raw.startswith(b'data: '):
                continue
            data = raw[6:]
            if data == b'[DONE]':
                break
            obj = json.loads(data)
            if obj.get('error'):
                raise RuntimeError(obj['error'])
            for choice in obj.get('choices', []):
                # A generated token can decode to an empty string. With exactly
                # one output token, use the terminal generation event as fallback.
                if first is None and (choice.get('text') or choice.get('finish_reason') is not None):
                    first = time.perf_counter_ns()
                if choice.get('finish_reason') is not None:
                    finish = choice['finish_reason']
            if obj.get('usage') is not None:
                usage = obj['usage']
    end = time.perf_counter_ns()
    if first is None or usage is None or finish is None:
        raise RuntimeError('Missing generation event or usage: ' + str(usage))
    if usage.get('prompt_tokens') != len(prompt) or usage.get('completion_tokens') != 1:
        raise RuntimeError(f'Unexpected token counts: {usage}; expected {len(prompt)} + 1')
    details = usage.get('prompt_tokens_details') or {}
    return {'ttft_ms': (first-t0)/1e6, 'e2e_ms': (end-t0)/1e6,
            'prompt_tokens': usage['prompt_tokens'], 'completion_tokens': 1,
            'cached_tokens_api': details.get('cached_tokens'), 'finish_reason': finish}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['off', 'on'])
    p.add_argument('--base-url', default='http://127.0.0.1:8000')
    p.add_argument('--out', default='results')
    args = p.parse_args()
    base = args.base_url.rstrip('/')
    out = Path(args.out) / args.mode
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    rows = []
    session = requests.Session()
    # Distinct warmup prefix; first token of every measured pair is unique.
    for length in (512, 2048, 8192, 16384):
        request(session, base, [900] + [rng.randrange(1000, 20000) for _ in range(length+63)])
    before, raw = counters(session, base)
    (out/'metrics_before.txt').write_text(raw)
    fields = ['mode','prefix_tokens','suffix_tokens','pair','request','ttft_ms','e2e_ms','prompt_tokens','completion_tokens','cached_tokens_api','finish_reason']
    with (out/'requests.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for li, length in enumerate((512, 2048, 8192, 16384)):
            for i in range(10):
                prefix = [100+li*10+i] + [rng.randrange(1000,20000) for _ in range(length-1)]
                suffix_a = [500] + [rng.randrange(1000,20000) for _ in range(63)]
                suffix_b = [501] + [rng.randrange(1000,20000) for _ in range(63)]
                for label, suffix in [('first', suffix_a), ('second', suffix_b)]:
                    result = request(session, base, prefix + suffix)
                    row = dict(mode=args.mode,prefix_tokens=length,suffix_tokens=64,pair=i+1,request=label,**result)
                    rows.append(row)
                    writer.writerow(row)
                    f.flush()
                    print(f'{args.mode} prefix={length:5d} pair={i+1:2d} {label:6s} TTFT={result["ttft_ms"]:9.2f} ms', flush=True)
    time.sleep(2)
    after, raw = counters(session, base)
    (out/'metrics_after.txt').write_text(raw)
    delta = {k: after[k]-before[k] if after[k] is not None and before[k] is not None else None for k in before}
    summary = []
    for length in (512, 2048, 8192, 16384):
        a,b = [[r['ttft_ms'] for r in rows if r['prefix_tokens']==length and r['request']==label] for label in ('first','second')]
        item = {'prefix_tokens':length,'first_median_ms':statistics.median(a),'second_median_ms':statistics.median(b), 'first_mean_ms':statistics.mean(a),'second_mean_ms':statistics.mean(b)}
        item['speedup']=item['first_median_ms']/item['second_median_ms']
        summary.append(item)
        print(json.dumps(item), flush=True)
    result={'mode':args.mode,'seed':42,'requests':len(rows),'counter_before':before,'counter_after':after,'counter_delta':delta,'summary':summary}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Cache metric delta:', delta)


if __name__ == '__main__':
    main()
