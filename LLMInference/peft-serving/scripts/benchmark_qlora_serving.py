"""Fixed-output-length, client-observed vLLM LoRA serving benchmark (stdlib only)."""
import argparse
import concurrent.futures as cf
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path

MODELS = ('base-nf4', 'qlora-e1')
TOKENS = 128


def get_json(url):
    with urllib.request.urlopen(url, timeout=15) as r:
        return json.load(r)


def request(url, model, question, qid):
    payload = {'model': model, 'messages': [{'role': 'user', 'content': question}],
               'temperature': 0, 'max_tokens': TOKENS, 'ignore_eos': True,
               'min_tokens': TOKENS, 'stream': True,
               'stream_options': {'include_usage': True}}
    req = urllib.request.Request(url + '/v1/chat/completions',
                                 data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    first = last = None
    usage = None
    finish = None
    chunks = 0
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as response:
        for raw in response:
            if not raw.startswith(b'data:'):
                continue
            data = raw[5:].strip()
            if data == b'[DONE]':
                break
            item = json.loads(data)
            if item.get('error'):
                raise RuntimeError(item['error'])
            if item.get('usage'):
                usage = item['usage']
            for choice in item.get('choices', []):
                if choice.get('delta', {}).get('content'):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    chunks += 1
                if choice.get('finish_reason') is not None:
                    finish = choice['finish_reason']
    end = time.perf_counter()
    if first is None or usage is None or finish != 'length' or usage.get('completion_tokens') != TOKENS:
        raise RuntimeError(f'Unexpected stream for {model}/{qid}: usage={usage}, finish={finish}, chunks={chunks}')
    return {'model': model, 'id': qid, 'prompt_tokens': usage['prompt_tokens'],
            'completion_tokens': usage['completion_tokens'], 'finish_reason': finish,
            'content_chunks': chunks, 'ttft_ms': (first-start)*1000,
            'tpot_est_ms': (last-first)*1000/(TOKENS-1), 'e2e_ms': (end-start)*1000}


def p95(xs):
    return sorted(xs)[math.ceil(.95*len(xs))-1]


def summarize(rows, wall):
    d = {'requests': len(rows), 'wall_seconds': wall,
         'output_tokens_per_second': sum(r['completion_tokens'] for r in rows)/wall,
         'requests_per_second': len(rows)/wall}
    for k in ('ttft_ms', 'tpot_est_ms', 'e2e_ms'):
        xs = [r[k] for r in rows]
        d[k+'_median'] = statistics.median(xs)
        d[k+'_p95'] = p95(xs)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--url', default='http://127.0.0.1:8000')
    ap.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1]/'data/test_fresh_120.json')
    ap.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'results/qlora_serving_benchmark.json')
    args = ap.parse_args()
    url = args.url.rstrip('/')
    if args.output.exists():
        raise FileExistsError(f'Choose another --output: {args.output}')
    registered = get_json(url+'/v1/models')
    if not set(MODELS) <= {r['id'] for r in registered['data']}:
        raise RuntimeError('Both models must be registered')
    data = json.loads(args.data.read_text(encoding='utf-8'))
    prompts = [(r['id'], r['question']) for r in data if not r['is_impossible']][:16]
    if len(prompts) != 16:
        raise RuntimeError('Expected at least 16 answerable questions')
    result = {'settings': {'output_tokens': TOKENS, 'requests_per_case': len(prompts),
                           'temperature': 0, 'ignore_eos': True, 'min_tokens': TOKENS,
                           'prefix_cache': 'server setting unchanged; not isolated',
                           'timing': 'client SSE first/last nonempty content; TPOT approximate',
                           'p95': 'nearest rank', 'warmup': 'one full request per model per case'},
              'registered_models': registered, 'cases': {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for concurrency in (1, 8):
        for mode in ('base', 'lora', 'mixed'):
            name = f'{mode}_c{concurrency}'
            active = MODELS if mode == 'mixed' else (MODELS[mode == 'lora'],)
            print('Warmup:', name, flush=True)
            for m in active:
                request(url, m, 'Explain the difference between RAM and disk storage.', 'warmup')
            jobs = [(active[i % len(active)], q, qid) for i, (qid,q) in enumerate(prompts)]
            start = time.perf_counter()
            with cf.ThreadPoolExecutor(max_workers=concurrency) as pool:
                rows = list(pool.map(lambda j: request(url,*j), jobs))
            wall = time.perf_counter()-start
            stats = summarize(rows, wall)
            by_model = {m: summarize([r for r in rows if r['model']==m], wall) for m in active}
            result['cases'][name] = {'concurrency': concurrency, 'summary': stats,
                                     'by_model': by_model, 'requests': rows}
            args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
            print(name, json.dumps(stats, ensure_ascii=False), flush=True)
    print('Saved:', args.output)


if __name__ == '__main__':
    main()
