"""Sequential model baselines for local vLLM; no model loading in this client."""
import argparse
import concurrent.futures
import hashlib
import itertools
import json
import random
import re
import statistics
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'routing_eval.json'
RESULTS = ROOT / 'results'
MODELS = {'small': 8001, 'medium': 8002, 'large': 8003}


def make_questions():
    rng = random.Random(42)
    out = []
    def add(level, family, prompt, answer):
        out.append(dict(id=f'Q{len(out)+1:03}', difficulty=level, family=family,
                        prompt=prompt, answer=int(answer)))
    for _ in range(10):
        a, b = rng.randint(11, 59), rng.randint(3, 17)
        add('easy', 'arithmetic', f'What is {a} multiplied by {b}?', a*b)
        vals = rng.sample(range(1000, 9999), 4)
        add('easy', 'extraction', f'Order ID: {vals[0]}; invoice ID: {vals[1]}; shipping ID: {vals[2]}; customer ID: {vals[3]}. What is the invoice ID?', vals[1])
    for _ in range(10):
        price, count, discount, fee = rng.randint(2, 30)*20, rng.randint(2, 9), rng.choice([5, 10, 15, 20, 25]), rng.randint(5, 40)
        add('medium', 'discount', f'A shop sells {count} items at {price} dollars each. Apply a {discount}% discount to the total item price, then add a fixed shipping fee of {fee} dollars. What is the final total in dollars?', price*count*(100-discount)//100+fee)
        start, a, b, c = rng.randint(20, 60), rng.randint(3, 15), rng.randint(2, 8), rng.randint(5, 18)
        add('medium', 'inventory', f'A warehouse starts with {start} boxes. It receives {a} boxes on each of 3 days, ships {b} boxes on each of 2 days, and discards {c} damaged boxes. How many boxes remain?', start+3*a-2*b-c)
    for _ in range(10):
        weights = rng.sample(range(2, 24), 8)
        target = rng.randint(15, 42)
        n = sum(sum(s)==target for k in range(1, len(weights)+1) for s in itertools.combinations(weights,k))
        add('hard', 'subset_count', f'Given the distinct numbers {weights}, how many nonempty subsets have a sum of exactly {target}? Each number may be used at most once; order does not matter.', n)
        # A directed acyclic graph. Exact shortest paths by dynamic programming.
        nodes = 'ABCDE'
        edges = [(i,j,rng.randint(2,25)) for i in range(5) for j in range(i+1,5)]
        dist = [0] + [10**9]*4
        for i,j,w in edges:
            dist[j] = min(dist[j],dist[i]+w)
        desc = '; '.join(f'{nodes[i]}->{nodes[j]}: {w}' for i,j,w in edges)
        add('hard', 'shortest_path', f'A directed graph has weighted edges {desc}. What is the minimum total weight of a directed path from A to E?', dist[-1])
    rng.shuffle(out)
    assert len(out)==60 and len({q['prompt'] for q in out})==60
    return out


def prepare():
    DATA.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(make_questions(), ensure_ascii=False, indent=2)+'\n'
    if DATA.exists() and DATA.read_text(encoding='utf-8') != encoded:
        raise RuntimeError(f'Existing dataset differs: {DATA}; refusing to overwrite')
    DATA.write_text(encoded, encoding='utf-8')
    print(f'Dataset: {DATA} (60 questions, 20 per difficulty)')


def route(prompt):
    # Uses input text only, not reference answers or difficulty labels.
    # Fixed rules for the synthetic workload, not a trained classifier.
    t = prompt.lower()
    if any(k in t for k in ('subset', 'directed graph', 'minimum total weight')) or len(t)>300:
        return 'large'
    if any(k in t for k in ('discount', 'warehouse', 'shipping fee')) or len(t)>150:
        return 'medium'
    return 'small'


def request(model, prompt, fixed=False):
    payload = dict(model=model, messages=[{'role':'user','content':prompt+'\nReturn only the final integer, with no explanation.'}],
                   temperature=0, top_p=1, top_k=-1, repetition_penalty=1.0,
                   max_tokens=128, stream=True, stream_options={'include_usage':True}, ignore_eos=fixed)
    start = time.perf_counter()
    first = last = None
    usage = None
    parts = []
    finish = None
    done = False
    with requests.post(f'http://127.0.0.1:{MODELS[model]}/v1/chat/completions', json=payload,
                       stream=True, timeout=(10,180)) as r:
        if not r.ok:
            raise RuntimeError(f'HTTP {r.status_code}: {r.text[:1000]}')
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b'data:'):
                continue
            raw = line[5:].strip()
            if raw == b'[DONE]':
                done = True
                break
            event = json.loads(raw)
            if event.get('error'):
                raise RuntimeError(str(event['error']))
            if event.get('usage'):
                usage = event['usage']
            for choice in event.get('choices', []):
                if choice.get('finish_reason') is not None:
                    finish = choice['finish_reason']
                content = choice.get('delta',{}).get('content')
                if content:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    parts.append(content)
    end = time.perf_counter()
    if not done or usage is None or finish is None:
        raise RuntimeError('Incomplete streaming response or missing usage')
    n = int(usage['completion_tokens'])
    if fixed and n != 128:
        raise RuntimeError(f'Expected 128 output tokens, received {n}')
    return {'prediction': ''.join(parts), 'prompt_tokens':int(usage['prompt_tokens']), 'completion_tokens':n,
            'finish_reason':finish, 'ttft_ms': None if first is None else (first-start)*1000,
            'tpot_est_ms':None if first is None or n<=1 else (last-first)*1000/(n-1),
            'e2e_ms':(end-start)*1000}


def correct(row):
    s = row['prediction'].strip()
    return bool(re.fullmatch(r'[+-]?\d+',s)) and int(s)==row['answer']


def latency(rows):
    out = {}
    for field in ('ttft_ms','tpot_est_ms','e2e_ms'):
        v = sorted(r[field] for r in rows if r[field] is not None)
        if v:
            # Nearest-rank P95.
            out[field+'_p50'] = statistics.median(v)
            out[field+'_p95'] = v[(95*len(v)+99)//100-1]
            out[field+'_n'] = len(v)
    return out


def quality_summary(rows):
    result = {'n':len(rows),'correct':sum(r['correct'] for r in rows),
              'accuracy':sum(r['correct'] for r in rows)/len(rows),
              'format_failures':sum(not bool(re.fullmatch(r'[+-]?\d+',r['prediction'].strip())) for r in rows),
              'length_limit':sum(r['finish_reason']=='length' for r in rows),
              'mean_output_tokens':statistics.mean(r['completion_tokens'] for r in rows),
              **latency(rows)}
    result['by_difficulty'] = {d:{'n':len(s),'accuracy':sum(r['correct'] for r in s)/len(s)}
        for d in ('easy','medium','hard') if (s:=[r for r in rows if r['difficulty']==d])}
    return result


def save_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n', encoding='utf-8')
    temp.replace(path)


def run(model, questions, digest):
    RESULTS.mkdir(parents=True,exist_ok=True)
    port=MODELS[model]
    r=requests.get(f'http://127.0.0.1:{port}/v1/models',timeout=10)
    r.raise_for_status()
    if model not in {x['id'] for x in r.json()['data']}:
        raise RuntimeError(f'{model} is not registered on port {port}')
    print(f'Warmup: {model}',flush=True)
    for _ in range(2): request(model,'What is 7 plus 9?')
    rows=[]
    for i,q in enumerate(questions,1):
        item={**q, **request(model,q['prompt']), 'model':model}
        item['correct']=correct(item)
        rows.append(item)
        if i%10==0: print(f'Quality: {i}/{len(questions)}',flush=True)
    save_json(RESULTS/f'{model}_quality.json',{'dataset_sha256':digest,'rows':rows,'summary':quality_summary(rows)})
    print('Quality:',json.dumps(quality_summary(rows)),flush=True)
    prompts=questions[:16]
    # Identical request sequence and generation length across models/concurrency.
    perf={}
    for c in (1,8):
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
            list(pool.map(lambda q: request(model,q['prompt'],True),prompts[:c]))
            start=time.perf_counter()
            responses=list(pool.map(lambda q: request(model,q['prompt'],True),prompts))
            elapsed=time.perf_counter()-start
        info={'concurrency':c,'requests':len(responses),'wall_seconds':elapsed,
              'output_tokens_per_second':sum(x['completion_tokens'] for x in responses)/elapsed,
              'requests_per_second':len(responses)/elapsed,**latency(responses)}
        perf[str(c)]={'summary':info,'rows':[{'id':q['id'],**x} for q,x in zip(prompts,responses)]}
        print(f'Performance C{c}:',json.dumps(info),flush=True)
    save_json(RESULTS/f'{model}_performance.json',{'dataset_sha256':digest,'conditions':perf})


def summary(questions,digest):
    all_rows={}
    for model in MODELS:
        x=json.loads((RESULTS/f'{model}_quality.json').read_text())
        if x['dataset_sha256']!=digest or [q['id'] for q in questions]!=[r['id'] for r in x['rows']]:
            raise RuntimeError(f'Dataset mismatch for {model}')
        all_rows[model]={r['id']:r for r in x['rows']}
    selected=[]
    for q in questions:
        t=time.perf_counter_ns()
        model=route(q['prompt'])
        overhead=(time.perf_counter_ns()-t)/1e6
        selected.append({**all_rows[model][q['id']], 'router_overhead_ms':overhead})
    result={'scope':'Offline replay using separately served models. No live multi-model or switch latency.',
            'dataset_sha256':digest,'baselines':{m:quality_summary(list(rs.values())) for m,rs in all_rows.items()},
            'router':quality_summary(selected),'model_counts':{m:sum(r['model']==m for r in selected) for m in MODELS},
            'router_overhead_ms_p50':statistics.median(r['router_overhead_ms'] for r in selected),
            'selected_rows':selected}
    save_json(RESULTS/'routing_comparison.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='selected_rows'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true')
    g.add_argument('--model',choices=MODELS)
    g.add_argument('--summary',action='store_true')
    a=p.parse_args()
    if a.prepare: prepare()
    else:
        raw=DATA.read_bytes()
        questions=json.loads(raw)
        digest=hashlib.sha256(raw).hexdigest()
        if a.summary: summary(questions,digest)
        else: run(a.model,questions,digest)
