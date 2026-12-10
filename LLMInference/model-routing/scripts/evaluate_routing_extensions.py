"""Exploratory length-based offline replay and live mixed-request load test.
Never executes generated code. Keeps prior results intact.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
from statistics import mean, median
import time

import benchmark_mmlu_humaneval_routing as b
import live_model_router as live

MODELS = tuple(b.MODELS)
TASKS = tuple(b.LIMITS)
TOLERANCE = 0.10
MIN_BIN = 4
OUT = b.OUT / 'extensions'


def select(scores):
    return next(m for m in MODELS if scores[m] >= max(scores.values()) - TOLERANCE - 1e-12)


def length(q):
    # Fixed reference tokenizer, independent of the chosen model.
    return q['input_tokens']['1.5B']


def bin_name(q, thresholds):
    return 'short' if length(q) <= thresholds[q['task']] else 'long'


def fit(cal, records):
    thresholds = {t: median(length(q) for q in cal if q['task'] == t) for t in TASKS}
    def rates(group):
        return {m: mean(records[m][q['id']]['correct'] for q in group) for m in MODELS}
    policy = {}
    for task in TASKS:
        group = [q for q in cal if q['task'] == task]
        overall = rates(group)
        policy[task] = {}
        for label in ('short', 'long'):
            part = [q for q in group if bin_name(q, thresholds) == label]
            fallback = len(part) < MIN_BIN
            scores = overall if fallback else rates(part)
            policy[task][label] = dict(calibration_n=len(part), scores=scores,
                                        fallback_to_task=fallback, model=select(scores))
    return thresholds, policy


def offline():
    raw = b.DATA.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = json.loads(raw)['rows']
    records = {}
    images = set()
    for model in MODELS:
        data = json.loads((b.OUT / f'{model}.json').read_text())
        if data['dataset_sha256'] != digest or [r['id'] for r in data['rows']] != [q['id'] for q in rows]:
            raise RuntimeError('Dataset mismatch')
        images.add(data['docker_image']['id'])
        for q, r in zip(rows, data['rows']):
            if any(r.get(k) != v for k, v in q.items()) or r.get('model') != model or r['status'] == 'runner_error':
                raise RuntimeError('Invalid baseline row')
        records[model] = {r['id']: r for r in data['rows']}
    if len(images) != 1:
        raise RuntimeError('Docker image mismatch')
    cal = [q for q in rows if q['split'] == 'calibration']
    test = [q for q in rows if q['split'] == 'test']
    thresholds, policy = fit(cal, records)
    previous = json.loads((b.OUT / 'routing_comparison.json').read_text())
    if previous['dataset_sha256'] != digest:
        raise RuntimeError('Previous policy dataset mismatch')
    def summarize(selected):
        return dict(by_task=b.report(selected), model_counts=dict(Counter(r['model'] for r in selected)),
                    sum_e2e_seconds=sum(r['e2e_ms'] for r in selected)/1000)
    comparisons = {m: summarize([records[m][q['id']] for q in test]) for m in MODELS}
    comparisons['task_router'] = summarize([records[previous['policy'][q['task']]][q['id']] for q in test])
    selected = []
    for q in test:
        label = bin_name(q, thresholds)
        chosen = policy[q['task']][label]['model']
        selected.append({**records[chosen][q['id']], 'length_bucket': label})
    comparisons['length_router'] = summarize(selected)
    groups = {}
    for task in TASKS:
        groups[task] = {}
        for label in ('short', 'long'):
            group = [r for r in selected if r['task'] == task and r['length_bucket'] == label]
            groups[task][label] = dict(n=len(group), correct=sum(r['correct'] for r in group),
                                       score=mean(r['correct'] for r in group) if group else None)
    result = dict(scope='Exploratory offline replay; same previously inspected test set; input length is a proxy, not verified difficulty; no live latency',
                  dataset_sha256=digest, thresholds=thresholds, tolerance=TOLERANCE, min_bin=MIN_BIN,
                  policy=policy, comparisons=comparisons, test_by_bucket=groups, selected_rows=selected)
    OUT.mkdir(parents=True, exist_ok=True)
    live.atomic_save(OUT / 'length_replay.json', result)
    print(json.dumps({k:v for k,v in result.items() if k != 'selected_rows'}, indent=2))


def load_test():
    _, digest, policy = live.load_inputs()
    all_rows = json.loads(b.DATA.read_text())['rows']
    # Balanced calibration prompts: actual public benchmark inputs, not new questions.
    groups = {t: [q for q in all_rows if q['split'] == 'calibration' and q['task'] == t][:8] for t in TASKS}
    if any(len(g) != 8 for g in groups.values()):
        raise RuntimeError('Insufficient load-test prompts')
    prompts = [q for pair in zip(*(groups[t] for t in TASKS)) for q in pair]
    # Fixed alternating task order and same workload for each mode/concurrency.
    def send(mode, q):
        return {'id': q['id'], 'task': q['task'], **live.generate(mode, q['task'], q['prompt'], b.LIMITS[q['task']], policy)}
    live.smoke(policy)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'live_load.json'
    if target.exists():
        raise RuntimeError(f'Completed file exists: {target}; preserve before rerun')
    results = []
    # Counterbalance ordering across concurrency levels, without claiming cache isolation.
    for c in (1, 2, 4):
        modes = ('large', 'router') if c != 2 else ('router', 'large')
        for mode in modes:
            with ThreadPoolExecutor(max_workers=c) as pool:
                # Warmup on same prompt subset, excluded from timing.
                list(pool.map(lambda q: send(mode, q), prompts[:c]))
                start = time.perf_counter()
                output = list(pool.map(lambda q: send(mode, q), prompts))
                elapsed = time.perf_counter() - start
            s = dict(mode=mode, concurrency=c, requests=len(output), wall_seconds=elapsed,
                     requests_per_second=len(output)/elapsed,
                     output_tokens=sum(r['completion_tokens'] for r in output),
                     output_tokens_per_second=sum(r['completion_tokens'] for r in output)/elapsed,
                     model_counts=dict(Counter(r['model'] for r in output)),
                     **b.latency(output))
            results.append(dict(summary=s, rows=output))
            live.atomic_save(OUT / 'live_load.partial.json', dict(dataset_sha256=digest, conditions=results))
            print(json.dumps(s), flush=True)
    live.atomic_save(target, dict(scope='Live task-based routing; natural output lengths; 16 calibration prompts per condition; no scoring; single GPU, warm cache, single run per condition', dataset_sha256=digest, policy=policy, conditions=results))
    (OUT / 'live_load.partial.json').unlink()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--offline', action='store_true')
    g.add_argument('--load', action='store_true')
    a = p.parse_args()
    if a.offline:
        offline()
    else:
        load_test()
