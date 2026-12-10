"""Fixed public benchmark samples, isolated HumanEval checks and offline routing.
Uses the existing ModelEvaluation scoring code through --reference-dir.
No generated Python code is executed on the host.
"""
import argparse
import concurrent.futures
import hashlib
import importlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean, median
import sys
import time
import requests

from benchmark_model_routing import latency, save_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/mmlu_humaneval_routing.json'
OUT = ROOT / 'results/mmlu_humaneval'
MODELS = {'small':8001, 'medium':8002, 'large':8003}
SEED = 42
LIMITS = {'mmlu_pro':32, 'humaneval':512}
MMLU_REV = '3373e0b32277875b8db2aa555a333b78a08477ea'
MMLU = 'TIGER-Lab/MMLU-Pro'
HE = 'openai/openai_humaneval'


def references(path):
    sys.path.insert(0, str(path.resolve()))
    m = importlib.import_module('evaluate_mmlu_pro')
    h = importlib.import_module('evaluate_humaneval')
    if m.REVISION != MMLU_REV:
        raise RuntimeError('Reference MMLU-Pro revision differs')
    return m,h


def prepare(m,h,he_revision):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    if DATA.exists():
        print('Using frozen dataset:', DATA); return
    config=json.loads((ROOT/'configs/models.json').read_text())
    toks={k:AutoTokenizer.from_pretrained(config[k]['path'],local_files_only=True) for k in ('1.5B','3B','7B')}
    rows=[]
    for split,role,count in [('validation','calibration',2),('test','test',5)]:
        ds=load_dataset(MMLU,revision=MMLU_REV,split=split)
        for r in m.select_rows(ds,count,SEED):
            if r['answer'] != chr(65+r['answer_index']): raise ValueError('MMLU gold mismatch')
            rows.append(dict(id=f'mmlu:{split}:{r["question_id"]}',task='mmlu_pro',split=role,category=r['category'],prompt=m.build_prompt(r),source=dict(r)))
    rev=HfApi().dataset_info(HE,revision=he_revision).sha
    ds=load_dataset(HE,revision=rev,split='test')
    test=h.select_rows(ds,20,SEED)
    ids={r['task_id'] for r in test}
    remaining=sorted((r for r in ds if r['task_id'] not in ids),key=lambda r:int(r['task_id'].rsplit('/',1)[1]))
    calibration=random.Random(SEED+1).sample(remaining,10)
    for role,group in [('calibration',calibration),('test',test)]:
        for r in group:
            rows.append(dict(id=r['task_id'],task='humaneval',split=role,category='code',prompt=h.build_prompt(r),source=dict(r)))
    assert len(rows)==128 and len({r['id'] for r in rows})==128
    assert not ({r['prompt'] for r in rows if r['split']=='calibration'} & {r['prompt'] for r in rows if r['split']=='test'})
    overflow=[]
    for q in rows:
        q['input_tokens']={k:len(t.apply_chat_template([{'role':'user','content':q['prompt']}],tokenize=True,add_generation_prompt=True)) for k,t in toks.items()}
        if max(q['input_tokens'].values())+LIMITS[q['task']]>2048: overflow.append(q['id'])
    if overflow:
        raise RuntimeError(f'Original samples exceed 2048 context: {overflow}. Do not replace samples silently; increase context for all models and adjust this check.')
    random.Random(SEED).shuffle(rows)
    save_json(DATA,dict(revisions={MMLU:MMLU_REV,HE:rev},seed=SEED,context_limit=2048,rows=rows))
    print('Saved:',DATA,'\nCounts:',Counter((r['task'],r['split']) for r in rows),'\nHumanEval revision:',rev)


def request(model,prompt,limit,fixed=False):
    payload=dict(model=model,messages=[{'role':'user','content':prompt}],temperature=0,top_p=1,top_k=-1,repetition_penalty=1.0,seed=SEED,max_tokens=limit,ignore_eos=fixed,stream=True,stream_options={'include_usage':True})
    start=time.perf_counter(); first=last=None; usage=finish=None; done=False; parts=[]
    with requests.post(f'http://127.0.0.1:{MODELS[model]}/v1/chat/completions',json=payload,stream=True,timeout=(10,240)) as r:
        if not r.ok: raise RuntimeError(f'HTTP {r.status_code}: {r.text[:1000]}')
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b'data:'): continue
            raw=line[5:].strip()
            if raw==b'[DONE]': done=True; break
            ev=json.loads(raw)
            if ev.get('error'): raise RuntimeError(str(ev['error']))
            if ev.get('usage'): usage=ev['usage']
            for ch in ev.get('choices',[]):
                if ch.get('finish_reason') is not None: finish=ch['finish_reason']
                content=ch.get('delta',{}).get('content')
                if content:
                    now=time.perf_counter(); first=now if first is None else first; last=now; parts.append(content)
    end=time.perf_counter()
    if not done or usage is None or finish is None: raise RuntimeError('Incomplete SSE')
    n=int(usage['completion_tokens'])
    if fixed and n!=limit: raise RuntimeError(f'Expected {limit} tokens, received {n}')
    return dict(raw_response=''.join(parts),finish_reason=finish,prompt_tokens=int(usage['prompt_tokens']),completion_tokens=n,ttft_ms=None if first is None else (first-start)*1000,tpot_est_ms=None if first is None or n<=1 else (last-first)*1000/(n-1),e2e_ms=(end-start)*1000)


def stats(rows):
    return dict(n=len(rows),correct=sum(r['correct'] for r in rows),score=mean(r['correct'] for r in rows),statuses=dict(Counter(r['status'] for r in rows)),length_limit=sum(r['finish_reason']=='length' for r in rows),mean_e2e_ms=mean(r['e2e_ms'] for r in rows),mean_output_tokens=mean(r['completion_tokens'] for r in rows),**latency(rows))


def report(rows):
    return {t:{'metric':'Accuracy' if t=='mmlu_pro' else 'pass@1',**stats([r for r in rows if r['task']==t])} for t in LIMITS}


def check_code(h, code, src, image_id):
    if code is None:
        return {'status':'unparsed'}
    # Retry infrastructure failures only. Keep the original 5-second test limit.
    for attempt in range(1, 4):
        result=h.docker_check(code,src,image_id,5)
        if result['status']!='runner_error':
            return result
        print(f"Docker runner error {attempt}/3: {result.get('error','')}",flush=True)
        if attempt<3: time.sleep(2)
    return result


def run(model,rows,digest,m,h,image):
    response=requests.get(f'http://127.0.0.1:{MODELS[model]}/v1/models',timeout=10); response.raise_for_status()
    if model not in {x['id'] for x in response.json()['data']}: raise RuntimeError('Unexpected model')
    info=h.image_info(image)
    target=OUT/f'{model}.json'; partial=OUT/f'{model}.partial.json'
    if target.exists(): raise RuntimeError(f'Result exists: {target}; preserve or rename before rerun')
    results=[]
    def checkpoint():
        save_json(partial,dict(dataset_sha256=digest,docker_image=info,rows=results))
    if partial.exists():
        saved=json.loads(partial.read_text())
        if saved['dataset_sha256']!=digest or saved['docker_image']['id']!=info['id']:
            raise RuntimeError('Cannot resume: dataset or Docker image differs')
        results=saved['rows']
        if len(results)>len(rows): raise RuntimeError('Invalid partial length')
        for i,r in enumerate(results):
            q=rows[i]
            if r.get('model')!=model or any(r.get(k)!=v for k,v in q.items()):
                raise RuntimeError(f'Cannot resume: partial row {i+1} differs from frozen dataset')
            if r.get('status')=='runner_error':
                if i!=len(results)-1 or q['task']!='humaneval' or r.get('code') is None:
                    raise RuntimeError('Unexpected saved runner error')
            elif r.get('status') not in ({'ok','unparsed'} if q['task']=='mmlu_pro' else {'passed','failed','timeout','unparsed'}):
                raise RuntimeError('Unexpected saved status')
        if results and results[-1]['status']=='runner_error':
            r=results[-1]
            print(f"Resume: rechecking saved code for {r['id']} ({len(results)}/{len(rows)})",flush=True)
            result=check_code(h,r['code'],r['source'],info['id'])
            r.pop('error',None); r.pop('error_type',None)
            r.update(**result,correct=result['status']=='passed')
            checkpoint()
            if r['status']=='runner_error': raise RuntimeError(str(r))
        print(f'Resume: {len(results)}/{len(rows)} completed; preserved prior responses and timing',flush=True)
    if len(results)<len(rows):
        print('Warmup:',model,flush=True)
        request(model,'Reply with A only.',8)
    for i,q in enumerate(rows[len(results):],len(results)+1):
        r={**q,**request(model,q['prompt'],LIMITS[q['task']]),'model':model}
        src=q['source']; raw=r['raw_response']
        if q['task']=='mmlu_pro':
            pred=m.extract_answer(raw,len(src['options']),src['options'])
            r.update(prediction=pred,correct=pred==src['answer'],status='unparsed' if pred is None else 'ok')
        else:
            code,mode=h.extract_code(raw,src)
            result=check_code(h,code,src,info['id'])
            r.update(code=code,parse_mode=mode,**result,correct=result['status']=='passed')
        results.append(r)
        checkpoint()
        if r['status']=='runner_error': raise RuntimeError(str(r))
        if i%10==0 or i==len(rows): print(f'{model}: {i}/{len(rows)}',flush=True)
    summaries={s:report([r for r in results if r['split']==s]) for s in ('calibration','test')}
    save_json(target,dict(dataset_sha256=digest,docker_image=info,rows=results,summaries=summaries)); partial.unlink()
    print(json.dumps(summaries,indent=2),flush=True)


def performance(model,rows,digest):
    # Fixed workload uses calibration MMLU prompts only; no change to quality scores.
    prompts=[r for r in rows if r['task']=='mmlu_pro' and r['split']=='calibration' and max(r['input_tokens'].values())+128<=2048][:16]
    if len(prompts)!=16: raise RuntimeError('Too few context-fitting performance prompts')
    out={}
    for c in (1,8):
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
            list(pool.map(lambda q:request(model,q['prompt'],128,True),prompts[:c]))
            start=time.perf_counter()
            r=list(pool.map(lambda q:request(model,q['prompt'],128,True),prompts))
            elapsed=time.perf_counter()-start
        v=dict(concurrency=c,requests=len(r),wall_seconds=elapsed,output_tokens_per_second=sum(x['completion_tokens'] for x in r)/elapsed,requests_per_second=len(r)/elapsed,**latency(r))
        out[str(c)]={'summary':v,'rows':[{'id':q['id'],**x} for q,x in zip(prompts,r)]}
        print(f'Performance C{c}:',json.dumps(v),flush=True)
    save_json(OUT/f'{model}_performance.json',dict(dataset_sha256=digest,conditions=out))


def summary(rows,digest):
    baselines={}; images=set()
    for model in MODELS:
        data=json.loads((OUT/f'{model}.json').read_text())
        if data['dataset_sha256']!=digest or [r['id'] for r in data['rows']]!=[r['id'] for r in rows]: raise RuntimeError('Dataset mismatch')
        images.add(data['docker_image']['id']); baselines[model]={r['id']:r for r in data['rows']}
    if len(images)!=1: raise RuntimeError('Docker image mismatch')
    cal=[r for r in rows if r['split']=='calibration']; test=[r for r in rows if r['split']=='test']
    # Predeclared tolerance: pick the smallest model within 10 percentage points of best calibration score.
    # Task type is known at request time. No reference answer or test result is used by the router.
    policy={}; evidence={}
    for t in LIMITS:
        group=[q for q in cal if q['task']==t]
        rates={m:mean(baselines[m][q['id']]['correct'] for q in group) for m in MODELS}
        policy[t]=next(m for m in MODELS if rates[m]>=max(rates.values())-0.10-1e-12)
        evidence[t]=rates
    selected=[]
    for q in test:
        start=time.perf_counter_ns(); model=policy[q['task']]; overhead=(time.perf_counter_ns()-start)/1e6
        selected.append({**baselines[model][q['id']],'router_lookup_ms':overhead})
    result=dict(scope='Offline replay: separately served models, no live switch/queue/transport latency. Task labels known, not inferred difficulty.',dataset_sha256=digest,policy=policy,calibration_scores=evidence,baselines={m:report([rs[q['id']] for q in test]) for m,rs in baselines.items()},router=report(selected),model_counts=dict(Counter(r['model'] for r in selected)),router_lookup_ms_p50=median(r['router_lookup_ms'] for r in selected),selected_rows=selected)
    save_json(OUT/'routing_comparison.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='selected_rows'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true'); g.add_argument('--self-test',action='store_true'); g.add_argument('--model',choices=MODELS); g.add_argument('--performance',choices=MODELS); g.add_argument('--summary',action='store_true')
    p.add_argument('--reference-dir',type=Path,default=Path('/mnt/c/Projects/LLM_Projects/LLMInference/ModelEvaluation/scripts'))
    p.add_argument('--image',default='python:3.12-slim'); p.add_argument('--humaneval-revision',default='main')
    a=p.parse_args()
    if a.prepare or a.self_test or a.model: m,h=references(a.reference_dir)
    if a.prepare: prepare(m,h,a.humaneval_revision)
    elif a.self_test:
        from datasets import load_dataset
        d=json.loads(DATA.read_text()); ds=load_dataset(HE,revision=d['revisions'][HE],split='test')
        row=next(r for r in ds if r['task_id']=='HumanEval/0')
        h.self_test(row,h.image_info(a.image)['id'],5)
    else:
        raw=DATA.read_bytes(); rows=json.loads(raw)['rows']; digest=hashlib.sha256(raw).hexdigest()
        if a.model: run(a.model,rows,digest,m,h,a.image)
        elif a.performance: performance(a.performance,rows,digest)
        else: summary(rows,digest)
