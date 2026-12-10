"""Local HTTP task router and held-out benchmark. No host execution of generated code."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from statistics import mean, median
from collections import Counter
from contextlib import asynccontextmanager

import httpx
import requests
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
import uvicorn
import benchmark_mmlu_humaneval_routing as b

PORT = 8010
ROOT = b.ROOT
OUT = b.OUT / 'live'
REF = Path('/mnt/c/Projects/LLM_Projects/LLMInference/ModelEvaluation/scripts')
EXPECTED = {'mmlu_pro': 'large', 'humaneval': 'small'}


def load_inputs():
    raw = b.DATA.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    policy = json.loads((b.OUT / 'routing_comparison.json').read_text())
    if policy['dataset_sha256'] != digest or policy['policy'] != EXPECTED:
        raise RuntimeError('Frozen dataset/policy mismatch; do not change the held-out rule.')
    rows = [q for q in json.loads(raw)['rows'] if q['split'] == 'test']
    assert len(rows) == 90
    return rows, digest, policy['policy']


def make_app(policy):
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=httpx.Timeout(240, connect=10), trust_env=False) as client:
            app.state.client = client
            yield
    app = FastAPI(lifespan=lifespan)

    @app.get('/health')
    async def health():
        return {'policy': policy, 'scope': 'known task labels; no difficulty classifier'}

    @app.post('/v1/chat/completions')
    async def forward(request: Request):
        payload = await request.json()
        if not isinstance(payload, dict):
            raise HTTPException(400, 'Expected JSON object')
        start = time.perf_counter_ns()
        task = request.headers.get('x-routing-task')
        mode = payload.get('model')
        if task not in policy or mode not in ('router', 'large'):
            raise HTTPException(400, 'Use a known X-Routing-Task and model=router or large')
        chosen = policy[task] if mode == 'router' else 'large'
        lookup_ns = time.perf_counter_ns() - start
        payload['model'] = chosen
        client = request.app.state.client
        upstream = client.build_request('POST', f'http://127.0.0.1:{b.MODELS[chosen]}/v1/chat/completions', json=payload)
        try:
            response = await client.send(upstream, stream=True)
        except httpx.HTTPError as exc:
            raise HTTPException(502, f'Upstream {chosen} unavailable: {type(exc).__name__}') from exc
        headers = {'X-Selected-Model': chosen, 'X-Router-Lookup-Ns': str(lookup_ns), 'Cache-Control': 'no-cache'}
        if response.is_error:
            try:
                raw = await response.aread()
                return JSONResponse({'error': raw.decode(errors='replace')[:2000]}, status_code=response.status_code, headers=headers)
            finally:
                await response.aclose()
        async def stream():
            try:
                async for chunk in response.aiter_bytes():
                    yield chunk
            finally:
                await response.aclose()
        return StreamingResponse(stream(), status_code=response.status_code, media_type=response.headers.get('content-type','text/event-stream'), headers=headers)
    return app


def generate(mode, task, prompt, limit, policy):
    payload = dict(model=mode,messages=[{'role':'user','content':prompt}],temperature=0,top_p=1,top_k=-1,repetition_penalty=1.0,seed=b.SEED,max_tokens=limit,ignore_eos=False,stream=True,stream_options={'include_usage':True})
    expected = policy[task] if mode == 'router' else 'large'
    start=time.perf_counter(); first=last=None; usage=finish=None; done=False; parts=[]
    with requests.post(f'http://127.0.0.1:{PORT}/v1/chat/completions',json=payload,headers={'X-Routing-Task':task},stream=True,timeout=(10,240)) as r:
        if not r.ok: raise RuntimeError(f'HTTP {r.status_code}: {r.text[:1000]}')
        if r.headers.get('X-Selected-Model') != expected: raise RuntimeError('Wrong backend')
        lookup=int(r.headers['X-Router-Lookup-Ns'])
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
    return dict(model=expected,raw_response=''.join(parts),finish_reason=finish,prompt_tokens=int(usage['prompt_tokens']),completion_tokens=n,ttft_ms=None if first is None else (first-start)*1000,tpot_est_ms=None if first is None or n<=1 else (last-first)*1000/(n-1),e2e_ms=(end-start)*1000,router_lookup_ns=lookup)


def smoke(policy):
    for task in policy:
        r=generate('router',task,'Reply with A only.',8,policy)
        print(task, r['model'],repr(r['raw_response']),round(r['e2e_ms'],2),'ms',flush=True)


def atomic_save(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    tmp.replace(path)


def benchmark(mode, rows, digest, policy, ref, image):
    m,h=b.references(ref); info=h.image_info(image)
    for model in set(policy.values()):
        response=requests.get(f'http://127.0.0.1:{b.MODELS[model]}/v1/models',timeout=10); response.raise_for_status()
        if model not in {x['id'] for x in response.json()['data']}: raise RuntimeError('Unexpected backend')
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/f'{mode}.json'; partial=OUT/f'{mode}.partial.json'
    meta=dict(dataset_sha256=digest,policy=policy,mode=mode,docker_image_id=info['id'],scope='Sequential C1 requests through same HTTP proxy; two models resident; no Docker scoring time in E2E')
    if target.exists(): raise RuntimeError(f'Completed result exists: {target}')
    results=[]
    if partial.exists():
        saved=json.loads(partial.read_text())
        if saved['meta']!=meta: raise RuntimeError('Resume metadata mismatch')
        results=saved['rows']
        if len(results)>len(rows): raise RuntimeError('Invalid resume length')
        for q,r in zip(rows,results):
            if any(r.get(k)!=v for k,v in q.items()): raise RuntimeError('Resume row mismatch')
        print(f'Resume {mode}: {len(results)}/{len(rows)}',flush=True)
    def checkpoint(): atomic_save(partial,dict(meta=meta,rows=results))
    def score(r):
        src=r['source']; raw=r['raw_response']
        if r['task']=='mmlu_pro':
            pred=m.extract_answer(raw,len(src['options']),src['options'])
            r.update(prediction=pred,correct=pred==src['answer'],status='unparsed' if pred is None else 'ok')
        else:
            code,parse=h.extract_code(raw,src)
            result=b.check_code(h,code,src,info['id'])
            r.pop('error',None); r.pop('error_type',None)
            r.update(code=code,parse_mode=parse,**result,correct=result['status']=='passed')
    if results and results[-1].get('status')=='runner_error':
        score(results[-1]); checkpoint()
        if results[-1]['status']=='runner_error': raise RuntimeError('Docker runner failed; resume later')
    # Warm both paths for each condition, even if the baseline only selects large.
    smoke(policy)
    for i,q in enumerate(rows[len(results):],len(results)+1):
        r={**q,**generate(mode,q['task'],q['prompt'],b.LIMITS[q['task']],policy)}
        score(r); results.append(r); checkpoint()
        if r['status']=='runner_error': raise RuntimeError('Docker runner failed; resume later')
        if i%10==0 or i==len(rows): print(f'{mode}: {i}/{len(rows)}',flush=True)
    summary=dict(by_task=b.report(results),model_counts=dict(Counter(r['model'] for r in results)),sum_e2e_seconds=sum(r['e2e_ms'] for r in results)/1000,mean_e2e_ms=mean(r['e2e_ms'] for r in results),router_lookup_ns_p50=median(r['router_lookup_ns'] for r in results))
    atomic_save(target,dict(meta=meta,summary=summary,rows=results)); partial.unlink()
    print(json.dumps(summary,indent=2),flush=True)


def summary(digest,policy):
    a,c=[json.loads((OUT/f'{mode}.json').read_text()) for mode in ('large','router')]
    if any(x['meta']['dataset_sha256']!=digest or x['meta']['policy']!=policy for x in (a,c)) or a['meta']['docker_image_id']!=c['meta']['docker_image_id'] or [r['id'] for r in a['rows']]!=[r['id'] for r in c['rows']]: raise RuntimeError('Comparison mismatch')
    result=dict(scope=a['meta']['scope'],large=a['summary'],router=c['summary'],e2e_reduction_pct=100*(1-c['summary']['sum_e2e_seconds']/a['summary']['sum_e2e_seconds']))
    atomic_save(OUT/'comparison.json',result); print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--serve',action='store_true'); g.add_argument('--smoke',action='store_true'); g.add_argument('--benchmark',choices=['large','router']); g.add_argument('--summary',action='store_true')
    p.add_argument('--reference-dir',type=Path,default=REF); p.add_argument('--image',default='python:3.12-slim'); args=p.parse_args()
    rows,digest,policy=load_inputs()
    if args.serve: uvicorn.run(make_app(policy),host='127.0.0.1',port=PORT)
    elif args.smoke: smoke(policy)
    elif args.benchmark: benchmark(args.benchmark,rows,digest,policy,args.reference_dir,args.image)
    else: summary(digest,policy)
