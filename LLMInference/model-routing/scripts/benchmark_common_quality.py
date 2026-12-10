"""Supplemental vLLM quality benchmark: frozen MMLU-Pro 70 / HumanEval 20.
Place in model-routing/scripts; reuses original request and Docker scorer.
Never executes generated code on host. Results independent of routing runs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import requests
import benchmark_mmlu_humaneval_routing as b

OUT = b.ROOT / 'results' / 'supplemental_quality'
EXPECTED = 'd4809bcc284a91f23b1324c09fc2aaffae23c660536de549878755a9089032a9'
GROUPS = {'stage4': ('base-fp16',), 'stage7': ('base-bf16','lora-e1','lora-e3','base-nf4','qlora-e1','qlora-e3')}


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def inputs():
    raw = b.DATA.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError('Frozen dataset hash mismatch')
    rows = [r for r in json.loads(raw)['rows'] if r['split'] == 'test']
    if len(rows) != 90 or sum(r['task']=='mmlu_pro' for r in rows) != 70 or len({r['id'] for r in rows}) != 90:
        raise RuntimeError('Frozen dataset count mismatch')
    return rows, digest


def run(args, rows, digest):
    if args.model not in GROUPS[args.stage]:
        raise ValueError('Model does not belong to stage')
    m,h = b.references(args.reference_dir)
    info = h.image_info(args.image)
    response = requests.get(f'http://127.0.0.1:{args.port}/v1/models', timeout=10)
    response.raise_for_status()
    model = next((x for x in response.json()['data'] if x['id']==args.model), None)
    if model is None:
        raise RuntimeError('Requested model ID absent from server')
    # Do not reuse ephemeral API timestamps/permissions as model identity.
    identity = {k: model.get(k) for k in ('id','root','parent','max_model_len')}
    source_hashes={f:hashlib.sha256((args.reference_dir/f).read_bytes()).hexdigest() for f in ('evaluate_mmlu_pro.py','evaluate_humaneval.py')}
    if not identity['root']:
        raise RuntimeError('Missing model root')
    b.MODELS[args.model]=args.port
    dest=OUT/args.stage;dest.mkdir(parents=True,exist_ok=True)
    final=dest/(args.model+'.json'); partial=dest/(args.model+'.partial.json')
    meta=dict(stage=args.stage, model=identity, port=args.port, dataset_sha256=digest, docker_image=info, scoring_script_hashes=source_hashes, settings=dict(temperature=0,top_p=1,top_k=-1,repetition_penalty=1.0,seed=b.SEED,limits=b.LIMITS,ignore_eos=False,code_timeout_seconds=5), scope='C1 direct vLLM HTTP, 90 frozen Test questions; scoring time excluded from E2E')
    if final.exists(): raise RuntimeError(f'Completed result exists: {final}')
    result=[]
    if partial.exists():
        old=json.loads(partial.read_text());
        if old['meta']!=meta: raise RuntimeError('Resume metadata mismatch')
        result=old['rows']
        if len(result)>len(rows): raise RuntimeError('Invalid partial length')
        for q,r in zip(rows,result):
            if any(r.get(k)!=v for k,v in q.items()) or r.get('model')!=args.model: raise RuntimeError('Resume row mismatch')
        if any(r['status']=='runner_error' for r in result[:-1]): raise RuntimeError('Unexpected runner error in earlier row')
        print(f'Resume: {len(result)}/{len(rows)} saved',flush=True)
    def checkpoint(): atomic(partial,dict(meta=meta,rows=result))
    def score(r):
        src=r['source'];raw=r['raw_response']
        if r['task']=='mmlu_pro':
            pred=m.extract_answer(raw,len(src['options']),src['options']);r.update(prediction=pred,status='unparsed' if pred is None else 'ok',correct=pred==src['answer'])
        else:
            code,mode=h.extract_code(raw,src);checked=b.check_code(h,code,src,info['id']);r.pop('error',None);r.pop('error_type',None);r.update(code=code,parse_mode=mode,**checked,correct=checked['status']=='passed')
    if result and result[-1]['status']=='runner_error':
        score(result[-1]);checkpoint()
        if result[-1]['status']=='runner_error': raise RuntimeError('Docker runner infrastructure failure; resume later')
    if len(result)<len(rows): b.request(args.model,'Reply with A only.',8)
    for i,q in enumerate(rows[len(result):],len(result)+1):
        r={**q,**b.request(args.model,q['prompt'],b.LIMITS[q['task']]),'model':args.model}
        score(r);result.append(r);checkpoint()
        if r['status']=='runner_error': raise RuntimeError('Docker runner infrastructure failure; resume later')
        if i%10==0 or i==len(rows): print(f'{args.model}: {i}/{len(rows)}',flush=True)
    summary=b.report(result);atomic(final,dict(meta=meta,rows=result,summary=summary));partial.unlink()
    print(json.dumps(summary,indent=2));print('Saved:',final)


def summary(args,rows,digest):
    dest=OUT/args.stage; records={}
    for name in GROUPS[args.stage]:
        d=json.loads((dest/(name+'.json')).read_text());assert d['meta']['dataset_sha256']==digest and d['meta']['model']['id']==name
        assert len(d['rows'])==len(rows) and all(all(r.get(k)==v for k,v in q.items()) for q,r in zip(rows,d['rows']))
        assert not any(r['status']=='runner_error' for r in d['rows']);records[name]=d
    if len({d['meta']['docker_image']['id'] for d in records.values()})!=1: raise RuntimeError('Docker image mismatch')
    if len({json.dumps(d['meta']['scoring_script_hashes'],sort_keys=True) for d in records.values()})!=1: raise RuntimeError('Scorer mismatch')
    result=dict(dataset_sha256=digest,stage=args.stage,models={k:b.report(v['rows']) for k,v in records.items()})
    atomic(dest/'comparison.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=GROUPS,required=True);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--model');g.add_argument('--summary',action='store_true');p.add_argument('--port',type=int,default=8000);p.add_argument('--reference-dir',type=Path,default=Path('/mnt/c/Projects/LLM_Projects/LLMInference/ModelEvaluation/scripts'));p.add_argument('--image',default='python:3.12-slim');args=p.parse_args();rows,digest=inputs();summary(args,rows,digest) if args.summary else run(args,rows,digest)
