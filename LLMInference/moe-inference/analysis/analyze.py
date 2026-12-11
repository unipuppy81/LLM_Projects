"""저장된 MoE 원시 데이터의 정합성을 검증하고 통계와 그래프를 생성한다."""
import csv
import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results'
D = R / 'derived'
I = ROOT / 'images'
sys.path.insert(0, str(ROOT / 'scripts'))
from analyze_routing import analyze as routing_plots


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10), (a, b)


def csv_json(path):
    """CSV와 JSON의 행 순서, 필드, 값을 비교한다."""
    rows = list(csv.DictReader(path.open(encoding='utf-8', newline='')))
    obj = read(path.with_suffix('.json'))
    assert len(rows) == len(obj)
    for a, b in zip(rows, obj):
        assert a.keys() == b.keys()
        for k, v in b.items():
            if isinstance(v, bool):
                assert a[k] == str(v)
            elif isinstance(v, (int, float)):
                close(a[k], v)
            else:
                assert a[k] == ('' if v is None else str(v))
    return len(rows)


def routing(name):
    """실제 토큰별 Expert ID에서 모든 할당 집계를 복원한다."""
    p = R / name
    meta, inputs, raw = [read(p / f'{x}.json') for x in ('metadata', 'inputs', 'router_raw')]
    expected = {(x['prompt_id'], step, l): (len(x['input_token_ids']) if step == 0 else 1)
                for x in inputs for step in range(len(x['generated_token_ids'])) for l in range(meta['layers'])}
    agg = defaultdict(lambda: np.zeros(meta['experts'], dtype=np.int64))
    seen = set()
    for r in raw:
        key = (r['prompt'], r['step'], r['layer'])
        assert key not in seen and expected[key] == r['tokens']; seen.add(key)
        assert r['phase'] == ('prefill' if r['step'] == 0 else 'decode')
        ids, weights = np.array(r['expert_ids']), np.array(r['gate_weights'])
        assert ids.shape == weights.shape == (r['tokens'], meta['top_k'])
        assert ((ids >= 0) & (ids < meta['experts'])).all()
        assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        assert np.isfinite(weights).all() and (weights >= 0).all() and np.allclose(weights.sum(1), 1, atol=.01, rtol=0)
        counts = np.bincount(ids.ravel(), minlength=meta['experts'])
        assert np.array_equal(counts, r['counts'])
        for label in (r['prompt'], 'ALL'):
            agg[label, r['phase'], r['layer']] += counts
    assert seen == set(expected)
    counts = pd.read_csv(p/'expert_counts.csv')
    assert len(counts) == len(agg)*meta['experts']
    for key, g in counts.groupby(['prompt','phase','layer']):
        assert np.array_equal(g.sort_values('expert')['count'], agg[key])
    assert len(raw) == meta['router_calls']
    assert sum(sum(r['counts']) for r in raw) == meta['total_assignments']
    out = I if name == 'routing' else I/'deterministic'
    routing_plots(p, out)
    metrics = read(out/'routing_analysis.json')
    # 그래프 폴더에는 이미지, 파생 폴더에는 수치 자료만 둔다.
    (out/'routing_analysis.json').replace(D/f'{name}_analysis.json')
    return dict(calls=len(raw), assignments=meta['total_assignments'], input_tokens=sum(len(x['input_token_ids']) for x in inputs), generated=sum(len(x['generated_token_ids']) for x in inputs), **metrics)


def benchmark(name, routing_name):
    """요청별 단계 시간, 생성 시퀀스, 집계의 일치 여부를 검증한다."""
    p = R/name
    samples, steps, summaries, generated = [read(p/f'{x}.json') for x in ('samples','steps','summary','generated')]
    refs = {r['prompt_id']:r for r in read(R/routing_name/'inputs.json')}
    gs = defaultdict(list)
    for s in steps: gs[s['prompt'],s['repeat']].append(s)
    seqs = {(s['prompt'],s['repeat']):s for s in generated}
    assert len(seqs)==len(samples)==len(gs)==60
    for s in samples:
        key = s['prompt'],s['repeat']; g = sorted(gs[key],key=lambda x:x['step']); seq=seqs[key]
        assert [x['step'] for x in g] == list(range(len(g)))
        assert [x['token_id'] for x in g] == seq['generated_token_ids']
        assert len(g) == s['generated_tokens'] and len(g)-1 == s['decode_tokens']
        assert g[0]['phase']=='prefill' and g[0]['input_tokens']==s['prefill_tokens']==len(refs[s['prompt']]['input_token_ids'])
        assert all(x['phase']=='decode' and x['input_tokens']==1 for x in g[1:])
        close(g[0]['latency_ms'],s['ttft_ms']); close(sum(x['latency_ms'] for x in g[1:]),s['decode_total_ms'])
        close(s['decode_total_ms']/s['decode_tokens'],s['tpot_ms']); close(s['generated_tokens']*1000/s['request_ms'],s['output_tokens_per_s'])
        close(s['decode_tokens']*1000/s['decode_total_ms'],s['decode_tokens_per_s']); assert s['peak_allocated_bytes']-s['baseline_allocated_bytes']==s['incremental_peak_bytes']
        assert s['routing_output_match']==seq['routing_output_match']==(seq['generated_token_ids']==refs[s['prompt']]['generated_token_ids'])
    df=pd.DataFrame(samples); sm=pd.DataFrame(summaries)
    for r in summaries:
        g=df[df.prompt==r['prompt']]; assert len(g)==r['repeats']; assert g.routing_output_match.sum()==r['routing_output_matches']
        for k,v in r.items():
            for suffix,q in [('_mean',None),('_p50',.5),('_p95',.95)]:
                if k.endswith(suffix):
                    a=g[k[:-len(suffix)]]; close(a.mean() if q is None else a.quantile(q),v)
    unique={k:len(set(tuple(x['generated_token_ids']) for x in generated if x['prompt']==k)) for k in refs}
    return sm, dict(requests=len(samples), steps=len(steps), matches=int(df.routing_output_match.sum()), unique_sequences=unique, peak_allocated_bytes=int(df.peak_allocated_bytes.max()))


def topk():
    """Top-K 표본, 검증 결과 및 Expert별 할당을 대조한다."""
    p=R/'topk'; s=pd.read_csv(p/'samples.csv'); z=pd.read_csv(p/'summary.csv'); c=pd.read_csv(p/'expert_counts.csv'); v=pd.read_csv(p/'validation.csv')
    assert len(s)==1440 and len(z)==48 and len(v)==24 and v.passed.all() and v.exact.all() and (v[['max_abs','rmse']]==0).all().all()
    for r in z.itertuples():
        g=s[(s.rows==r.rows)&(s.topk==r.topk)&(s.method==r.method)]; a=c[(c.rows==r.rows)&(c.topk==r.topk)].assignments
        assert len(g)==30 and g.repeat.nunique()==30 and len(a)==32 and a.sum()==r.rows*r.topk==r.assignments and a.max()<=r.rows
        assert (a>0).sum()==r.active_experts and g.incremental_peak_bytes.max()==r.peak_incremental_bytes
        close(a.std(ddof=0)/a.mean(),r.cv); close(g.latency_ms.mean(),r.mean_ms); close(g.latency_ms.median(),r.p50_ms); close(g.latency_ms.quantile(.95),r.p95_ms)
    pivot=z.pivot(index=['rows','topk'],columns='method',values='p50_ms'); speed=pivot.transformers/pivot.direct_sparse
    return z,dict(samples=len(s),conditions=len(v),exact=int(v.exact.sum()),direct_faster=int((speed>1).sum()),speedup_min=float(speed.min()),speedup_max=float(speed.max()))


def profile():
    """SQLite에서 커널 원시 구간과 NVTX 조건별 커널 통계를 추출한다."""
    p=R/'topk_profile'; meta=read(p/'metadata.json')
    with sqlite3.connect(f'file:{p / "moe_topk.sqlite"}?mode=ro',uri=True) as c:
        assert c.execute('pragma integrity_check').fetchone()[0]=='ok'
        kernels=pd.read_sql_query('select s.value as name,k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id',c)
        ranges=pd.read_sql_query('select text,start,end from NVTX_EVENTS where text like "M%"',c)
    assert set(ranges.text)=={x['nvtx'] for x in meta['cases']} and len(ranges)==12
    kernels['duration_ns']=kernels.end-kernels.start
    rows=[]
    for case in meta['cases']:
        n=ranges[ranges.text==case['nvtx']].iloc[0]; k=kernels[(kernels.start>=n.start)&(kernels.end<=n.end)]
        rows.append(dict(**case,kernels=len(k),kernel_time_ns=int(k.duration_ns.sum()),kernels_per_call=len(k)/case['repeats'],kernel_time_us_per_call=k.duration_ns.sum()/case['repeats']/1000))
    df=pd.DataFrame(rows); assert df.kernels.sum()==len(kernels) and df.kernel_time_ns.sum()==kernels.duration_ns.sum()
    by=kernels.groupby('name').duration_ns.agg(['count','sum']).reset_index(); by.to_csv(D/'profile_kernels.csv',index=False)
    def classify(n):
        if any(x in n.lower() for x in ('gemm','gemv','splitkreduce')): return 'GEMM/GEMV + split-K'
        if 'indexfunclargeindex' in n.lower() or 'indexfuncsmallindex' in n.lower(): return 'Index accumulation'
        return 'Other'
    by['category']=by.name.map(classify); cats=by.groupby('category')['sum'].sum(); df.to_csv(D/'profile_cases.csv',index=False)
    return df,dict(kernels=len(kernels),kernel_types=len(by),kernel_time_ns=int(kernels.duration_ns.sum()),category_ns={k:int(v) for k,v in cats.items()},conditions=len(df))


def graphs(a,b,z,p):
    """실측 결과의 비교 그래프를 저장한다."""
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,col,label in zip(axs,['ttft_ms_p50','tpot_ms_p50','output_tokens_per_s_p50'],['TTFT (ms)','TPOT (ms)','Output tokens/s']):
        x=np.arange(len(a)); ax.bar(x-.18,a[col],.36,label='Default'); ax.bar(x+.18,b[col],.36,label='Deterministic'); ax.set(xticks=x,xticklabels=a.prompt,ylabel=label); ax.tick_params(axis='x',rotation=45); ax.grid(axis='y',alpha=.2)
    axs[0].legend(); fig.suptitle('Full-model inference (per-prompt P50)'); fig.savefig(I/'inference_performance.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for m,g in z[z.method=='transformers'].groupby('rows'):
        axs[0].plot(g.topk,g.p50_ms,'o-',label=f'M={m}'); axs[1].plot(g.topk,g.active_experts,'o-',label=f'M={m}')
    for ax,lab in zip(axs,['Latency P50 (ms)','Active experts']): ax.set(xlabel='Top-K',ylabel=lab,xscale='log',xticks=[1,2,4,8,16,32]); ax.set_xticklabels([1,2,4,8,16,32]); ax.grid(alpha=.2); ax.legend()
    fig.savefig(I/'topk_latency_active.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,m in zip(axs,[1,512]):
        q=z[z.rows==m].pivot(index='topk',columns='method',values='p50_ms'); q.plot.bar(ax=ax); ax.set(title=f'M={m}',ylabel='Latency P50 (ms)',xlabel='Top-K'); ax.grid(axis='y',alpha=.2)
    fig.savefig(I/'topk_implementation.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,col,lab in zip(axs,['kernels_per_call','kernel_time_us_per_call'],['Kernel launches / call','Summed GPU kernel time (us) / call']):
        q=p.pivot(index=['rows','topk'],columns='method',values=col); q.index=[f'M{m} K{k}' for m,k in q.index]; q.plot.bar(ax=ax); ax.set(ylabel=lab,xlabel=''); ax.tick_params(axis='x',rotation=40); ax.grid(axis='y',alpha=.2)
    fig.savefig(I/'profile_kernels.png',dpi=180); plt.close(fig)


def main():
    D.mkdir(exist_ok=True); I.mkdir(exist_ok=True)
    pairs={str(p.relative_to(ROOT)):csv_json(p) for p in R.rglob('*.csv') if p.with_suffix('.json').is_file()}
    r=routing('routing'); rd=routing('routing_deterministic'); a,ba=benchmark('benchmark','routing'); b,bb=benchmark('benchmark_deterministic','routing'); z,t=topk(); p,pr=profile()
    orig=read(R/'routing_deterministic/inputs.json'); refs={x['prompt_id']:x['generated_token_ids'] for x in orig}; gen=read(R/'benchmark_deterministic/generated.json'); assert all(x['generated_token_ids']==refs[x['prompt']] for x in gen)
    means={k:{'default':float(a[k].mean()),'deterministic':float(b[k].mean())} for k in ('ttft_ms_p50','tpot_ms_p50','output_tokens_per_s_p50')}
    result=dict(csv_json_pairs=pairs,routing=r,routing_deterministic=rd,benchmark=ba,benchmark_deterministic=bb,deterministic_routing_matches=len(gen),mean_of_prompt_p50=means,topk=t,profile=pr)
    (D/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); graphs(a,b,z,p); print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
