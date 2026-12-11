"""원시 스트리밍 응답, 집계 CSV, Nsight 통계 및 시간축을 검증하고 그래프를 생성한다."""
import json
import math
import re
import sqlite3
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'derived'
IMG = ROOT / 'images'
PROFILE = ROOT / 'results' / 'cuda_graph_profile_c1_4'
ENGINES = ('vllm', 'sglang')
MODES = ('off', 'on')
OUT.mkdir(exist_ok=True)
IMG.mkdir(exist_ok=True)


def validate_event(d):
    """SSE 기록으로 텍스트, usage, 지연 시간 및 종료 상태를 대조한다."""
    chunks = [(e['arrival_ms'], c['text']) for e in d['events'] for c in e['event'].get('choices', []) if c.get('text')]
    usages = [e['event']['usage'] for e in d['events'] if e['event'].get('usage') is not None]
    assert usages and usages[-1] == d['usage']
    assert d['valid'] and d['done'] and d['error'] is None and chunks
    assert usages[-1]['prompt_tokens'] == d['expected_input_tokens'] == 512
    assert usages[-1]['completion_tokens'] == 128
    assert ''.join(s for _, s in chunks) == d['text']
    assert len(chunks) == d['text_chunks']
    for x,y in [(chunks[0][0], d['first_text_ms']), (chunks[-1][0], d['last_text_ms']), ((chunks[-1][0]-chunks[0][0])/127,d['tpot_est_ms']), ((d['end_monotonic']-d['start_monotonic'])*1000,d['latency_ms'])]:
        assert math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-7)
    assert d['finish_reason'] == 'length'


def validate_benchmark(name):
    """본 측정과 워밍업을 분리하고 원시 기록에서 집계를 재계산한다."""
    p = ROOT/'results'/name
    inp = json.loads((p/'inputs.json').read_text())
    events=[]
    quality=[]
    for e in ENGINES:
        for g in MODES:
            folder=p/f'{e}_{g}'
            for line in (folder/'events.jsonl').open():
                d=json.loads(line);validate_event(d)
                assert (d['engine'],d['graph'])==(e,g)
                assert d['payload']['prompt']==inp[f"512_{d['concurrency']}_{d['repeat']}"][d['request']]
                events.append({k:v for k,v in d.items() if k not in ('events','payload','usage')})
            q=json.loads((folder/'quality.json').read_text())
            for r in q:
                assert r['answer']==r['response']['choices'][0]['text'].strip()
                assert r['correct']==bool(re.fullmatch(re.escape(r['expected'])+r'[.!]?',r['answer']))
            quality.extend(q)
    df=pd.DataFrame(events); measured=df[df.repeat>=0].copy()
    keys=['engine','graph','input_length','concurrency','repeat','request']
    assert not df.duplicated(keys).any()
    samples=pd.read_csv(p/'samples.csv').sort_values(keys).reset_index(drop=True)
    actual=measured.sort_values(keys).reset_index(drop=True)
    for col in samples:
        if col=='error': continue
        if pd.api.types.is_numeric_dtype(samples[col]) and col!='valid':
            assert all(math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-7) for a,b in zip(samples[col],actual[col]))
        else: assert samples[col].tolist()==actual[col].tolist(),col
    assert len(samples)==len(actual)
    waves=pd.read_csv(p/'waves.csv'); summary=pd.read_csv(p/'summary.csv')
    for w in waves.itertuples(index=False):
        group=actual[(actual.engine==w.engine)&(actual.graph==w.graph)&(actual.concurrency==w.concurrency)&(actual.repeat==w.repeat)]
        elapsed=(group.end_monotonic.max()-group.start_monotonic.min())*1000
        assert len(group)==w.requests==w.valid and group.output_tokens.sum()==w.total_output_tokens
        assert math.isclose(elapsed,w.elapsed_ms,rel_tol=1e-9)
        assert math.isclose(w.total_output_tokens/elapsed*1000,w.aggregate_tok_s,rel_tol=1e-9)
        gpu=pd.read_csv(p/f'{w.engine}_{w.graph}'/'gpu_samples.csv')
        v=gpu[(gpu.monotonic>=group.start_monotonic.min())&(gpu.monotonic<=group.end_monotonic.max())].memory_mib.max()
        assert (pd.isna(v) and pd.isna(w.peak_sampled_gpu_mib)) or v==w.peak_sampled_gpu_mib
    for r in summary.itertuples(index=False):
        s=actual[(actual.engine==r.engine)&(actual.graph==r.graph)&(actual.concurrency==r.concurrency)]
        w=waves[(waves.engine==r.engine)&(waves.graph==r.graph)&(waves.concurrency==r.concurrency)]
        assert len(s)==r.requests==r.valid and len(w)==r.waves
        for m in ['first_text_ms','tpot_est_ms','latency_ms']:
            for q in (.5,.95):
                assert math.isclose(s[m].quantile(q),getattr(r,f'{m}_p{int(q*100)}'),rel_tol=1e-9)
        assert math.isclose(w.aggregate_tok_s.median(),r.aggregate_tok_s_p50,rel_tol=1e-9)
        assert w.peak_sampled_gpu_mib.max()==r.peak_sampled_gpu_mib
    paired=actual.pivot(index=['engine','input_length','concurrency','repeat','request'],columns='graph',values='text').reset_index()
    paired['exact_text_match']=paired.off==paired.on
    ref=pd.read_csv(p/'output_consistency.csv',keep_default_na=False).sort_values(list(paired.columns[:5])).reset_index(drop=True)
    assert paired.off.tolist()==ref.off_text.tolist() and paired.on.tolist()==ref.on_text.tolist()
    assert paired.exact_text_match.tolist()==ref.exact_text_match.tolist()
    if name=='cuda_graph':
        paired[~paired.exact_text_match].to_csv(OUT/'output_mismatches.csv',index=False)
        consistency=paired.groupby(['engine','concurrency']).exact_text_match.agg(matches='sum',pairs='count').reset_index()
        consistency['match_pct']=100*consistency.matches/consistency.pairs
        consistency.to_csv(OUT/'output_consistency_by_concurrency.csv',index=False)
    return dict(events=len(df),measured=len(actual),warmup=len(df)-len(actual),quality_correct=sum(r['correct'] for r in quality),quality_total=len(quality),pairs=len(paired),matches=int(paired.exact_text_match.sum())),summary


def parse_stats(path):
    """nsys stats의 모든 표 행을 읽어 정확한 정수 ns와 호출 수를 보존한다."""
    rows=[]; section=None
    for line in path.read_text().splitlines():
        if ' ** CUDA API Summary' in line: section='api'
        elif ' ** CUDA GPU Kernel Summary' in line: section='kernel'
        elif line.startswith('Processing '): section=None
        if section:
            fields=line.split(maxsplit=8)
            if len(fields)==9 and re.fullmatch(r'\d+\.\d+',fields[0]) and fields[1].isdigit() and fields[2].isdigit():
                rows.append(dict(section=section,time_pct=float(fields[0]),total_ns=int(fields[1]),calls=int(fields[2]),avg_ns=float(fields[3]),median_ns=float(fields[4]),min_ns=int(fields[5]),max_ns=int(fields[6]),std_ns=float(fields[7]),name=fields[8].strip()))
    assert {'api','kernel'}=={r['section'] for r in rows}
    return rows


def union(intervals,lo,hi):
    """관측 구간에 잘라 넣고 겹치는 실행 구간을 병합하여 중복 합산을 막는다."""
    spans=sorted((max(a,lo),min(b,hi)) for a,b in intervals if b>lo and a<hi and b>a)
    merged=[]
    for a,b in spans:
        if merged and a<=merged[-1][1]: merged[-1][1]=max(merged[-1][1],b)
        else: merged.append([a,b])
    active=sum(b-a for a,b in merged)
    gaps=[b[0]-a[1] for a,b in zip(merged,merged[1:])]
    return active, gaps


def timeline(db, e,g,expected):
    """커널 시작~종료 범위와 실제 NVTX Decode 범위의 커널 미실행 시간을 계산한다."""
    if not db.stat().st_size:
        return None, []
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as c:
        assert c.execute('pragma quick_check').fetchone()[0]=='ok'
        k=c.execute('select start,end from CUPTI_ACTIVITY_KIND_KERNEL order by start').fetchall()
        assert (len(k),sum(b-a for a,b in k))==expected
        assert c.execute('select count(distinct deviceId) from CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]==1
        other=[]
        for t in ['MEMCPY','MEMSET']:
            other+=c.execute(f'select start,end from CUPTI_ACTIVITY_KIND_{t}').fetchall()
        lo=min(a for a,b in k);hi=max(b for a,b in k)
        busy,gaps=union(k,lo,hi); all_busy,_=union(k+other,lo,hi)
        result=dict(engine=e,graph=g,kernel_span_ms=(hi-lo)/1e6,kernel_union_ms=busy/1e6,kernel_free_ms=(hi-lo-busy)/1e6,kernel_free_pct=100*(hi-lo-busy)/(hi-lo),kernel_memcpy_memset_free_ms=(hi-lo-all_busy)/1e6,inter_kernel_gap_count=len(gaps),inter_kernel_gap_mean_us=sum(gaps)/max(1,len(gaps))/1e3)
        decode=[]
        for i,(a,b) in enumerate(c.execute("select n.start,n.end from NVTX_EVENTS n left join StringIds s on s.id=n.textId where coalesce(n.text,s.value)='Decode' and n.end>n.start order by n.start"),1):
            active,gaps=union(k,a,b)
            decode.append(dict(engine=e,graph=g,decode_index=i,duration_ms=(b-a)/1e6,kernel_union_ms=active/1e6,kernel_free_ms=(b-a-active)/1e6,kernel_free_pct=100*(b-a-active)/(b-a),inter_kernel_gap_mean_us=sum(gaps)/max(1,len(gaps))/1e3))
        return result,decode


def main():
    validation,summary=validate_benchmark('cuda_graph'); smoke,_=validate_benchmark('cuda_graph_smoke')
    profiles=[]; details=[]; times=[]; decodes=[]; profile_events=0; profile_texts={}
    for e in ENGINES:
        for g in MODES:
            p=PROFILE/f'{e}_{g}'; rows=parse_stats(p/'stats.log')
            details.extend(dict(engine=e,graph=g,**r) for r in rows)
            a=[r for r in rows if r['section']=='api']; k=[r for r in rows if r['section']=='kernel']
            launch=[r for r in a if re.match(r'^(?:cuda|cu)LaunchKernel',r['name'])]
            graph=[r for r in a if re.match(r'^(?:cuda|cu)GraphLaunch',r['name'])]
            assert bool(graph)==(g=='on')
            w=json.loads((p/'wave.json').read_text())
            for fn in ['warmup_events.json','events.json']:
                for d in json.loads((p/fn).read_text()):
                    validate_event(d); profile_events+=1
                    if fn=='events.json': profile_texts[e,g]=d['text']
            assert w['valid']==w['requests']==1 and w['total_output_tokens']==128
            count=sum(r['calls'] for r in k); total=sum(r['total_ns'] for r in k)
            profiles.append(dict(engine=e,graph=g,request_ms=w['elapsed_ms'],throughput_tok_s=w['aggregate_tok_s'],api_calls=sum(r['calls'] for r in a),api_sum_ms=sum(r['total_ns'] for r in a)/1e6,individual_launch_calls=sum(r['calls'] for r in launch),individual_launch_sum_ms=sum(r['total_ns'] for r in launch)/1e6,graph_launch_calls=sum(r['calls'] for r in graph),graph_launch_sum_ms=sum(r['total_ns'] for r in graph)/1e6,kernel_instances=count,kernel_sum_ms=total/1e6))
            result,decode=timeline(p/f'{e}_graph_{g}.sqlite',e,g,(count,total))
            if result: times.append(result);decodes.extend(decode)
    prof=pd.DataFrame(profiles); ts=pd.DataFrame(times); de=pd.DataFrame(decodes)
    prof.to_csv(OUT/'profile_summary.csv',index=False);pd.DataFrame(details).to_csv(OUT/'profile_stats_all.csv',index=False)
    ts.to_csv(OUT/'kernel_timeline.csv',index=False)
    de.to_csv(OUT/'decode_nvtx.csv',index=False)
    pd.DataFrame([dict(engine=e,exact_text_match=profile_texts[e,'off']==profile_texts[e,'on']) for e in ENGINES]).to_csv(OUT/'profile_output_consistency.csv',index=False)
    validation['profile_events']=profile_events
    (OUT/'validation.json').write_text(json.dumps(dict(benchmark=validation,smoke=smoke,sqlite_conditions=len(times),profiles=len(profiles)),indent=2))
    metrics=['aggregate_tok_s_p50','first_text_ms_p50','first_text_ms_p95','tpot_est_ms_p50','tpot_est_ms_p95','latency_ms_p50','latency_ms_p95','peak_sampled_gpu_mib']
    wide=summary.pivot(index=['engine','concurrency'],columns='graph',values=metrics)
    wide.columns=[f'{a}_{b}' for a,b in wide.columns];wide=wide.reset_index()
    for m in metrics: wide[m+'_change_pct']=100*(wide[m+'_on']/wide[m+'_off']-1)
    wide.to_csv(OUT/'benchmark_comparison.csv',index=False)
    for metric, name, ylabel in [('aggregate_tok_s_p50','throughput','Output throughput (tok/s)'),('tpot_est_ms_p50','tpot','Estimated TPOT P50 (ms)'),('first_text_ms_p50','first_text','First text P50 (ms)'),('latency_ms_p95','latency_p95','Request latency P95 (ms)'),('peak_sampled_gpu_mib','vram','Peak sampled GPU memory (MiB)')]:
        fig,ax=plt.subplots(figsize=(8,4.6))
        for e in ENGINES:
            for g in MODES:
                s=summary[(summary.engine==e)&(summary.graph==g)].sort_values('concurrency');ax.plot(s.concurrency,s[metric],marker='o',label=f'{e} {g.upper()}',linestyle='-' if g=='on' else '--')
        ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16,32],['1','2','4','8','16','32']);ax.set(xlabel='Concurrent requests',ylabel=ylabel,title='CUDA Graph ON vs OFF');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(IMG/f'{name}.png',dpi=160);plt.close(fig)
    labels=[f'{r.engine} {r.graph.upper()}' for r in prof.itertuples()]
    fig,ax=plt.subplots(figsize=(8,4.5));ax.bar(labels,prof.individual_launch_calls,label='Individual launch APIs');ax.bar(labels,prof.graph_launch_calls,bottom=prof.individual_launch_calls,label='Graph launch APIs');ax.set(ylabel='API records',title='Recorded launch API calls (one profiled request)');ax.legend();fig.tight_layout();fig.savefig(IMG/'launch_api.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));x=list(range(len(labels)));ax.bar([i-.18 for i in x],prof.request_ms,width=.36,label='HTTP elapsed');ax.bar([i+.18 for i in x],prof.kernel_sum_ms,width=.36,label='Sum of GPU kernel durations');ax.set_xticks(x,labels);ax.set(ylabel='Time (ms)',title='Profiled request vs kernel duration sum');ax.legend();fig.tight_layout();fig.savefig(IMG/'profile_time.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));labels2=[f'{r.engine} {r.graph.upper()}' for r in ts.itertuples()];ax.bar(labels2,ts.kernel_union_ms,label='Kernel interval union');ax.bar(labels2,ts.kernel_free_ms,bottom=ts.kernel_union_ms,label='No recorded kernel');ax.set(ylabel='Time (ms)',title='First-to-last kernel span');ax.legend();fig.tight_layout();fig.savefig(IMG/'kernel_timeline.png',dpi=160);plt.close(fig)
    # 호스트 NVTX Decode 범위의 시간 분포를 원본 interval에서 계산한 값으로 비교한다.
    fig,ax=plt.subplots(figsize=(8,4.5))
    for g in MODES:
        d=de[(de.engine=='vllm')&(de.graph==g)]
        ax.plot(d.decode_index,d.duration_ms,label=f'Decode {g.upper()}',linestyle='-' if g=='on' else '--')
        ax.plot(d.decode_index,d.kernel_free_ms,label=f'No kernel {g.upper()}',alpha=.75,linestyle=':' if g=='on' else '-.')
    ax.set(xlabel='Decode NVTX range index',ylabel='Time (ms)',title='vLLM Decode duration and kernel-free time')
    ax.grid(alpha=.25);ax.legend(ncol=2);fig.tight_layout();fig.savefig(IMG/'decode_timeline.png',dpi=160);plt.close(fig)
    # NVTX Decode 범위별 중앙값을 독립적으로 계산한다. 중앙값끼리 합산하지 않는다.
    if not de.empty:
        med=de.drop(columns='decode_index').groupby(['engine','graph'],as_index=False).median(numeric_only=True)
        med['decode_count']=de.groupby(['engine','graph']).size().to_numpy()
        med.to_csv(OUT/'decode_medians.csv',index=False)
    print(json.dumps(dict(benchmark=validation,smoke=smoke),indent=2));print(prof.to_string(index=False));print(ts.to_string(index=False));print(de.groupby(['engine','graph']).median(numeric_only=True).to_string())

if __name__=='__main__': main()
