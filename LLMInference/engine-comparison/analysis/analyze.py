"""원본 요청·SSE·묶음 기록을 검증하고 비교표와 그래프를 재생성한다."""
import csv
import json
import math
import re
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ENGINES = ('vllm', 'llama.cpp', 'sglang')
LABEL = {'vllm': 'vLLM', 'llama.cpp': 'llama.cpp', 'sglang': 'SGLang'}

def read(path):
    """CSV를 읽는다."""
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def save(path, rows):
    """검증된 파생 데이터를 저장한다."""
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def equal(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-7), (a,b)

def key(row, fields):
    return tuple(str(row[f]) for f in fields)

def audit(name, prefix, expected, warmups):
    """원본 이벤트와 본 측정 행, 집계값, 토큰 수를 교차 검증한다."""
    d = ROOT/'results'/name
    fields = ('engine','cache','input_length','repeat','phase') if prefix else ('engine','input_length','concurrency','repeat','request')
    rows = read(d/'samples.csv'); summary = read(d/'summary.csv')
    raw = [json.loads(l) for p in sorted(d.glob('*/events.jsonl')) for l in p.open(encoding='utf-8')]
    assert len(raw) == expected + warmups and len(rows) == expected
    rawmap = {key(r, fields):r for r in raw if r['repeat'] >= 0}
    assert len(rawmap) == len(rows) and len({key(r, fields) for r in rows}) == len(rows)
    for r in raw:
        assert r['valid'] and r['done'] and r['error'] is None
        assert r['input_tokens'] == r['expected_input_tokens'] == r['input_length'] and r['output_tokens'] == 128
        times = [e['arrival_ms'] for e in r['events'] for c in e['event'].get('choices',[]) if c.get('text')]
        assert times and len(times) == r['text_chunks']
        equal(times[0],r['first_text_ms']); equal(times[-1],r['last_text_ms']); equal((times[-1]-times[0])/127,r['tpot_est_ms'])
        equal((r['end_monotonic']-r['start_monotonic'])*1000,r['latency_ms'])
        assert r['usage']['prompt_tokens']==r['input_length'] and r['usage']['completion_tokens']==128
        assert r['payload']['temperature']==0 and r['payload']['max_tokens']==128 and r['payload']['ignore_eos'] is True
        if r['engine']=='llama.cpp': assert r['payload']['cache_prompt'] == (prefix and r['cache']=='on')
    for r in rows:
        e=rawmap[key(r,fields)]
        assert r['valid']=='True' and int(r['input_tokens'])==e['input_tokens'] and int(r['output_tokens'])==128
        for f in ('first_text_ms','last_text_ms','tpot_est_ms','latency_ms'): equal(r[f],e[f])
    group = ('engine','cache','input_length','phase') if prefix else ('engine','input_length','concurrency')
    assert set(key(r,group) for r in rows)==set(key(r,group) for r in summary)
    waves = [] if prefix else read(d/'waves.csv')
    for s in summary:
        rr=[r for r in rows if key(r,group)==key(s,group)]
        assert len(rr)==int(s['requests'])==int(s['valid'])
        metrics=['first_text_ms','tpot_est_ms','latency_ms'] + (['output_tok_s','cached_tokens_reported'] if prefix else [])
        for f in metrics:
            vals=[float(r[f]) for r in rr if r[f]!='']
            for q,label in ((50,'p50'),(95,'p95')):
                if vals: equal(s[f+'_'+label],np.percentile(vals,q))
                else: assert s[f+'_'+label]==''
        if prefix: mem=[float(r['peak_sampled_gpu_mib']) for r in rr if r['peak_sampled_gpu_mib']!='']
        else:
            ww=[w for w in waves if key(w,group)==key(s,group)]
            assert len(ww)==int(s['waves'])
            for w in ww:
                wr=[r for r in rr if r['repeat']==w['repeat']]
                assert len(wr)==int(w['requests'])==int(w['valid'])==int(w['concurrency'])
                elapsed=(max(float(r['end_monotonic']) for r in wr)-min(float(r['start_monotonic']) for r in wr))*1000
                equal(elapsed,w['elapsed_ms']); equal(len(wr)*128*1000/elapsed,w['aggregate_tok_s'])
            equal(np.median([float(w['aggregate_tok_s']) for w in ww]),s['aggregate_tok_s_p50'])
            mem=[float(w['peak_sampled_gpu_mib']) for w in ww if w['peak_sampled_gpu_mib']!='']
        if mem: equal(max(mem),s['peak_sampled_gpu_mib'])
    return {'measured':len(rows),'warmup':warmups,'events':len(raw),'conditions':len(summary),'output_tokens':len(rows)*128},rows,summary

def cache_audit(rows):
    """API 캐시 보고와 llama.cpp의 실제 prefill 로그를 구분하여 검증한다."""
    evidence=[]
    for r in rows:
        if r['engine'] in ('vllm','sglang') and r['cache']=='on' and r['phase']=='shared':
            assert int(r['cached_tokens_reported'])==int(r['shared_prefix_tokens'])
            evidence.append(dict(engine=r['engine'],cache='on',input_length=r['input_length'],repeat=r['repeat'],reused_tokens=r['cached_tokens_reported'],new_prefill_tokens=int(r['input_length'])-int(r['cached_tokens_reported']),source='API usage'))
    for mode in ('off','on'):
        d=ROOT/'results/prefix_cache'/('llama.cpp_'+mode)
        events=[json.loads(l) for l in (d/'events.jsonl').open()]
        log=(d/'server.log').read_text()
        counts=[int(n) for n in re.findall(r'prompt eval time\s*=.*?/\s*(\d+) tokens',log)]
        assert len(counts)==len(events)==36
        for r,n in zip(events,counts):
            if r['repeat']<0 or r['phase']!='shared': continue
            assert n==(128 if mode=='on' else r['input_length'])
            evidence.append(dict(engine='llama.cpp',cache=mode,input_length=r['input_length'],repeat=r['repeat'],reused_tokens=r['input_length']-n,new_prefill_tokens=n,source='server.log prompt eval time'))
    assert len(evidence)==60
    save(ROOT/'analysis/cache_evidence.csv',evidence)
    return evidence

def plot(b,p):
    """동일 집계 기준(P50)의 실험 그래프를 생성한다."""
    plt.rcParams.update({'figure.dpi':150,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#2563a6','#c17b24','#168678']
    def line(name,xs,selector,fields,title,xlabel,ylabel):
        fig,ax=plt.subplots(figsize=(7.4,4.4),layout='constrained')
        for e,c in zip(ENGINES,colors):
            for field,style,suffix in fields:
                ys=[float(selector(e,x)[field]) for x in xs]
                ax.plot(range(len(xs)),ys,style, color=c,label=LABEL[e]+suffix,linewidth=2,markersize=5)
        ax.set_xticks(range(len(xs)),[str(x) for x in xs]); ax.set(xlabel=xlabel,ylabel=ylabel,title=title); ax.grid(axis='y',alpha=.25); ax.legend(fontsize=9); fig.savefig(ROOT/'images'/name); plt.close(fig)
    bm={(r['engine'],int(r['input_length']),int(r['concurrency'])):r for r in b}
    cs=[1,2,4,8,16,32]; ls=[128,512,2048,4096]
    line('throughput_concurrency.png',cs,lambda e,x:bm[e,512,x],[('aggregate_tok_s_p50','o-','')],'Aggregate output throughput (512 input tokens)','Concurrent requests','Output tokens/s')
    line('latency_concurrency.png',cs,lambda e,x:bm[e,512,x],[('latency_ms_p50','o-',' P50'),('latency_ms_p95','s--',' P95')],'End-to-end latency (512 input tokens)','Concurrent requests','Milliseconds')
    line('first_text_input_length.png',ls,lambda e,x:bm[e,x,1],[('first_text_ms_p50','o-','')],'Time to first nonempty text (concurrency 1)','Input tokens','Milliseconds (P50)')
    line('tpot_concurrency.png',cs,lambda e,x:bm[e,512,x],[('tpot_est_ms_p50','o-','')],'Estimated time per output token (512 input tokens)','Concurrent requests','Milliseconds (P50)')
    fig,ax=plt.subplots(figsize=(6.5,4.2),layout='constrained'); vals=[max(float(r['peak_sampled_gpu_mib']) for r in b if r['engine']==e) for e in ENGINES]; bars=ax.bar([LABEL[e] for e in ENGINES],vals,color=colors); ax.bar_label(bars,fmt='%.0f'); ax.set_ylim(0,13500); ax.axhline(12288,ls='--',color='gray',label='Physical VRAM: 12288 MiB'); ax.set(ylabel='MiB',title='Maximum sampled device-wide VRAM'); ax.legend(); fig.savefig(ROOT/'images/vram.png'); plt.close(fig)
    pm={(r['engine'],int(r['input_length']),r['cache']):r for r in p if r['phase']=='shared'}
    derived=[]
    for e in ENGINES:
        for l in (512,2048,4096):
            off=float(pm[e,l,'off']['first_text_ms_p50']); on=float(pm[e,l,'on']['first_text_ms_p50']); derived.append(dict(engine=e,input_length=l,off_ms=off,on_ms=on,speedup=off/on,reduction_pct=(1-on/off)*100))
    save(ROOT/'analysis/prefix_comparison.csv',derived)
    fig,axes=plt.subplots(1,3,figsize=(11,4.2),layout='constrained',sharey=True)
    for e,ax in zip(ENGINES,axes):
        rr=[r for r in derived if r['engine']==e]; x=np.arange(3)
        ax.bar(x-.18,[r['off_ms'] for r in rr],.36,label='OFF',color='#9ca3af'); ax.bar(x+.18,[r['on_ms'] for r in rr],.36,label='ON',color='#168678'); ax.set_xticks(x,['512','2048','4096']); ax.set(title=LABEL[e],xlabel='Input tokens'); ax.grid(axis='y',alpha=.25)
    axes[0].set_ylabel('First text latency (ms, P50)'); axes[0].legend(); fig.suptitle('Shared-prefix request: cache OFF vs ON'); fig.savefig(ROOT/'images/prefix_cache.png'); plt.close(fig)
    return derived

if __name__=='__main__':
    report={}
    for name,prefix,expected,warmups in [('stream_check',False,3,3),('benchmark',False,594,198),('prefix_smoke',True,12,12),('prefix_cache',True,180,36)]:
        info,rows,summary=audit(name,prefix,expected,warmups); report[name]=info
        if name=='benchmark': b=summary
        if name=='prefix_cache': p=summary; evidence=cache_audit(rows)
    report['cache_evidence']={'api_shared_hits':30,'llama_shared_on':15,'llama_shared_off':15}
    plot(b,p)
    (ROOT/'analysis/validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,indent=2,ensure_ascii=False))
