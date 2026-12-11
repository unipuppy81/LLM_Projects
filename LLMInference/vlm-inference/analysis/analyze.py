"""보존된 VLM 실측 데이터의 정합성을 검증하고 통계 및 그래프를 재생성한다."""
import ast
import csv
import hashlib
import json
import math
import re
import sqlite3
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
DERIVED = RESULTS / 'derived'
IMAGES = ROOT / 'images'
CASES = [(224, 1), (448, 1), (672, 1), (896, 1), (448, 2), (448, 4)]
COLORS = ['red', 'blue', 'green', 'yellow']


def load(path):
    return json.loads((RESULTS / path).read_text(encoding='utf-8'))


def save_csv(name, rows):
    with (DERIVED / name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8), (a, b)


def percentile(values, q):
    """원본 스크립트와 동일한 선형 보간 분위수를 계산한다."""
    v = sorted(values)
    i = (len(v) - 1) * q
    lo = int(i)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (i - lo)


def group(rows, size, count):
    return [r for r in rows if (r['size'], r['image_count']) == (size, count)]


def verify_csv(folder, name):
    """CSV에 포함된 모든 필드를 JSON 원본과 비교한다(추가 JSON 필드는 허용)."""
    raw = load(f'{folder}/{name}.json')
    with (RESULTS / folder / f'{name}.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(raw)
    for row, record in zip(rows, raw):
        for key, value in row.items():
            expected = record[key]
            if isinstance(expected, (bool, list, dict)):
                assert ast.literal_eval(value) == expected, (folder, name, key)
            elif isinstance(expected, (int, float)):
                close(float(value), expected)
            else:
                assert value == expected
    return raw


def verify_generation(row):
    """토큰 도착 시각과 언어 모델 이벤트로 지연시간을 다시 계산한다."""
    times = row['token_arrival_ms']
    durations = row['language_forward_ms']
    assert len(row['output_ids']) == len(times) == len(durations) == row['output_tokens'] == 16
    assert times == sorted(times) and times[-1] <= row['latency_ms']
    close(row['ttft_ms'], times[0])
    close(row['generation_ttft_ms'], times[0] - row['preprocess_ms'] - row['h2d_ms'])
    close(row['tpot_ms'], (times[-1] - times[0]) / 15)
    close(row['llm_prefill_ms'], durations[0])
    close(row['llm_decode_mean_ms'], st.mean(durations[1:]))
    close(row['throughput_tok_s'], 16000 / row['latency_ms'])
    assert row['peak_reserved_bytes'] >= row['peak_allocated_bytes'] > 0


def verify_visual(row):
    size, count = row['size'], row['image_count']
    assert row['visual_tokens'] == count * (size // 28) ** 2
    if 'grid' in row:
        assert row['grid'] == [[1, size // 14, size // 14]] * count


def verify_quality(row):
    words = re.findall(r'[a-z]+', row['answer'].lower())
    assert row['correct'] == (words == COLORS[:row['image_count']])


def profile_stats():
    """SQLite 커널 집계와 Nsight NVTX projection 로그를 교차 검증한다."""
    db = RESULTS / 'profile/vlm.sqlite'
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as c:
        assert c.execute('PRAGMA integrity_check').fetchone() == ('ok',)
        rows = c.execute('SELECT s.value, COUNT(*), SUM(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName GROUP BY k.demangledName ORDER BY SUM(k.end-k.start) DESC').fetchall()
        api = c.execute('SELECT s.value, COUNT(*), SUM(r.end-r.start) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId GROUP BY r.nameId ORDER BY SUM(r.end-r.start) DESC').fetchall()
        nvtx = dict(c.execute("SELECT COALESCE(n.text,s.value),COUNT(*) FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId WHERE n.end IS NOT NULL GROUP BY COALESCE(n.text,s.value)").fetchall())
    kernels = []
    for name, count, ns in rows:
        lower = name.lower()
        if 'pytorch_flash::' in lower:
            category = 'FlashAttention'
        elif any(x in lower for x in ('gemm', 'gemv', 'splitkreduce', 'cublaslt::epilogue')):
            category = 'Matrix and related'
        else:
            category = 'Other'
        kernels.append(dict(kernel=name, instances=count, total_ns=ns, category=category))
    total_ns = sum(r['total_ns'] for r in kernels)
    total_calls = sum(r['instances'] for r in kernels)
    text = (RESULTS / 'profile/stats.log').read_text(encoding='utf-8')
    kernel_block = text.split('** CUDA GPU Kernel Summary')[1].split('** CUDA API Summary')[0]
    log_rows = re.findall(r'^\s*\d+\.\d+\s+(\d+)\s+(\d+)\s+\d', kernel_block, re.M)
    assert (sum(int(a) for a,b in log_rows),sum(int(b) for a,b in log_rows),len(log_rows)) == (total_ns,total_calls,len(kernels))
    phases = []
    for line in text.splitlines():
        m = re.match(r'\s*:R(\d+)_I(\d+)_(request|vision|prefill|decode)\s+PushPop\s+(.*)', line)
        if not m:
            continue
        size, count, phase, tail = m.groups()
        fields = tail.split()
        n = int(fields[2])
        assert n == (45 if phase == 'decode' else 3)
        # Nsight의 NVTX 이름은 DB에 앞쪽 콜론 없이 저장된다.
        name = f'R{size}_I{count}_{phase}'
        assert nvtx.get(name, nvtx.get(':'+name)) == n, (name, nvtx.get(name))
        assert abs(float(fields[3]) - int(fields[0])/n) <= 0.051  # 로그의 소수 첫째 자리 반올림 허용
        phases.append(dict(size=int(size), image_count=int(count), phase=phase, instances=n,
                           projected_total_ns=int(fields[0]), cpu_range_total_ns=int(fields[1]),
                           projected_mean_ms=int(fields[0])/n/1e6, projected_p50_ms=float(fields[4])/1e6,
                           projected_min_ms=int(fields[5])/1e6, projected_max_ms=int(fields[6])/1e6,
                           gpu_ops=int(fields[8]), gpu_ops_per_range=int(fields[8])/n))
    assert len(phases) == 24 and len({(r['size'],r['image_count'],r['phase']) for r in phases}) == 24
    cats = []
    for name in ['Matrix and related', 'FlashAttention', 'Other']:
        ns = sum(r['total_ns'] for r in kernels if r['category'] == name)
        cats.append(dict(category=name, total_ms=ns/1e6, percent=100*ns/total_ns,
                         instances=sum(r['instances'] for r in kernels if r['category'] == name)))
    save_csv('kernel_summary.csv', kernels)
    save_csv('kernel_categories.csv', cats)
    save_csv('nvtx_phases.csv', phases)
    save_csv('cuda_api.csv', [dict(api=n, calls=k, total_ns=t) for n,k,t in api])
    return phases, cats, dict(kernel_calls=total_calls, kernel_types=len(kernels), kernel_total_ms=total_ns/1e6)


def analyze():
    DERIVED.mkdir(exist_ok=True)
    IMAGES.mkdir(exist_ok=True)
    hf, hs = [verify_csv('benchmark', n) for n in ('samples','summary')]
    vl, vs = [verify_csv('serving', n) for n in ('samples','summary')]
    quality, qs = [verify_csv('quality_check', n) for n in ('samples','summary')]
    prof = load('profile/capture_samples.json')
    valid = load('benchmark/validation.json')
    servqual = load('serving/quality.json')
    assert len(hf) == len(vl) == 60 and len(quality) == 36 and len(prof) == 18
    revisions = [load(p)['revision'] for p in ('smoke/result.json','benchmark/metadata.json','serving/metadata.json','quality_check/metadata.json','profile/metadata.json')]
    assert len(set(revisions)) == 1
    source = load('source_review.json')
    assert hashlib.sha256((RESULTS/'modeling_qwen2_5_vl.py.txt').read_bytes()).hexdigest() == source['sha256']
    for row in hf+prof:
        verify_generation(row)
        verify_visual(row)
    for row in valid+quality:
        verify_visual(row)
        verify_quality(row)
    for row in quality:
        assert row['generated_tokens'] == len(row['output_ids'])
        assert row['eos_reached'] == (row['output_ids'][-1] in [151645,151643])
        assert row['reached_limit'] == (len(row['output_ids']) == 16)
        assert row['expected_prefix'] == (re.findall(r'[a-z]+',row['answer'].lower())[:row['image_count']] == row['expected'])
        assert row['original_output_match'] == (row['output_ids'] == group(valid,row['size'],row['image_count'])[0]['output_ids'])
    for row in vl:
        assert row['output_tokens'] == row['usage']['completion_tokens'] == 16
        assert row['input_tokens'] == row['usage']['prompt_tokens']
        assert row['visual_tokens_expected'] == row['image_count']*(row['size']//28)**2
        assert row['finish_reason'] == 'length'
        texts, times = [], []
        for event in row['sse_events']:
            for choice in event['event'].get('choices',[]):
                if choice.get('delta',{}).get('content'):
                    texts.append(choice['delta']['content'])
                    times.append(event['arrival_ms'])
        assert ''.join(texts) == row['answer'] and times == row['text_arrival_ms']
        assert len(times) == row['text_chunks'] and times[-1] <= row['latency_ms']
        close(times[0],row['first_text_ms'])
        close(16000/row['latency_ms'],row['throughput_tok_s'])
    for row in servqual:
        verify_quality(row)
        assert row['answer'] == row['response']['choices'][0]['message']['content'].strip()
    metrics = [k for k in hf[0] if k.endswith(('_ms','_bytes','_tok_s')) and isinstance(hf[0][k],(float,int))]
    comparisons = []
    checked = 0
    for size,count in CASES:
        a,b = group(hf,size,count),group(vl,size,count)
        assert len(a)==len(b)==10 and len(group(prof,size,count))==3
        assert sorted(r['repeat'] for r in a)==sorted(r['repeat'] for r in b)==list(range(1,11))
        h,v = group(hs,size,count)[0], group(vs,size,count)[0]
        assert h['samples']==v['samples']==10
        assert h['visual_tokens']==v['visual_tokens_expected']==count*(size//28)**2
        assert {r['input_tokens'] for r in a+b} == {group(valid,size,count)[0]['input_tokens']}
        for metric in metrics:
            vals = [r[metric] for r in a]
            for suffix,value in [('mean',st.mean(vals)),('p50',percentile(vals,.5)),('p95',percentile(vals,.95)),('min',min(vals)),('max',max(vals))]:
                close(value,h[f'{metric}_{suffix}']); checked+=1
        for metric in ('first_text_ms','latency_ms','throughput_tok_s'):
            for suffix,q in [('p50',.5),('p95',.95)]:
                close(percentile([r[metric] for r in b],q),v[f'{metric}_{suffix}']); checked+=1
        for variant in ('original','count_specific'):
            g=[r for r in group(quality,size,count) if r['variant']==variant]
            qrow=next(r for r in group(qs,size,count) if r['variant']==variant)
            assert len(g)==qrow['repeats']==3
            assert sorted(r['repeat'] for r in g)==[1,2,3]
            for metric in ('correct','expected_prefix','eos_reached','reached_limit'):
                assert sum(r[metric] for r in g)==qrow[metric]; checked+=1
            assert len({tuple(r['output_ids']) for r in g})==qrow['unique_sequences']; checked+=1
        comparisons.append(dict(size=size,image_count=count,visual_tokens=h['visual_tokens'],input_tokens=a[0]['input_tokens'],
            hf_ttft_p50_ms=h['ttft_ms_p50'],hf_latency_p50_ms=h['latency_ms_p50'],hf_tpot_p50_ms=h['tpot_ms_p50'],
            hf_throughput_p50=h['throughput_tok_s_p50'],vllm_first_text_p50_ms=v['first_text_ms_p50'],
            vllm_latency_p50_ms=v['latency_ms_p50'],vllm_throughput_p50=v['throughput_tok_s_p50'],
            throughput_ratio=v['throughput_tok_s_p50']/h['throughput_tok_s_p50'],hf_peak_allocated_p50_mib=h['peak_allocated_bytes_p50']/2**20))
    save_csv('engine_comparison.csv',comparisons)
    phases,cats,profile=profile_stats()
    report=dict(csv_json_pairs=6,summary_stat_values_checked=checked,hf_requests=len(hf),vllm_requests=len(vl),
        hf_tokens=sum(r['output_tokens'] for r in hf),vllm_tokens=sum(r['output_tokens'] for r in vl),
        quality_requests=len(quality),hf_original_quality=sum(r['correct'] for r in valid),
        quality_original_correct=sum(r['correct'] for r in quality if r['variant']=='original'),
        quality_specific_correct=sum(r['correct'] for r in quality if r['variant']=='count_specific'),
        vllm_quality=sum(r['correct'] for r in servqual),profile_requests=len(prof),profile_tokens=sum(r['output_tokens'] for r in prof),
        **profile,sqlite_integrity='ok',source_sha256_match=True,revision=revisions[0])
    (DERIVED/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    plots(hs,vs,qs,comparisons,phases,cats)
    print(json.dumps(report,ensure_ascii=False,indent=2))


def plots(hs,vs,qs,comparisons,phases,cats):
    """실측 집계에서 PNG 그래프를 생성한다. 프로파일러와 일반 측정은 분리한다."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    labels=[f'{s}x{s}\n{n} image'+('s' if n>1 else '') for s,n in CASES]
    x=np.arange(6)
    def start(title,ylabel):
        fig,ax=plt.subplots(figsize=(9.0,4.8),layout='constrained')
        ax.set(title=title,ylabel=ylabel,xticks=x,xticklabels=labels)
        ax.grid(axis='y',alpha=.22); ax.set_axisbelow(True)
        return fig,ax
    def save(fig,name):
        fig.savefig(IMAGES/name,dpi=180,bbox_inches='tight'); plt.close(fig)
    fig,ax=start('Visual and total prompt tokens','Tokens')
    vis=[r['visual_tokens'] for r in comparisons]; total=[r['input_tokens'] for r in comparisons]
    ax.bar(x,vis,label='Visual tokens'); ax.bar(x,np.array(total)-vis,bottom=vis,label='Other prompt tokens'); ax.legend()
    save(fig,'visual_tokens.png')
    fig,ax=start('Transformers: stage latency (P50)','Milliseconds')
    for key,label in [('ttft_ms','TTFT'),('vision_ms','Vision encoder'),('llm_prefill_ms','LLM prefill'),('tpot_ms','TPOT')]:
        ax.plot(x,[r[key+'_p50'] for r in hs],marker='o',label=label)
    ax.set_ylim(bottom=0);ax.legend();save(fig,'transformers_stages.png')
    fig,ax=start('Transformers: request latency and tail latency','Milliseconds')
    ax.bar(x-.18,[r['latency_ms_p50'] for r in hs],.36,label='P50');ax.bar(x+.18,[r['latency_ms_p95'] for r in hs],.36,label='P95');ax.legend();save(fig,'transformers_latency.png')
    fig,ax=start('Transformers: PyTorch peak memory (P50)','MiB')
    ax.plot(x,[r['peak_allocated_bytes_p50']/2**20 for r in hs],marker='o',label='Allocated');ax.plot(x,[r['peak_reserved_bytes_p50']/2**20 for r in hs],marker='o',label='Reserved');ax.legend();save(fig,'transformers_memory.png')
    fig,ax=start('Prompt quality: exact color-list match','Correct requests out of 3')
    for off,variant,label in [(-.18,'original','Original'),(.18,'count_specific','Count-specific')]:
        ax.bar(x+off,[next(r['correct'] for r in group(qs,s,c) if r['variant']==variant) for s,c in CASES],.36,label=label)
    ax.set_ylim(0,3.5);ax.set_yticks([0,1,2,3]);ax.legend();save(fig,'prompt_quality.png')
    fig,ax=start('Nsight Systems: NVTX GPU projected mean duration','Milliseconds per range')
    for i,(phase,label) in enumerate([('vision','Vision'),('prefill','Prefill'),('decode','Decode / step')]):
        ax.bar(x+(i-1)*.25,[next(r['projected_mean_ms'] for r in group(phases,s,c) if r['phase']==phase) for s,c in CASES],.25,label=label)
    ax.legend();save(fig,'profile_stages.png')
    fig,ax=plt.subplots(figsize=(7.5,3.8),layout='constrained')
    ax.barh([r['category'] for r in cats],[r['percent'] for r in cats]);ax.set(xlabel='Share of summed kernel duration (%)',title='Nsight Systems: kernel name classification',xlim=(0,100));ax.invert_yaxis()
    for i,r in enumerate(cats):ax.text(r['percent']+1,i,f"{r['percent']:.2f}%",va='center')
    save(fig,'profile_kernel_categories.png')
    fig,ax=start('Request output throughput (P50; different measurement boundaries)','Output tokens / second')
    ax.bar(x-.18,[r['hf_throughput_p50'] for r in comparisons],.36,label='Transformers direct');ax.bar(x+.18,[r['vllm_throughput_p50'] for r in comparisons],.36,label='vLLM HTTP');ax.legend();save(fig,'engine_throughput.png')
    fig,ax=start('vLLM HTTP: first text and total latency','Milliseconds')
    for key,label in [('first_text_ms_p50','First text P50'),('first_text_ms_p95','First text P95'),('latency_ms_p50','Total P50'),('latency_ms_p95','Total P95')]:
        ax.plot(x,[r[key] for r in vs],marker='o',label=label)
    ax.set_ylim(bottom=0);ax.legend();save(fig,'serving_latency.png')


if __name__ == '__main__':
    analyze()
