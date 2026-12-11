"""원본 CSV/JSON과 프로파일러 데이터의 정합성을 검증하고 집계 및 PNG를 생성한다.

GPU 실행 없이 재현할 수 있으며 scripts/와 원본 측정 파일은 수정하지 않는다.
"""
import csv
import json
import math
import re
import sqlite3
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
OUT = RESULTS / 'derived'
IMAGES = ROOT / 'images'
DTYPES = ('float32', 'float16', 'bfloat16')
ROWS = (1, 16, 128, 512, 2048, 4096)
METHODS = ('torch_eager', 'torch_native_fp32', 'torch_compiled', 'triton_unfused_alloc', 'triton_fused_alloc', 'triton_unfused_prealloc', 'triton_fused_prealloc')
LABELS = ('Eager', 'Native FP32', 'Compiled', 'Unfused alloc', 'Fused alloc', 'Unfused prealloc', 'Fused prealloc')
EXPERIMENTS = {'residual': ('benchmark', 'ncu', 'fusion_profile', 'hidden_size'), 'norm_rope': ('norm_rope_benchmark', 'ncu_norm_rope', 'norm_rope_profile', 'head_dim')}


def save(name, rows):
    """파생 데이터를 CSV와 JSON으로 함께 저장한다."""
    with (OUT / f'{name}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUT / f'{name}.json').write_text(json.dumps(rows, indent=2, allow_nan=False), encoding='utf-8')


def paired(path):
    """CSV의 모든 필드와 JSON 원본이 일치하는지 검사한다."""
    data = json.loads(path.with_suffix('.json').read_text())
    with path.with_suffix('.csv').open(newline='') as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == len(data), path
    for a, b in zip(raw, data):
        assert set(a) == set(b) and all(a[k] == ('' if v is None else str(v)) for k, v in b.items()), path
    return data


def percentile(values, q):
    """실험 코드와 같은 선형 보간 백분위수 정의를 적용한다."""
    s = sorted(values); p = (len(s)-1)*q; i = int(p)
    return s[i] + (s[min(i+1,len(s)-1)] - s[i]) * (p-i)


def benchmark(exp, folder, dim):
    """반복별 지연에서 집계값을 재계산하고 전체 조건과 검증 결과를 대조한다."""
    path = RESULTS / folder
    samples, summary, validation = (paired(path / n) for n in ('samples', 'summary', 'validation'))
    def key(r): return (r['dtype'], r['rows'], r[dim], r['implementation'])
    groups = defaultdict(list)
    for row in samples:
        assert math.isfinite(row['latency_us']) and row['latency_us'] > 0
        groups[key(row)].append(row)
    sizes = (1536,4096,8192) if exp == 'residual' else (128,)
    expected = {(d,m,h,k) for d in DTYPES for m in ROWS for h in sizes for k in METHODS}
    assert set(groups) == expected == {key(r) for r in summary} == {key(r) for r in validation}
    assert len(summary) == len(validation) == len(expected)
    for row in summary:
        g = groups[key(row)]; v = [x['latency_us'] for x in g]
        assert len(v) == row['samples'] == 200 and sorted(x['repeat'] for x in g) == list(range(1,201))
        assert all(x['round'] == (x['repeat']-1)//20+1 and 1 <= x['order'] <= 7 for x in g)
        actual = dict(mean_us=st.mean(v), p50_us=st.median(v), p95_us=percentile(v,.95), min_us=min(v), max_us=max(v))
        assert all(math.isclose(row[k], val, rel_tol=1e-12, abs_tol=1e-12) for k,val in actual.items())
    for row in validation:
        assert row['passed'] and (row['pair_residual_exact'] and row['pair_output_exact'] if exp == 'residual' else row['pair_exact'])
    lookup = {key(r):r for r in summary}
    speed = []
    for d in DTYPES:
        for h in sizes:
            for m in ROWS:
                record = dict(experiment=exp,dtype=d,rows=m,dimension=h)
                for suffix in ('prealloc','alloc'):
                    u,f = (lookup[d,m,h,f'triton_{kind}_{suffix}'] for kind in ('unfused','fused'))
                    record[f'{suffix}_speedup'] = u['p50_us']/f['p50_us']
                speed.append(record)
    return samples, summary, validation, speed


def ncu(exp, folder):
    """Nsight Compute의 단위 행을 확인하고 Q/K 또는 잔차 연산 단위로 합산한다."""
    output, raw = [], []
    fields = ('dram__bytes_read.sum','dram__bytes_write.sum','gpu__time_duration.sum')
    for m in (1,4096):
        for method in ('unfused','fused'):
            p = RESULTS/folder/f'M{m}_triton_{method}_prealloc.csv'
            with p.open(newline='') as f:
                r = csv.DictReader(f); units = next(r); data = list(r)
            assert [units[k] for k in fields] == ['byte','byte','ns']
            count = (2 if method == 'unfused' else 1) * (1 if exp == 'residual' else 2)
            assert len(data) == 3*count and [int(r['ID']) for r in data] == list(range(len(data)))
            for i,r in enumerate(data):
                raw.append(dict(experiment=exp,rows=m,method=method,repeat=i//count+1,kernel=r['Kernel Name'],read_bytes=int(r[fields[0]]),write_bytes=int(r[fields[1]]),duration_ns=int(r[fields[2]])))
            read,write,ns = [sum(int(r[k]) for r in data)/3 for k in fields]
            output.append(dict(experiment=exp,rows=m,method=method,repeats=3,kernels_per_call=count,read_bytes=read,write_bytes=write,total_bytes=read+write,kernel_us=ns/1000))
    return output,raw


def nsys(exp, name):
    """NVTX 구간별 GPU 작업 수와 SQLite 커널 이벤트를 대조한다."""
    rows = []
    pattern = re.compile(r'^\s*:bfloat16_M(\d+)_[HD]\d+_(\w+)\s+PushPop\s+(.*)$')
    for line in (RESULTS/f'{name}_stats.log').read_text().splitlines():
        match = pattern.match(line)
        if match:
            m,method,tail = match.groups(); a = tail.split()
            assert int(a[2]) == 1
            rows.append(dict(experiment=exp,rows=int(m),method=method,repeats=20,gpu_ops=int(a[8]),kernels_per_call=int(a[8])/20,projected_us_per_call=int(a[0])/20000,host_range_us_per_call=int(a[1])/20000))
    assert len(rows)==14
    with sqlite3.connect(f'file:{RESULTS/name}.sqlite?mode=ro',uri=True) as c:
        assert c.execute('pragma integrity_check').fetchone()[0]=='ok'
        assert c.execute('select count(*) from CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]==sum(r['gpu_ops'] for r in rows)
        kernels = [dict(experiment=exp,kernel=k,instances=n,total_ns=t,mean_ns=t/n,max_ns=x) for k,n,t,x in c.execute('select s.value,count(*),sum(k.end-k.start),max(k.end-k.start) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName group by s.value')]
    return rows,kernels


def plots(speed, summaries, memory, counts):
    """실측 기반 그래프를 생성한다. 영문 축은 폰트 의존성을 피한다."""
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    colors = ('#2563a6','#c07825','#24816d')
    for exp in EXPERIMENTS:
        s = [r for r in speed if r['experiment']==exp]; dims=sorted({r['dimension'] for r in s})
        fig, axs=plt.subplots(2,len(dims),figsize=(4.6*len(dims),6.4),squeeze=False,layout='constrained')
        for i,h in enumerate(dims):
            for j,suffix in enumerate(('prealloc','alloc')):
                ax=axs[j,i]
                for d,col in zip(DTYPES,colors):
                    g=[r for r in s if r['dimension']==h and r['dtype']==d]
                    ax.plot(range(6),[r[f'{suffix}_speedup'] for r in g],marker='o',label=d,color=col)
                ax.axhline(1,color='gray',ls='--',lw=1); ax.set_xticks(range(6),ROWS); ax.set_xlabel('Token rows'); ax.set_ylabel('P50 speedup (x)'); ax.set_title(f'{suffix} | {"H" if exp=="residual" else "D"}={h}'); ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.suptitle('Residual add + RMSNorm' if exp=='residual' else 'Q/K RMSNorm + RoPE'); fig.savefig(IMAGES/f'{exp}_speedup.png',dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained'); h=dims[0]
        for method,label in zip(METHODS,LABELS):
            g=sorted([r for r in summaries[exp] if r['dtype']=='bfloat16' and r[EXPERIMENTS[exp][3]]==h and r['implementation']==method],key=lambda x:x['rows'])
            ax.plot(range(6),[r['p50_us'] for r in g],marker='o',label=label)
        ax.set_xticks(range(6),ROWS); ax.set_yscale('log'); ax.set_ylabel('P50 latency (us, log scale)'); ax.set_xlabel('Token rows'); ax.set_title(f'{exp}: BF16, dimension={h}'); ax.grid(alpha=.2); ax.legend(ncol=2,fontsize=8); fig.savefig(IMAGES/f'{exp}_latency.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for i,exp in enumerate(EXPERIMENTS):
        for j,m in enumerate((1,4096)):
            ax=axs[i,j]; g=[r for r in memory if r['experiment']==exp and r['rows']==m]; div=1024 if m==1 else 2**20
            read=[r['read_bytes']/div for r in g]; write=[r['write_bytes']/div for r in g]
            ax.bar(['Unfused','Fused'],read,label='Read',color=colors[0]); ax.bar(['Unfused','Fused'],write,bottom=read,label='Write',color=colors[2]); ax.set_ylabel('KiB / call' if m==1 else 'MiB / call'); ax.set_title(f'{exp} | M={m}'); ax.legend();ax.grid(axis='y',alpha=.2)
    fig.suptitle('Measured DRAM traffic (Nsight Compute)');fig.savefig(IMAGES/'dram_traffic.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for ax,exp in zip(axs,EXPERIMENTS):
        g=[r for r in memory if r['experiment']==exp];
        for i,method in enumerate(('unfused','fused')):
            v=[r['kernel_us'] for r in g if r['method']==method];ax.bar([x+(i-.5)*.34 for x in range(2)],v,width=.34,label=method,color=colors[i])
        ax.set_xticks([0,1],['1','4096']);ax.set_ylabel('Sum of kernel times (us/call)');ax.set_xlabel('Token rows');ax.set_title(exp);ax.legend();ax.grid(axis='y',alpha=.2)
    fig.savefig(IMAGES/'ncu_kernel_time.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained'); chosen=[0,1,2,5,6]
    for i,exp in enumerate(EXPERIMENTS):
        v=[next(r['kernels_per_call'] for r in counts if r['experiment']==exp and r['rows']==1 and r['method']==METHODS[k]) for k in chosen]
        ax.bar([x+(i-.5)*.35 for x in range(5)],v,width=.35,label=exp,color=colors[i])
    ax.set_xticks(range(5),[LABELS[k] for k in chosen],rotation=15);ax.set_ylabel('GPU kernels / call');ax.legend();ax.grid(axis='y',alpha=.2);fig.savefig(IMAGES/'kernel_counts.png',dpi=160);plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True);IMAGES.mkdir(exist_ok=True)
    speed=[]; summaries={}; memory=[]; raw=[]; counts=[]; kernels=[]; audit={}
    for exp,(bench,ncu_dir,nsys_name,dim) in EXPERIMENTS.items():
        samples,summary,valid,s=benchmark(exp,bench,dim);speed+=s;summaries[exp]=summary
        a,b=ncu(exp,ncu_dir);memory+=a;raw+=b
        a,b=nsys(exp,nsys_name);counts+=a;kernels+=b
        audit[exp]=dict(samples=len(samples),summary_rows=len(summary),validation_passed=len(valid),exact_conditions=len(s),ncu_kernels=len([r for r in raw if r['experiment']==exp]),nsys_gpu_ops=sum(r['gpu_ops'] for r in counts if r['experiment']==exp))
    for name in ('correctness','norm_rope_check','norm_rope_default_check/norm_rope_check'):
        a=paired(RESULTS/name);audit[name]=dict(total=len(a),passed=sum(r['passed'] for r in a))
    assert audit['correctness']==dict(total=108,passed=108)
    assert audit['norm_rope_check']==dict(total=42,passed=42)
    assert audit['norm_rope_default_check/norm_rope_check']==dict(total=42,passed=40)
    save('speedup',speed);save('ncu_summary',memory);save('ncu_launches',raw);save('nsys_ranges',counts);save('nsys_kernels',kernels)
    plots(speed,summaries,memory,counts)
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
