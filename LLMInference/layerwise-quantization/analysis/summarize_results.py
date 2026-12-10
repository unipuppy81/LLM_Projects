"""Derive tables and charts from the preserved experimental JSON and logs.
Requires numpy and matplotlib; does not load or run the model.
"""
import ast
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results'
I = ROOT / 'images'
I.mkdir(exist_ok=True)
GROUPS = {'baseline': [], 'early': list(range(9)), 'middle': list(range(9,18)), 'late': list(range(19,28)), 'full': list(range(28))}
PROJ = ['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj']
TASKS = {'mmlu_pro': 70, 'humaneval': 20}


def save_csv(name, rows):
    with (R / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def log_text(name):
    return re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', (R / name).read_text())


def match(pattern, text):
    return float(re.search(pattern, text).group(1))


cal = (R / 'calibration.json').read_bytes()
cal_hash = hashlib.sha256(cal).hexdigest()
cal_obj = json.loads(cal)
assert len(cal_obj['samples']) == 294
bench = {g: json.loads((R / f'{g}_benchmark.json').read_text()) for g in GROUPS}
base = bench['baseline']
summary = []
loss = []
paired = []
for g, layers in GROUPS.items():
    d = bench[g]; q = d['quality']; p = d['performance']; s = d['summary']
    assert d['model'] == g and d['smoke'] is False
    assert d['model_source'] == base['model_source'] == cal_obj['model_source']
    assert d['dataset_sha256'] == base['dataset_sha256']
    assert d['docker_image']['id'] == base['docker_image']['id']
    assert [r['id'] for r in q] == [r['id'] for r in base['quality']]
    assert [(r['id'],r['repeat'],r['input_tokens']) for r in p] == [(r['id'],r['repeat'],r['input_tokens']) for r in base['performance']]
    assert len(p) == 12 and all(r['output_tokens'] == 128 for r in p)
    assert Counter(r['task'] for r in q) == TASKS
    for task,n in TASKS.items():
        rs = [r for r in q if r['task']==task]
        assert s[task]['n'] == n and s[task]['correct'] == sum(r['correct'] for r in rs)
        assert np.isclose(s[task]['score_pct'],100*sum(r['correct'] for r in rs)/n)
        assert s[task]['statuses'] == dict(Counter(r['status'] for r in rs))
        if g != 'baseline':
            bs = [r for r in base['quality'] if r['task']==task]
            c = Counter((bool(b['correct']),bool(a['correct'])) for b,a in zip(bs,rs))
            paired.append(dict(model=g,task=task,both_correct=c[True,True],baseline_only=c[True,False],quantized_only=c[False,True],both_wrong=c[False,False]))
    perf = s['performance']
    assert perf['n'] == 12
    for k,col in [('ttft_p50_ms','ttft_ms'),('tpot_p50_ms','tpot_ms'),('decode_tok_s_p50','decode_tok_s')]:
        assert np.isclose(perf[k],median(r[col] for r in p))
    assert np.isclose(perf['ttft_p95_ms'],np.percentile([r['ttft_ms'] for r in p],95))
    assert perf['loaded_mib'] == d['loaded_mib']
    assert perf['peak_allocated_mib'] == max(r['peak_allocated_mib'] for r in p+q)
    if g != 'baseline':
        t=log_text(f'{g}_quantization.log')
        assert 'VERIFICATION PASSED' in t and f'Calibration SHA256: {cal_hash}' in t
        rs=[ast.literal_eval(x) for x in re.findall(r"\{'process': 'gptq', 'layer': \d+, 'module': [^\n]+?\}",t)]
        assert len(rs)==len(layers)*7 and {(r['layer'],r['module']) for r in rs}=={(l,m) for l in layers for m in PROJ}
        for r in rs:
            loss.append(dict(model=g,layer=r['layer'],module=r['module'],loss=float(r['loss']),samples=int(r['samples'])))
        original=match(r'Pre-Quantized model size: ([\d.]+)MB',t)
        size=match(r'(?<!Pre-)Quantized model size: ([\d.]+)MB',t)
        seconds=match(r'Quantization seconds: ([\d.]+)',t)
        verification_mib=match(r'GPU allocated MiB: ([\d.]+)',t)
    else:
        original=match(r'Pre-Quantized model size: ([\d.]+)MB',log_text('early_quantization.log'))
        size=original;seconds=None;verification_mib=None
    summary.append(dict(model=g,mmlu_n=s['mmlu_pro']['n'],mmlu_correct=s['mmlu_pro']['correct'],mmlu_accuracy_pct=s['mmlu_pro']['score_pct'],mmlu_unparsed=s['mmlu_pro']['statuses'].get('unparsed',0),humaneval_n=s['humaneval']['n'],humaneval_passed=s['humaneval']['correct'],humaneval_pass_at_1_pct=s['humaneval']['score_pct'],performance_n=perf['n'],**{k:v for k,v in perf.items() if k!='n'},quantized_blocks=len(layers),quantized_modules=len(layers)*7,quantization_seconds=seconds,model_size_log_mb=size,size_reduction_pct=100*(1-size/original),verification_allocated_mib=verification_mib))

assert bench['late']['quality'] == json.loads((R/'late_benchmark.backup.json').read_text())['quality']
save_csv('measured_summary.csv',summary)
(R/'measured_summary.json').write_text(json.dumps(dict(source='Original benchmark JSON and quantization logs',models=summary),indent=2)+'\n')
save_csv('module_loss.csv',loss)
save_csv('early_loss_from_log.csv',[{k:v for k,v in r.items() if k!='model'} for r in loss if r['model']=='early'])
save_csv('paired_accuracy.csv',paired)

# All four loss maps use the same logarithmic color scale; blank blocks are not quantized.
fig, axes = plt.subplots(4,1,figsize=(13,9),sharex=True,layout='constrained')
positive=[r['loss']*1e6 for r in loss if r['loss']>0]
norm=LogNorm(vmin=min(positive),vmax=max(positive))
for ax,g in zip(axes,list(GROUPS)[1:]):
    arr=np.full((7,28),np.nan)
    for r in loss:
        if r['model']==g: arr[PROJ.index(r['module']),r['layer']]=r['loss']*1e6
    cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#e7e9ed')
    im=ax.imshow(arr,aspect='auto',norm=norm,cmap=cmap,interpolation='nearest')
    ax.set_yticks(range(7),[m.split('.')[-1] for m in PROJ],fontsize=8)
    ax.set_title(g.capitalize()+' INT4',loc='left',fontsize=11)
    ax.set_xticks(range(28));ax.tick_params(axis='x',labelsize=8)
axes[-1].set_xlabel('Decoder block (0-based)')
fig.colorbar(im,ax=axes,label='GPTQ loss × 10⁶ (log scale)',shrink=.85)
fig.suptitle('Module-wise GPTQ reconstruction loss',fontsize=15)
fig.savefig(I/'all_loss_heatmap.png',dpi=180);plt.close(fig)

# Distribution of the original fixed-length performance measurements.
fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for ax,key,title,unit in [(axes[0],'ttft_ms','Time to first token','ms'),(axes[1],'decode_tok_s','Decode throughput','tokens/s')]:
    data=[[r[key] for r in bench[g]['performance']] for g in GROUPS]
    ax.boxplot(data,showfliers=False)
    for j, vals in enumerate(data,1):
        ax.scatter(j+np.linspace(-.09,.09,len(vals)),vals,s=16,alpha=.75)
    ax.set_xticks(range(1,6),[g.capitalize() for g in GROUPS],rotation=20)
    ax.set_ylabel(unit);ax.set_title(title);ax.grid(axis='y',alpha=.25)
fig.suptitle('Fixed-length generation: 12 requests per model')
fig.savefig(I/'performance_distribution.png',dpi=180);plt.close(fig)
print('Validated:',sum(len(d['quality']) for d in bench.values()),'quality rows,',sum(len(d['performance']) for d in bench.values()),'performance rows,',len(loss),'module loss rows')
