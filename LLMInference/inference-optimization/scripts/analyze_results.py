#!/usr/bin/env python3
"""Recompute tables and figures from selected experimental records; no GPU needed."""
import csv,json,statistics as st
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results'; F=R/'figures';F.mkdir(exist_ok=True)
def readcsv(p):
 with p.open() as f:return list(csv.DictReader(f,skipinitialspace=True))
def write(name,rows):
 with (R/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def avg(x):return st.mean(x)
def plot(name,x,series,ylabel,xlabel,log=False):
 fig,ax=plt.subplots(figsize=(7.4,4.4));
 for label,y in series:ax.plot(range(len(x)),y,marker='o',label=label)
 ax.set_xticks(range(len(x)),[str(v) for v in x]);ax.set(xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.25);ax.legend();
 if log:ax.set_yscale('log')
 fig.tight_layout();fig.savefig(F/(name+'.png'),dpi=150);plt.close(fig)
fa=[]
for phase in ['prefill','decode']:
 for p in sorted((R/'flash_attention'/phase).glob('*.json')):
  b=json.loads(p.read_text())[0];g=readcsv(p.with_name(p.stem+'_gpu.csv'));idle=int(g[0]['memory.used [MiB]']);active=[r for r in g if int(r['memory.used [MiB]'])>idle+2000 and float(r['utilization.gpu [%]'])>=80];assert active
  times=[datetime.strptime(r['timestamp'],'%Y/%m/%d %H:%M:%S.%f') for r in g]; rev=sum(a>b for a,b in zip(times,times[1:]));assert all(0<x<60e9 for x in b['samples_ns'])
  power=avg(float(r['power.draw [W]']) for r in active)
  fa.append(dict(phase=phase,length=b['n_prompt'] if phase=='prefill' else b['n_depth'],fa=int(b['flash_attn']),reps=len(b['samples_ns']),tok_s=b['avg_ts'],std_tok_s=b['stddev_ts'],cv_pct=100*b['stddev_ts']/b['avg_ts'],avg_ms=b['avg_ns']/1e6,idle_mib=idle,peak_mib=max(int(r['memory.used [MiB]']) for r in g),gpu_samples=len(g),active_samples=len(active),active_mean_power_w=power,active_mean_sm_mhz=avg(float(r['clocks.current.sm [MHz]']) for r in active),active_mean_util_pct=avg(float(r['utilization.gpu [%]']) for r in active),max_temp_c=max(int(r['temperature.gpu']) for r in g),estimated_tok_j=b['avg_ts']/power if phase=='prefill' else '',timestamp_reversals=rev))
fa.sort(key=lambda r:(r['phase'],r['length'],r['fa']));write('flash_summary.csv',fa)
for phase in ['prefill','decode']:
 a=[r for r in fa if r['phase']==phase];x=[r['length'] for r in a if r['fa']==0];
 for metric,label in [('tok_s','Throughput (tokens/s)'),('peak_mib','Peak sampled GPU VRAM (MiB)')]:plot(phase+'_'+metric,x,[(f'FA {"ON" if k else "OFF"}',[r[metric] for r in a if r['fa']==k]) for k in [0,1]],label,'Prompt tokens' if phase=='prefill' else 'Initial KV depth (tokens)')
ks=[]
for p in sorted((R/'flash_attention'/'profiling').glob('*_kern_sum.csv')):
 a=readcsv(p);total=sum(int(r['Total Time (ns)']) for r in a);group=defaultdict(lambda:[0,0]);
 for r in a:
  n=r['Name'].lower();k='FlashAttention' if 'flash_attn_ext' in n else 'Stream-K fixup' if 'flash_attn_stream_k_fixup' in n else 'Softmax' if 'soft_max' in n else 'GEMV' if 'mul_mat_vec' in n else 'GEMM (name)' if 'gemm' in n else 'Other';group[k][0]+=int(r['Total Time (ns)']);group[k][1]+=int(r['Instances'])
 for k,(ns,c) in group.items():ks.append(dict(condition=p.name.split('_cuda_gpu')[0],kernel=k,total_ms=ns/1e6,instances=c,share_pct=100*ns/total))
write('kernel_summary.csv',ks)
fig,ax=plt.subplots(figsize=(8,4.6));conds=['prefill_fa0','prefill_fa1','decode_fa0','decode_fa1'];bottom=[0]*4
for k in ['GEMM (name)','GEMV','Softmax','FlashAttention','Stream-K fixup','Other']:
 y=[sum(r['total_ms'] for r in ks if r['condition']==c and r['kernel']==k) for c in conds];ax.bar(conds,y,bottom=bottom,label=k);bottom=[a+b for a,b in zip(bottom,y)]
ax.set_ylabel('Summed kernel duration (ms)');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(F/'kernel_time.png',dpi=150);plt.close(fig)
pc=[];totals={}
for mode in ['off','on']:
 a=readcsv(R/'prefix_caching'/mode/'requests.csv');assert len(a)==80 and all(int(r['prompt_tokens'])==int(r['prefix_tokens'])+64 and int(r['completion_tokens'])==1 for r in a);totals[mode]=sum(float(r['e2e_ms']) for r in a)/1000
 for length in [512,2048,8192,16384]:
  for req in ['first','second']:
   g=[r for r in a if int(r['prefix_tokens'])==length and r['request']==req];assert len(g)==10;pc.append(dict(mode=mode,prefix=length,request=req,n=len(g),median_ttft_ms=st.median(float(r['ttft_ms']) for r in g),mean_ttft_ms=avg(float(r['ttft_ms']) for r in g),median_e2e_ms=st.median(float(r['e2e_ms']) for r in g)))
write('prefix_summary.csv',pc);write('prefix_e2e.csv',[dict(mode=k,e2e_sum_s=v) for k,v in totals.items()]);plot('prefix_ttft',[512,2048,8192,16384],[(f'{m.upper()} {q}',[r['median_ttft_ms'] for r in pc if r['mode']==m and r['request']==q]) for m in ['off','on'] for q in ['first','second']],'Median TTFT (ms)','Prefix tokens',True)
sp=[];base={};allrows=[]
for d in ['baseline','draft']:
 a=[json.loads(l) for l in (R/'speculative_decoding'/d/'requests.jsonl').read_text().splitlines()];assert len(a)==(15 if d=='baseline' else 45)
 for r in a:
  m=r['measurement'];t=r['response']['tokens'];key=(m['category'],m['rep']);assert m['predicted_n']==256
  if d=='baseline':base[key]=t
  b=base[key];allrows.append(dict(**m,returned_n=len(t),returned_tok_s=len(t)*1000/m['predicted_ms'],full_match=t==b,common_match=t[:min(len(t),len(b))]==b[:min(len(t),len(b))]))
write('speculative_requests.csv',allrows)
for k in [0,4,8,16]:
 for c in ['all','code','explanation','pattern']:
  a=[r for r in allrows if r['draft_max']==k and (c=='all' or r['category']==c)];n=sum(r['draft_n'] for r in a);acc=sum(r['draft_n_accepted'] for r in a);sp.append(dict(draft_max=k,category=c,n=len(a),median_reported_tok_s=st.median(r['tok_s'] for r in a),mean_returned_tok_s=avg(r['returned_tok_s'] for r in a),median_e2e_ms=st.median(r['e2e_ms'] for r in a),e2e_sum_s=sum(r['e2e_ms'] for r in a)/1000,draft_tokens=n,accepted_tokens=acc,acceptance_pct=100*acc/n if n else '',full_matches=sum(r['full_match'] for r in a),common_matches=sum(r['common_match'] for r in a),returned_tokens=sum(r['returned_n'] for r in a)))
write('speculative_summary.csv',sp);plot('speculative_throughput',[0,4,8,16],[(c,[r['mean_returned_tok_s'] for r in sp if r['category']==c]) for c in ['code','explanation','pattern']],'Mean returned tokens/s','Draft max (0 = baseline)');plot('speculative_acceptance',[4,8,16],[(c,[r['acceptance_pct'] for r in sp if r['category']==c and r['draft_max']]) for c in ['code','explanation','pattern']],'Acceptance (%)','Draft max')
