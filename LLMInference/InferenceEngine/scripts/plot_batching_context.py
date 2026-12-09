"""Generate figures from recorded benchmark summaries, not raw samples."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).resolve().parents[1] / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':14,'axes.labelsize':11,'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.22,'grid.linestyle':'--','axes.axisbelow':True,'legend.frameon':False,'savefig.dpi':180})
C=['1','2','4','8','16','32']; L=['2K','4K','8K','16K','32K']
BLUE='#275D91'; TEAL='#168275'; ORANGE='#BE6A32'; GRAY='#8793A1'

def base(title,xlabel,ylabel,labels):
    fig,ax=plt.subplots(figsize=(8.3,4.2),layout='constrained')
    ax.set_title(title,loc='left',fontweight='bold',pad=13)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    x=np.arange(len(labels)); ax.set_xticks(x,labels)
    return fig,ax,x

def save(fig,name):
    fig.savefig(OUT/name,bbox_inches='tight',facecolor='white'); plt.close(fig)

def line(title,xlabel,ylabel,labels,series,name,ylim=None,fmt=None):
    fig,ax,x=base(title,xlabel,ylabel,labels)
    for label,values,color,style in series:
        ax.plot(x,values,marker='o',lw=2.2,ms=6,label=label,color=color,linestyle=style)
    if len(series)>1: ax.legend(loc='best')
    if ylim: ax.set_ylim(*ylim)
    if fmt: ax.yaxis.set_major_formatter(FuncFormatter(fmt))
    ax.margins(x=.075)
    save(fig,name)

def bars(title,xlabel,ylabel,labels,values,name,fmt='{:,.0f}',top=None):
    fig,ax,x=base(title,xlabel,ylabel,labels)
    b=ax.bar(x,values,width=.56,color=BLUE)
    ax.bar_label(b,labels=[fmt.format(v) for v in values],padding=4,fontsize=10)
    ax.set_ylim(0,top or max(values)*1.18); ax.grid(axis='x',visible=False)
    save(fig,name)

bars('Output throughput by concurrency','Client concurrency limit','Output tokens / s',C,[93.74,164.50,279.59,512.81,779.20,1013.44],'concurrency_throughput.png','{:,.2f}')
line('First-token latency by concurrency','Client concurrency limit','TTFT (ms)',C,[('Mean',[80.98,125.55,165.76,198.77,343.87,612.77],BLUE,'-'),('P95',[85.68,167.82,255.54,369.81,729.98,2024.92],ORANGE,'--')],'concurrency_ttft.png',(0,2200))
line('Decode latency by concurrency','Client concurrency limit','TPOT (ms)',C,[('Mean',[10.11,11.26,13.11,14.14,17.93,26.81],BLUE,'-'),('P95',[10.90,12.16,16.28,15.70,20.01,30.16],ORANGE,'--')],'concurrency_tpot.png',(0,34))
line('Observed peak request states','Client concurrency limit','Requests',C,[('Running',[1,2,4,8,16,32],BLUE,'-'),('Waiting',[0,0,0,4,13,28],ORANGE,'--')],'concurrency_request_states.png',(0,35))
line('KV block allocation by concurrency','Client concurrency limit','KV blocks',C,[('Theoretical upper bound',[72,144,288,576,1152,2304],GRAY,'-'),('Inferred observed peak',[72,144,288,576,1152,2285],TEAL,'--')],'concurrency_kv_blocks.png',(0,2500))
line('First-token latency by context budget','Context budget (tokens)','TTFT (ms)',L,[('Mean',[149.84,319.42,710.24,1723.06,4668.14],BLUE,'-'),('P95',[157.07,333.52,719.89,1746.57,4739.97],ORANGE,'--')],'context_ttft.png',(0,5200))
line('Decode latency by context budget','Context budget (tokens)','TPOT (ms)',L,[('Mean',[10.31,10.16,10.02,10.11,11.06],BLUE,'-'),('P95',[10.90,10.50,10.35,10.22,11.18],ORANGE,'--')],'context_tpot.png',(0,13))
bars('Output throughput by context budget','Context budget (tokens)','Output tokens / s',L,[87.74,79.48,64.54,42.56,21.08],'context_throughput.png','{:.2f}')
bars('Observed KV cache pool utilization','Context budget (tokens)','Pool utilization (%)',L,[1.333,2.665,5.331,10.661,21.322],'context_kv_usage.png','{:.3f}%',25)
fig,ax,x=base('KV allocation grows; total GPU VRAM stays nearly flat','Context budget (tokens)','Memory (MiB)',L)
ax.plot(x,[10865,10827,10825,10857,10823],marker='o',color=BLUE,lw=2.2,label='Total GPU VRAM (sampled max)')
ax.plot(x,[56,112,224,448,896],marker='s',color=TEAL,lw=2.2,label='Active KV blocks (inferred MiB)')
ax.axhline(12288,color=GRAY,linestyle=':',label='GPU capacity (12 GiB)')
ax.set_ylim(0,13100); ax.legend(loc='center right'); ax.margins(x=.075)
ax.annotate('10,817–10,865 MiB across all samples',xy=(2,10825),xytext=(.3,9500),arrowprops={'arrowstyle':'-','color':GRAY},fontsize=10)
ax.annotate('56 → 896 MiB',xy=(4,896),xytext=(2.5,2250),arrowprops={'arrowstyle':'-','color':TEAL},fontsize=10,color=TEAL)
save(fig,'context_vram_vs_kv.png')
fig,ax=plt.subplots(figsize=(7.1,4.0),layout='constrained')
ax.set_title('Needle retrieval accuracy (75/75 exact matches)',loc='left',fontweight='bold',pad=12)
a=np.ones((5,3))*100
im=ax.imshow(a,cmap='Greens',vmin=0,vmax=100,aspect='auto')
ax.set_xticks(range(3),['10%','50%','90%']); ax.set_yticks(range(5),L)
ax.set_xlabel('Needle position in filler tokens'); ax.set_ylabel('Context budget (tokens)')
ax.grid(False)
for i in range(5):
    for j in range(3): ax.text(j,i,'100%  (5/5)',ha='center',va='center',color='white',fontweight='bold')
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5,3,1),minor=True); ax.set_yticks(np.arange(-.5,5,1),minor=True); ax.grid(which='minor',color='white',linewidth=2,linestyle='-'); ax.tick_params(which='minor',bottom=False,left=False)
fig.colorbar(im,ax=ax,label='Exact match (%)',shrink=.85)
save(fig,'needle_accuracy.png')
line('Needle retrieval latency by position','Context budget (tokens)','TTFT (ms)',L,[('10%',[184.34,371.48,902.18,2503.88,7721.94],BLUE,'-'),('50%',[156.13,369.32,910.13,2515.85,7663.34],TEAL,'--'),('90%',[154.36,363.07,903.03,2508.85,7614.16],ORANGE,':')],'needle_ttft.png',(0,8300))
line('TTFT across two distinct workloads','Context budget (tokens)','Mean TTFT (ms)',L,[('Random-token benchmark',[149.84,319.42,710.24,1723.06,4668.14],BLUE,'-'),('Needle test',[164.94,367.96,905.11,2509.53,7666.48],TEAL,'--')],'context_workload_ttft.png',(0,8300))
