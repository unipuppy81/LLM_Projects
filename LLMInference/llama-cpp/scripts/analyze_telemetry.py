#!/usr/bin/env python3
"""Summarize the verified 200 W llama-bench runs; no timestamp integration."""
import csv
import re
import statistics as st
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'results' / 'telemetry'
CASES = ['f16_pp512', 'bf16_pp512', 'f16_tg128', 'bf16_tg128']

def analyze(case):
    with (RAW / f'{case}_gpu.csv').open(newline='') as f:
        data = [{k.strip(): v.strip() for k,v in row.items()} for row in csv.DictReader(f)]
    assert len(data) >= 20
    timestamps = [datetime.strptime(r['timestamp'], '%Y/%m/%d %H:%M:%S.%f') for r in data]
    intervals = [(b-a).total_seconds() for a,b in zip(timestamps,timestamps[1:])]
    backwards = [dt for dt in intervals if dt < 0]
    rows = [{k: float(v) for k,v in r.items() if k != 'timestamp'} for r in data]
    limits = {r['power.limit [W]'] for r in rows}
    if limits != {200.0}:
        raise ValueError(f'{case}: non-200 W or missing power limit: {limits}')
    mem, util, power = 'memory.used [MiB]', 'utilization.gpu [%]', 'power.draw [W]'
    idle = st.median(r[mem] for r in rows[:20])
    active = [r for r in rows if r[mem] >= idle+2500 and r[util] >= 80]
    if not active:
        raise ValueError(f'{case}: no active samples')
    log = (RAW / f'{case}_bench.log').read_text()
    phase = case.split('_')[1]
    m = re.search(r'\|\s*'+phase+r'\s*\|\s*([\d.]+)\s*±\s*([\d.]+)',log)
    if not m:
        raise ValueError(f'{case}: missing benchmark result')
    speed, sd = map(float,m.groups())
    avg = lambda key: st.mean(r[key] for r in active)
    peak = max(r[mem] for r in rows)
    return dict(case=case, samples=len(rows), active_samples=len(active), power_limit_w=200.0,
        tok_s=speed, stddev_tok_s=sd, cv_pct=100*sd/speed, idle_mib=idle, peak_mib=peak,
        delta_mib=peak-idle, active_mean_w=avg(power), peak_w=max(r[power] for r in rows),
        active_mean_util_pct=avg(util), active_mean_sm_mhz=avg('clocks.current.sm [MHz]'),
        active_mean_mem_mhz=avg('clocks.current.memory [MHz]'), max_temp_c=max(r['temperature.gpu'] for r in rows),
        estimated_tok_per_j=speed/avg(power), median_sample_interval_s=st.median(intervals),
        backward_count=len(backwards), worst_backward_s=min(backwards,default=0.0))

def main():
    results = [analyze(c) for c in CASES]
    out = ROOT / 'results' / 'summary_200w.csv'
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    for r in results:
        print(r)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    folder=ROOT/'results'/'figures'; folder.mkdir(exist_ok=True)
    labels=['FP16','BF16']
    for phase, pair in [('prefill',results[:2]),('decode',results[2:])]:
        fig, ax=plt.subplots(figsize=(6.8,3.8),layout='constrained')
        bars=ax.bar(labels,[r['tok_s'] for r in pair], yerr=[r['stddev_tok_s'] for r in pair],capsize=5)
        ax.set_title(f'{phase.capitalize()} throughput | 200 W limit')
        ax.set_ylabel('Tokens/s'); ax.set_ylim(0,max(r['tok_s']+r['stddev_tok_s'] for r in pair)*1.21)
        ax.bar_label(bars,fmt='%.2f',padding=16);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        fig.savefig(folder/f'{phase}_throughput.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4),layout='constrained')
    bars=ax.bar(['FP16 PP','BF16 PP','FP16 TG','BF16 TG'],[r['delta_mib'] for r in results]);ax.bar_label(bars,fmt='%.0f',padding=4)
    ax.set_title('Peak VRAM above idle | 200 W limit');ax.set_ylabel('MiB');ax.set_ylim(0,4200);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.savefig(folder/'vram_delta.png',dpi=160);plt.close(fig)
    # Sample index preserves collection order even if timestamps regress.
    for case in CASES:
        with (RAW / f'{case}_gpu.csv').open(newline='') as f:
            rows=[{k.strip():v.strip() for k,v in row.items()} for row in csv.DictReader(f)]
        fig,ax=plt.subplots(figsize=(7.5,3.5),layout='constrained')
        ax.plot([float(r['power.draw [W]']) for r in rows],label='Power draw')
        ax.axhline(200,linestyle='--',label='Power limit');ax.set_title(f'{case} | GPU power in collection order');ax.set_xlabel('Sample index (not elapsed time)');ax.set_ylabel('W');ax.legend();ax.grid(alpha=.2)
        fig.savefig(folder/f'{case}_power.png',dpi=160);plt.close(fig)

if __name__ == '__main__':
    main()
