"""실측 Expert 할당 CSV를 검증하고 레이어별 부하 그래프를 생성한다."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def analyze(source, output):
    """입력별 집계와 ALL 집계를 대조하고 실제 측정값으로 분석한다."""
    counts = pd.read_csv(source / 'expert_counts.csv')
    summary = pd.read_csv(source / 'layer_summary.csv')
    keys = ['prompt', 'phase', 'layer']
    assert not counts.duplicated(keys + ['expert']).any()
    assert not summary.duplicated(keys).any()
    assert (counts['count'] >= 0).all()
    assert np.equal(counts['count'], counts['count'].astype(int)).all()
    for _, rows in counts.groupby(keys):
        assert sorted(rows.expert.tolist()) == list(range(32))
    g = counts.groupby(keys)['count']
    actual = g.agg(assignments='sum', min_count='min', max_count='max',
                   active_experts=lambda x: (x > 0).sum(), cv=lambda x: x.std(ddof=0)/x.mean(),
                   max_mean_ratio=lambda x: x.max()/x.mean())
    actual['tokens'] = actual.assignments / 8
    expected = summary.set_index(keys).sort_index()
    actual = actual.sort_index()
    assert actual.index.equals(expected.index)
    assert np.allclose(actual[expected.columns], expected, atol=1e-12, rtol=1e-12)
    assert np.allclose(counts.fraction, counts['count']/g.transform('sum'))
    # ALL 행은 이미 입력별 합계를 포함하므로 다시 합산하지 않는다.
    idx = ['phase', 'layer', 'expert']
    aggregated = counts[counts.prompt != 'ALL'].groupby(idx)['count'].sum().sort_index()
    all_counts = counts[counts.prompt == 'ALL'].set_index(idx)['count'].sort_index()
    assert aggregated.equals(all_counts)
    a = summary[summary.prompt == 'ALL']
    for phase in ('prefill', 'decode'):
        assert sorted(a[a.phase == phase].layer.tolist()) == list(range(24))
    output.mkdir(parents=True, exist_ok=True)
    # 서로 다른 토큰 수를 보정하기 위해 균등 부하(1/32) 대비 비율을 표시한다.
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), layout='constrained', sharey=True)
    for ax, phase in zip(axes, ('prefill', 'decode')):
        matrix = counts[(counts.prompt == 'ALL') & (counts.phase == phase)].pivot(index='layer', columns='expert', values='fraction')
        im = ax.imshow(matrix.to_numpy()*32, aspect='auto', vmin=0, vmax=4, cmap='viridis')
        ax.set(title=phase.capitalize(), xlabel='Expert ID', xticks=np.arange(0, 32, 4), yticks=np.arange(24))
    axes[0].set_ylabel('Layer ID (zero-based)')
    fig.colorbar(im, ax=axes, label='Load / uniform load (1 = uniform)')
    fig.suptitle('Granite MoE expert load distribution (6 prompts, BF16)')
    fig.savefig(output / 'expert_load_heatmap.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout='constrained', sharex=True)
    for phase in ('prefill', 'decode'):
        rows = a[a.phase == phase].sort_values('layer')
        axes[0].plot(rows.layer, rows.cv, marker='o', label=phase.capitalize())
        axes[1].plot(rows.layer, rows.max_mean_ratio, marker='o', label=phase.capitalize())
    axes[0].set(ylabel='Population CV', ylim=(0, None))
    axes[1].set(ylabel='Maximum / mean load', xlabel='Layer ID (zero-based)', ylim=(0, 4.2), xticks=np.arange(24))
    axes[1].axhline(1, linestyle='--', linewidth=1, label='Uniform load')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle('Layer-wise expert load imbalance')
    fig.savefig(output / 'layer_imbalance.png', dpi=180)
    plt.close(fig)
    x = counts[counts.prompt == 'ALL'].pivot(index=['layer', 'expert'], columns='phase', values='fraction')
    tv = (x.prefill - x.decode).abs().groupby('layer').sum()/2
    fig, ax = plt.subplots(figsize=(11, 3.8), layout='constrained')
    ax.bar(tv.index, tv.values)
    ax.set(title='Prefill vs decode: expert assignment distribution distance', xlabel='Layer ID (zero-based)', ylabel='Total variation distance', xticks=np.arange(24), ylim=(0, 1))
    ax.grid(axis='y', alpha=.25)
    fig.savefig(output / 'phase_distribution_distance.png', dpi=180)
    plt.close(fig)
    stats = {}
    for phase in ('prefill', 'decode'):
        r = a[a.phase == phase]
        stats[phase] = dict(assignments=int(r.assignments.sum()), mean_cv=float(r.cv.mean()), median_cv=float(r.cv.median()), min_cv=float(r.cv.min()), max_cv=float(r.cv.max()), peak_layers=r.loc[r.max_mean_ratio == 4, 'layer'].tolist(), unused_expert_slots=int((32-r.active_experts).sum()))
    stats.update(validated_summary_rows=len(summary), validated_count_rows=len(counts), mean_tv=float(tv.mean()), max_tv=float(tv.max()), max_tv_layer=int(tv.idxmax()))
    (output / 'routing_analysis.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results/routing'))
    parser.add_argument('--output', type=Path, default=Path('images'))
    args = parser.parse_args()
    analyze(args.source, args.output)
