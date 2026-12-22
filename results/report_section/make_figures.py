# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "matplotlib"]
# ///
"""Figures of the written results section (Proposed Method B).

Reads the result files in ../data/gated/ and writes one PDF per figure into figures/. These are the three
figures of the submitted section; results/make_figures.py draws the eight figures of results_analysis.md.

    uv run results/report_section/make_figures.py
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data' / 'gated'
FIGS = HERE / 'figures'

C = {'released_ssl': '#257de0', 'clean_227k': '#f47230', 'gated_227k': '#00b894'}
ORDER = ['released_ssl', 'clean_227k', 'gated_227k']
LABEL = {'released_ssl': 'Original DreaMS', 'clean_227k': 'Ours, ungated', 'gated_227k': 'Ours, gated'}
INK, INK2, GRID = '#191919', '#666666', '#d8d8d8'

mpl.rcParams.update({
    'figure.dpi': 150, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 8,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.labelcolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'grid.color': GRID, 'grid.linewidth': 0.5, 'lines.solid_capstyle': 'round',
})


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f'{name}.pdf')
    plt.close(fig)
    print(f'  figures/{name}.pdf')


def fig_pretraining():
    """Held-out pre-training loss against training steps: our two runs as lines, the original as a point."""
    v = pd.read_csv(DATA / 'validation' / 'val_loss.csv')
    loss = 'val_loss_w0.2'
    fig, ax = plt.subplots(figsize=(4.8, 2.9))

    # label position per run: (offset in points, horizontal, vertical alignment)
    place = {'clean_227k': ((7, 0), 'left', 'center'), 'gated_227k': ((0, -8), 'center', 'top')}
    for key, prefix in [('clean_227k', 'clean'), ('gated_227k', 'gated')]:
        s = v[v.model.str.startswith(prefix)].sort_values('global_step')
        ax.plot(s.global_step / 1000, s[loss], '-o', color=C[key], lw=2, ms=5, zorder=3)
        last = s.iloc[-1]
        xy, ha, va = place[key]
        ax.annotate(LABEL[key], (last.global_step / 1000, last[loss]), textcoords='offset points',
                    xytext=xy, ha=ha, va=va, fontsize=8, color=C[key], fontweight='bold')

    r = v[v.model == 'released_ssl'].iloc[0]
    ax.plot(r.global_step / 1000, r[loss], 'o', color=C['released_ssl'], ms=6, zorder=3)
    ax.annotate(LABEL['released_ssl'], (r.global_step / 1000, r[loss]), textcoords='offset points',
                xytext=(8, 0), ha='left', va='center', fontsize=8, color=C['released_ssl'], fontweight='bold')

    eq = v[v.global_step == 227000]
    ax.axvline(227, color=INK2, lw=0.6, ls=(0, (4, 3)), zorder=1)
    ax.set_ylim(2.35, 2.62)
    ax.text(227, 2.62, ' 227,000 steps\n (models compared here)', va='top', ha='left', fontsize=7, color=INK2)
    ax.annotate(f'{eq[loss].max() - eq[loss].min():.3f} apart', (227, eq[loss].mean()),
                textcoords='offset points', xytext=(-7, 0), ha='right', va='center', fontsize=7, color=INK2)

    ax.set_xlim(40, 430)
    ax.set_xlabel('Training steps (thousands)')
    ax.set_ylabel('Held-out pre-training loss  (lower is better)')
    ax.grid(True)
    ax.set_axisbelow(True)
    save(fig, 'fig_pretraining_loss')


def fig_finetune():
    """Mean normalized MAE after fine-tuning: one dot per seed, a bar at each model's mean of 3 seeds."""
    per = pd.read_csv(DATA / 'test1b_finetune' / 'finetune_metrics_per_run.csv')
    v = per[per.metric == 'mean_norm_MAE'][['model', 'seed', 'value']]
    fig, ax = plt.subplots(figsize=(4.8, 2.5))
    for i, m in enumerate(ORDER):
        s = v[v.model == m].sort_values('seed')
        y = np.full(len(s), i, dtype=float) + np.linspace(-0.1, 0.1, len(s))
        ax.scatter(s.value, y, s=18, color=C[m], zorder=3, clip_on=False)
        mean = s.value.mean()
        ax.plot([mean, mean], [i - 0.26, i + 0.26], color=C[m], lw=2, zorder=4, solid_capstyle='butt')
        ax.text(mean, i - 0.34, f'{mean:.4f}', ha='center', va='bottom', fontsize=8, color=INK,
                fontweight='bold', zorder=5, bbox=dict(facecolor='white', edgecolor='none', pad=1.2))
    ax.axvline(v[v.model == 'released_ssl'].value.mean(), color=INK2, lw=0.6, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(3), [LABEL[m] for m in ORDER])
    for tick, m in zip(ax.get_yticklabels(), ORDER):
        tick.set_color(C[m])
        tick.set_fontweight('bold')
    ax.set_ylim(2.6, -0.8)
    ax.set_xlabel('Mean normalized MAE after fine-tuning  (lower is better)')
    ax.set_axisbelow(True)
    ax.xaxis.grid(True)
    save(fig, 'fig_finetune')


# Range of each of the 11 properties (max - min), the constants DreaMS scales them by, in log-file column order
PROPS = ['AtomicLogP', 'NumHAcceptors', 'NumHDonors', 'PolarSurfaceArea', 'NumRotatableBonds',
         'NumAromaticRings', 'NumAliphaticRings', 'FractionCSP3', 'QED', 'SyntheticAccessibility',
         'BertzComplexity']
PROP_MIN = np.array([-13.054800000000025, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2.7548875021634682])
PROP_MAX = np.array([26.849200000000053, 36, 20, 585.0300000000002, 68, 8, 22, 1, 1, 10, 3748.669248605835])


def fig_finetune_curves():
    """Validation error through fine-tuning: faint lines are single runs, bold lines the mean of 3 seeds."""
    cols = [f'MAE {p}' for p in PROPS]
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    for m in ORDER:
        runs = []
        for d in sorted((DATA / 'test1b_finetune' / 'runs').glob(f'{m}_seed*')):
            ep = pd.read_csv(d / 'training_log.csv').dropna(subset=['Val loss'])
            y = (ep[cols].to_numpy() / (PROP_MAX - PROP_MIN)).mean(axis=1)
            runs.append(y)
            ax.plot(ep.epoch + 1, y, color=C[m], lw=0.8, alpha=0.3, zorder=2)
        mean = np.mean(runs, axis=0)
        x = np.arange(1, len(mean) + 1)
        ax.plot(x, mean, color=C[m], lw=2, zorder=3, label=LABEL[m])
        best = int(mean.argmin())
        ax.plot(x[best], mean[best], 'o', ms=6, mfc='white', mec=C[m], mew=1.6, zorder=4)
    ax.set_xticks(range(2, 21, 2))
    ax.set_xlim(0.5, 20.5)
    ax.set_xlabel('Fine-tuning epoch')
    ax.set_ylabel('Mean normalized MAE, validation\n(lower is better)')
    ax.legend(loc='upper center', ncol=3, frameon=False, fontsize=8, handlelength=1.6, columnspacing=1.4,
              bbox_to_anchor=(0.5, 1.13))
    ax.grid(True)
    ax.set_axisbelow(True)
    save(fig, 'fig_finetune_curves')


if __name__ == '__main__':
    fig_pretraining()
    fig_finetune()
    fig_finetune_curves()
