# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "matplotlib"]
# ///
"""Figures for the DreaMS gating results report.

Reads the committed result files of the 2026-12-16 round (results/data/gated/) and writes one PDF
per figure into results/figures/.

    uv run results/make_figures.py        # from the root of the project_info branch
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIGS = HERE / 'figures'

# Validated categorical slots 1-3 (dataviz reference palette, light mode).
C = {'released_ssl': '#257de0', 'clean_227k': '#f47230', 'gated_227k': '#00b894'}
LABEL = {'released_ssl': 'Original DreaMS', 'clean_227k': 'Ours, ungated', 'gated_227k': 'Ours, gated'}
SHORT = {'released_ssl': 'Original', 'clean_227k': 'Ungated', 'gated_227k': 'Gated'}
ORDER = ['released_ssl', 'clean_227k', 'gated_227k']
INK, INK2, GRID = '#191919', '#666666', '#d8d8d8'

PROPS = ['AtomicLogP', 'NumHAcceptors', 'NumHDonors', 'PolarSurfaceArea', 'NumRotatableBonds',
         'NumAromaticRings', 'NumAliphaticRings', 'FractionCSP3', 'QED', 'SyntheticAccessibility',
         'BertzComplexity']
PROP_MIN = np.array([-13.054800000000025, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2.7548875021634682])
PROP_MAX = np.array([26.849200000000053, 36, 20, 585.0300000000002, 68, 8, 22, 1, 1, 10, 3748.669248605835])
PROP_SCALE = PROP_MAX - PROP_MIN
NICE = {'AtomicLogP': 'logP', 'NumHAcceptors': 'H-bond acceptors', 'NumHDonors': 'H-bond donors',
        'PolarSurfaceArea': 'Polar surface area', 'NumRotatableBonds': 'Rotatable bonds',
        'NumAromaticRings': 'Aromatic rings', 'NumAliphaticRings': 'Aliphatic rings',
        'FractionCSP3': 'Fraction C sp3', 'QED': 'QED (drug-likeness)',
        'SyntheticAccessibility': 'Synthetic accessibility', 'BertzComplexity': 'Bertz complexity'}

mpl.rcParams.update({
    'figure.dpi': 150, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 8,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.labelcolor': INK, 'axes.titlesize': 9,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False, 'legend.fontsize': 8,
    'grid.color': GRID, 'grid.linewidth': 0.5, 'lines.solid_capstyle': 'round',
})


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f'{name}.pdf')
    plt.close(fig)
    print(f'  figures/{name}.pdf')


def grid_y(ax):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)


# ----------------------------------------------------------------------------------------------------
def fig_finetune_main(G):
    """Headline: Test 1b, mean normalized MAE per model, 3 seeds each."""
    per = pd.read_csv(G / 'test1b_finetune/finetune_metrics_per_run.csv')
    v = per[(per.metric == 'mean_norm_MAE')][['model', 'seed', 'value']]

    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    for i, m in enumerate(ORDER):
        s = v[v.model == m].sort_values('seed')
        y = np.full(len(s), i, dtype=float) + np.linspace(-0.1, 0.1, len(s))
        ax.scatter(s.value, y, s=16, color=C[m], zorder=3, clip_on=False)
        mean = s.value.mean()
        ax.plot([mean, mean], [i - 0.26, i + 0.26], color=C[m], lw=2, zorder=4, solid_capstyle='butt')
        ax.text(mean, i + 0.42, f'{mean:.5f}', ha='center', va='bottom', fontsize=8,
                color=INK, fontweight='bold')
    ax.axvline(v[v.model == 'released_ssl'].value.mean(), color=INK2, lw=0.6, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(3), [LABEL[m] for m in ORDER])
    ax.invert_yaxis()
    ax.set_xlabel('Mean normalized MAE after fine-tuning  (lower is better)')
    ax.set_title('Fine-tuning: gating makes the model worse')
    ax.set_axisbelow(True)
    ax.xaxis.grid(True)
    ax.set_ylim(2.7, -0.7)
    ax.text(0.995, 0.03, 'dots: one fine-tuning seed each · bar: mean of 3',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=7, color=INK2)
    save(fig, 'fig1_finetune_main')


def fig_dissociation(G):
    """The core finding: lower pre-training loss, worse downstream."""
    val = pd.read_csv(G / 'validation/val_loss.csv').set_index('model')['val_loss_w0.2']
    ft = pd.read_csv(G / 'test1b_finetune/finetune_metrics_summary.csv')
    ft = ft[ft.metric == 'mean_norm_MAE'].set_index('model')

    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for m in ORDER:
        x, y, e = val[m], ft.loc[m, 'mean'], ft.loc[m, 'std']
        ax.errorbar(x, y, yerr=e, fmt='o', ms=7, color=C[m], ecolor=C[m], elinewidth=1.2,
                    capsize=3, capthick=1.2, zorder=3)
        dy = 10 if m != 'gated_227k' else -16
        ha, dx = ('right', -9) if m == 'released_ssl' else ('center', 0)
        ax.annotate(LABEL[m], (x, y), textcoords='offset points', xytext=(dx, dy if dx == 0 else -3),
                    ha=ha, va='center' if dx else 'baseline', fontsize=8, color=INK, fontweight='bold')
    ax.annotate('', xy=(val['gated_227k'], ft.loc['gated_227k', 'mean']),
                xytext=(val['clean_227k'], ft.loc['clean_227k', 'mean']),
                arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.9,
                                shrinkA=9, shrinkB=9, connectionstyle='arc3,rad=0.25'))
    ax.text(0.5, 0.55, 'the effect of gating\nat equal steps', transform=ax.transAxes,
            ha='center', va='center', fontsize=7.5, color=INK2, style='italic')
    ax.set_xlabel('Held-out pre-training loss  (lower is better)')
    ax.set_ylabel('Mean normalized MAE after fine-tuning\n(lower is better)')
    ax.set_title('Better at its training objective, worse at the task')
    ax.grid(True)
    ax.set_axisbelow(True)
    save(fig, 'fig2_dissociation')


def fig_pretraining(G):
    """Held-out pre-training loss against optimizer steps, for both of our runs."""
    v = pd.read_csv(G / 'validation/val_loss.csv')
    runs = {'clean_227k': 'clean', 'gated_227k': 'gated'}
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    # Our two runs only; the released model is a separate run and is drawn as a lone point.
    for key, prefix in [('clean_227k', 'clean'), ('gated_227k', 'gated')]:
        s = v[v.model.str.startswith(prefix)].sort_values('global_step')
        ax.plot(s.global_step / 1000, s['val_loss_w0.2'], '-o', color=C[key], lw=2, ms=5, zorder=3)
        last = s.iloc[-1]
        ax.annotate(LABEL[key], (last.global_step / 1000, last['val_loss_w0.2']),
                    textcoords='offset points', xytext=(6, 0), ha='left', va='center',
                    fontsize=8, color=C[key], fontweight='bold')
    r = v[v.model == 'released_ssl'].iloc[0]
    ax.plot(r.global_step / 1000, r['val_loss_w0.2'], 'o', color=C['released_ssl'], ms=6, zorder=3)
    ax.annotate(LABEL['released_ssl'], (r.global_step / 1000, r['val_loss_w0.2']),
                textcoords='offset points', xytext=(8, 2), ha='left', fontsize=8,
                color=C['released_ssl'], fontweight='bold')
    eq = v[v.global_step == 227000]
    ax.axvline(227, color=INK2, lw=0.6, ls=(0, (4, 3)), zorder=1)
    ax.text(227, ax.get_ylim()[1], ' equal steps\n (the comparison)', va='top', ha='left',
            fontsize=7, color=INK2)
    ax.annotate(f'{eq["val_loss_w0.2"].max() - eq["val_loss_w0.2"].min():.3f} apart',
                (227, eq['val_loss_w0.2'].mean()), textcoords='offset points', xytext=(-6, 0),
                ha='right', va='center', fontsize=7, color=INK2)
    ax.set_xlim(40, 430)
    ax.set_xlabel('Optimizer steps (thousands)')
    ax.set_ylabel('Held-out pre-training loss  (lower is better)')
    ax.set_title('Pre-training: the gated model fits the objective better')
    ax.grid(True)
    ax.set_axisbelow(True)
    save(fig, 'fig3_pretraining_loss')


def fig_forest(G):
    """Every downstream metric as one relative effect of gating, with its 95% interval."""
    probe = pd.read_csv(G / 'paired_vs_clean_227k/probe_metrics.csv')
    probe = probe[(probe.model == 'gated_227k') & (probe.metric == 'mean_norm_MAE')].iloc[0]
    base_probe = pd.read_csv(G / 'paired_vs_clean_227k/probe_metrics.csv')
    base_probe = base_probe[(base_probe.model == 'clean_227k') &
                            (base_probe.metric == 'mean_norm_MAE')].iloc[0].value

    per = pd.read_csv(G / 'test1b_finetune/finetune_metrics_per_run.csv')
    w = per[per.metric == 'mean_norm_MAE'].pivot_table(index='seed', columns='model', values='value')
    d = (w['gated_227k'] - w['clean_227k']).to_numpy()
    t975_2 = 4.303
    ft_rel = 100 * d.mean() / w['clean_227k'].mean()
    ft_half = 100 * t975_2 * d.std(ddof=1) / np.sqrt(len(d)) / w['clean_227k'].mean()

    sim = pd.read_csv(G / 'paired_vs_clean_227k/similarity_metrics.csv')
    base = sim[sim.model == 'clean_227k'].set_index('metric')['value']
    sim = sim[sim.model == 'gated_227k'].set_index('metric')

    SIM_NICE = {'top1_same_mol': 'Top-1 is the same molecule', 'same_mol_auc': 'Same-molecule AUC',
                'top1_tanimoto': 'Top-1 neighbour Tanimoto',
                'top1_tanimoto_other_mol': 'Top-1 Tanimoto, other molecules',
                'spearman_random': 'Spearman, random pairs', 'spearman_stratified': 'Spearman, stratified pairs'}

    rows = [('Fine-tuning, mean norm. MAE', ft_rel, ft_rel - ft_half, ft_rel + ft_half, '1b'),
            ('Linear probe, mean norm. MAE',
             100 * probe['diff'] / base_probe, 100 * probe.diff_lo / base_probe,
             100 * probe.diff_hi / base_probe, '1a')]
    for k, nice in SIM_NICE.items():
        r = sim.loc[k]
        rows.append((nice, -100 * r['diff'] / base[k], -100 * r.diff_hi / base[k],
                     -100 * r.diff_lo / base[k], '2'))
    # Sign convention: positive = gating is worse, for every metric.

    lo_min = min(r[2] for r in rows)
    hi_max = max(r[3] for r in rows)
    label_x = hi_max + 0.35
    span = hi_max - lo_min

    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    for i, (name, v, lo, hi, test) in enumerate(rows):
        sig = not (lo <= 0 <= hi)
        col = INK if sig else INK2
        ax.plot([lo, hi], [i, i], color=col, lw=1.4 if sig else 1.0, solid_capstyle='round', zorder=3)
        ax.plot([v], [i], 'o', ms=5.5 if sig else 4.5, color=col, zorder=4)
        ax.text(label_x, i, 'worse' if sig else 'within noise', va='center', fontsize=7,
                color=col, fontweight='bold' if sig else 'normal')
    ax.axvline(0, color=INK, lw=0.8, zorder=2)
    ax.set_yticks(range(len(rows)), [f'{n}  ({t})' for n, _, _, _, t in rows])
    ax.invert_yaxis()
    ax.set_xlabel('Effect of gating, % of the ungated model  (right = gating is worse)')
    ax.set_title('Every downstream metric, gated − ungated at equal steps')
    ax.set_xlim(lo_min - 0.05 * span, label_x + 0.30 * span)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True)
    ax.text(0.995, -0.22, 'bars: 95% interval (bootstrap over molecules; t-interval over 3 seeds for 1b). '
                          'Filled = interval excludes 0.',
            transform=ax.transAxes, ha='right', va='top', fontsize=7, color=INK2)
    save(fig, 'fig4_effect_of_gating')


def fig_per_property(G):
    """Per-property R2 after fine-tuning: where gating loses."""
    s = pd.read_csv(G / 'test1b_finetune/finetune_metrics_summary.csv')
    r2 = s[(s.metric == 'R2') & s.property.isin(PROPS)]
    piv = r2.pivot(index='property', columns='model', values='mean')
    sd = r2.pivot(index='property', columns='model', values='std')
    piv = piv.loc[piv['clean_227k'].sort_values(ascending=True).index]
    sd = sd.loc[piv.index]

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    y = np.arange(len(piv))
    h = 0.26
    for k, m in enumerate(ORDER):
        ax.barh(y + (k - 1) * h, piv[m], height=h * 0.9, color=C[m], label=LABEL[m],
                xerr=sd[m], error_kw=dict(ecolor=INK2, elinewidth=0.7, capsize=1.5), zorder=3)
    ax.axvline(0, color=INK, lw=0.8, zorder=4)
    ax.set_yticks(y, [NICE[p] for p in piv.index])
    ax.set_xlabel('R² on the validation fold after fine-tuning  (higher is better)')
    ax.set_title('Per property: gating costs most on logP and aromatic rings')
    ax.legend(loc='lower right', ncols=1)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True)
    save(fig, 'fig5_per_property_r2')


def fig_curves(G):
    """Fine-tuning curves: mean normalized validation MAE per epoch, all 9 runs."""
    cols = [f'MAE {p}' for p in PROPS]

    def curves(m):
        out = []
        for run in sorted((G / 'test1b_finetune/runs').glob(f'{m}_seed*')):
            ep = pd.read_csv(run / 'training_log.csv').dropna(subset=['Val loss'])[['epoch'] + cols]
            out.append(((ep.epoch.to_numpy() + 1), (ep[cols].to_numpy() / PROP_SCALE).mean(axis=1)))
        return out

    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    for m in ORDER:
        cs = curves(m)
        for x, y in cs:
            ax.plot(x, y, color=C[m], lw=0.8, alpha=0.3, zorder=2)
        ax.plot(cs[0][0], np.mean([y for _, y in cs], axis=0), color=C[m], lw=2,
                label=LABEL[m], zorder=3)
    ax.set_xlabel('Fine-tuning epoch')
    ax.set_ylabel('Mean normalized validation MAE  (lower is better)')
    ax.set_title('All three overfit after about epoch 4; gated stays highest')
    ax.set_xlim(1, 20)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', ncols=3, columnspacing=1.2, handlelength=1.4,
              bbox_to_anchor=(0, 1.0))
    ax.text(0.995, 0.03, 'thick: mean of 3 seeds · thin: each seed · the reported score is epoch 20',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=7, color=INK2)
    save(fig, 'fig6_finetune_curves')


def fig_bins(G):
    """Does embedding cosine track molecular similarity? Mean cosine per Tanimoto bin."""
    b = pd.read_csv(G / 'test2_similarity/similarity_bins.csv')
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={'width_ratios': [1.25, 1]})
    for m in ORDER:
        s = b[b.model == m].sort_values('mean_tanimoto')
        ax.plot(s.mean_tanimoto, s.mean_cos, '-o', color=C[m], lw=1.6, ms=3.5,
                label=LABEL[m], zorder=3)
    ax.set_xlabel('Molecular similarity (Tanimoto)')
    ax.set_ylabel('Mean embedding cosine')
    ax.set_title('Cosine tracks structure')
    ax.set_xlim(0, 1.02)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', handlelength=1.4)

    base = b[b.model == 'clean_227k'].sort_values('mean_tanimoto').reset_index(drop=True)
    for m in ['released_ssl', 'gated_227k']:
        s = b[b.model == m].sort_values('mean_tanimoto').reset_index(drop=True)
        d = s.mean_cos - base.mean_cos
        ax2.plot(s.mean_tanimoto, d, '-o', color=C[m], lw=1.6, ms=3.5, zorder=3)
        ax2.annotate(SHORT[m], (s.mean_tanimoto.iloc[0], d.iloc[0]), textcoords='offset points',
                     xytext=(6, 7 if m == 'released_ssl' else -4), ha='left', va='center',
                     fontsize=8, color=C[m], fontweight='bold')
    ax2.axhline(0, color=C['clean_227k'], lw=1.6, zorder=2)
    ax2.annotate(SHORT['clean_227k'], (0.62, 0), textcoords='offset points', xytext=(0, -11),
                 ha='center', va='center', fontsize=8, color=C['clean_227k'], fontweight='bold')
    ax2.set_xlabel('Molecular similarity (Tanimoto)')
    ax2.set_ylabel('Cosine − ungated')
    ax2.set_title('Difference from our ungated model')
    ax2.set_xlim(0, 1.02)
    ax2.grid(True)
    ax2.set_axisbelow(True)
    save(fig, 'fig7_cosine_vs_tanimoto')


def fig_probe_vs_finetune(G):
    """Frozen embeddings vs fine-tuned, side by side: the two ways of scoring a backbone."""
    probe = pd.read_csv(G / 'test1a_probe/probe_metrics.csv')
    probe = probe[probe.metric == 'mean_norm_MAE'].set_index('model')
    ft = pd.read_csv(G / 'test1b_finetune/finetune_metrics_summary.csv')
    ft = ft[ft.metric == 'mean_norm_MAE'].set_index('model')

    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.4), sharey=False)
    for ax, (title, src) in zip(axes, [('1a  Frozen embeddings (linear probe)', 'probe'),
                                       ('1b  Fine-tuned (whole network)', 'ft')]):
        for i, m in enumerate(ORDER):
            if src == 'probe':
                v, lo, hi = probe.loc[m, 'value'], probe.loc[m, 'ci_lo'], probe.loc[m, 'ci_hi']
            else:
                v = ft.loc[m, 'mean']
                lo, hi = v - ft.loc[m, 'std'], v + ft.loc[m, 'std']
            ax.plot([lo, hi], [i, i], color=C[m], lw=1.3, solid_capstyle='round', zorder=3)
            ax.plot([v], [i], 'o', ms=5.5, color=C[m], zorder=4)
            ax.text(v, i - 0.34, f'{v:.4f}', ha='center', va='bottom', fontsize=7.5, color=INK)
        ax.set_yticks(range(3), [SHORT[m] for m in ORDER])
        ax.invert_yaxis()
        ax.set_ylim(2.6, -0.6)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel('Mean normalized MAE  (lower)')
        ax.set_axisbelow(True)
        ax.xaxis.grid(True)
    axes[0].text(0.0, 1.28, 'Frozen tests rank the three models the same way fine-tuning does',
                 transform=axes[0].transAxes, fontsize=9, fontweight='bold', color=INK)
    axes[0].text(0.0, -0.42, '1a bars: 95% bootstrap over molecules.   1b bars: ±1 sd over 3 seeds.',
                 transform=axes[0].transAxes, fontsize=7, color=INK2)
    save(fig, 'fig8_probe_vs_finetune')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(HERE / 'data'), help='path to results/data (default: next to this script)')
    a = ap.parse_args()
    G = Path(a.data).resolve() / 'gated'
    assert (G / 'validation/val_loss.csv').exists(), f'no gated results under {G}'
    print('Writing figures:')
    fig_finetune_main(G)
    fig_dissociation(G)
    fig_pretraining(G)
    fig_forest(G)
    fig_per_property(G)
    fig_curves(G)
    fig_bins(G)
    fig_probe_vs_finetune(G)


if __name__ == '__main__':
    main()
