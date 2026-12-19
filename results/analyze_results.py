# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas"]
# ///
"""Recompute the statistics described in ../results_analysis.md from the files in results/data/.

Run from the repository root (project_info branch):
    uv run results/analyze_results.py

What it does
1. Pre-training: summarizes the loss histories stored in the two checkpoints.
2. Test 1a (linear probe): recomputes every MAE / R2 and the molecule-level bootstrap 95% CIs from the saved
   probe predictions (test1a_probe/preds/*.npz), then checks them against test1a_probe/probe_metrics.csv,
   which the cluster produced.
3. Test 1b (fine-tuning): rebuilds the mean +- std over seeds and the paired differences from
   finetune_metrics_per_run.csv, adds a t-interval over seeds, and checks against finetune_metrics_summary.csv.
4. Test 2 (similarity): reads the cluster's bootstrap CIs (they need the 1024-d embeddings, which are not
   stored here) and applies the decision rule.
5. The 2026-12-16 round (results/data/gated/): the held-out pre-training loss of all six checkpoints, and
   Tests 1a, 1b and 2 for released_ssl, clean_227k (ours, ungated) and gated_227k, differenced both against
   the released model and - the effect of gating - against our own ungated model at the same 227,000 steps.
6. Writes results/output/summary.md and the recomputed tables as CSV.

Decision rule: a difference (model - reference) counts only if its 95% interval excludes 0.
Any model name found in the data files is included, so results for the gated model (gated_227k) appear
automatically once its files are added in the same format (see results/data/gated/README.md).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
OUT = HERE / 'output'

# The 11 properties, in the order of the DreaMS RegressionHead outputs, and the min-max ranges that
# dreams.utils.mols.MolPropertyCalculator(min_max_norm=True) uses. Copied here so this script needs only numpy/pandas.
PROPS = ['AtomicLogP', 'NumHAcceptors', 'NumHDonors', 'PolarSurfaceArea', 'NumRotatableBonds',
         'NumAromaticRings', 'NumAliphaticRings', 'FractionCSP3', 'QED', 'SyntheticAccessibility',
         'BertzComplexity']
PROP_MIN = np.array([-13.054800000000025, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2.7548875021634682])
PROP_MAX = np.array([26.849200000000053, 36, 20, 585.0300000000002, 68, 8, 22, 1, 1, 10, 3748.669248605835])
PROP_SCALE = PROP_MAX - PROP_MIN

# Metrics where lower is better (everything else: higher is better)
LOWER_IS_BETTER = {'MAE', 'mean_norm_MAE'}
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def verdict(diff, lo, hi, metric):
    """'better' / 'worse' / 'no difference' for (model - reference), by whether the 95% interval excludes 0."""
    if pd.isna(diff):
        return ''
    if lo <= 0 <= hi:
        return 'no difference'
    lower_better = metric in LOWER_IS_BETTER or metric.endswith('MAE')
    return 'better' if (diff < 0) == lower_better else 'worse'


def md_table(df, floatfmt='{:.4f}'):
    """A pandas DataFrame as a GitHub markdown table (no extra dependency)."""
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join([':---'] * len(cols)) + '|']
    for r in df.itertuples(index=False):   # itertuples keeps each column's own type (ints stay ints)
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else
                 ('' if pd.isna(v) else str(v)) for v in r]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


# ----------------------------------------------------------------------------------------------------------
# Shared statistics: the molecule-level bootstrap used on the cluster (cluster/eval/scripts/common.py)
# ----------------------------------------------------------------------------------------------------------
def prop_metrics(preds, y_norm, groups, n_boot=1000, seed=0, reference='released_ssl'):
    """MAE (real units), R2 and mean normalized MAE with a bootstrap over molecules.

    Each bootstrap replicate redraws molecules with replacement (all spectra of a drawn molecule come along),
    because spectra of the same molecule are not independent. Row 0 of the weight matrix is the point estimate.
    Differences are paired: the same replicate is applied to both models before subtracting.
    """
    uniq, g = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=n_boot).astype(np.float64)
    W = np.vstack([np.ones(len(uniq)), W])

    def per_group(x):
        out = np.zeros((len(uniq), x.shape[1]))
        np.add.at(out, g, x)
        return out

    cnt = per_group(np.ones((len(g), 1)))[:, 0]
    sy, sy2 = per_group(y_norm), per_group(y_norm ** 2)
    n_b = W @ cnt
    sst = W @ sy2 - (W @ sy) ** 2 / n_b[:, None]

    stats = {}
    for name, p in preds.items():
        res = p - y_norm
        mae_norm = (W @ per_group(np.abs(res))) / n_b[:, None]
        r2 = 1 - (W @ per_group(res ** 2)) / sst
        stats[name] = {'MAE': mae_norm * PROP_SCALE, 'R2': r2,
                       'mean_norm_MAE': mae_norm.mean(axis=1, keepdims=True)}

    rows = []
    for name, st in stats.items():
        for metric, arr in st.items():
            labels = PROPS if arr.shape[1] == len(PROPS) else ['all']
            for j, prop in enumerate(labels):
                v = arr[:, j]
                row = dict(model=name, property=prop, metric=metric, value=v[0],
                           ci_lo=np.percentile(v[1:], 2.5), ci_hi=np.percentile(v[1:], 97.5))
                if reference in stats and name != reference:
                    d = v - stats[reference][metric][:, j]
                    row.update(diff=d[0], diff_lo=np.percentile(d[1:], 2.5), diff_hi=np.percentile(d[1:], 97.5))
                rows.append(row)
    return pd.DataFrame(rows)


def check_against(recomputed, stored, keys, cols, label, tol=1e-9):
    """Compare recomputed numbers with the file the cluster wrote; return a one-line report."""
    m = recomputed.merge(stored, on=keys, suffixes=('', '_stored'))
    worst = max(np.nanmax(np.abs(m[c] - m[c + '_stored']).to_numpy(dtype=float)) for c in cols)
    ok = len(m) == len(stored) and worst < tol
    return f'{label}: {"OK" if ok else "MISMATCH"} ({len(m)}/{len(stored)} rows matched, max abs difference {worst:.2e})'


# ----------------------------------------------------------------------------------------------------------
def pretraining_section():
    val = pd.read_csv(DATA / 'pretraining/released_val_loss.csv')
    mine = pd.read_csv(DATA / 'pretraining/mine_train_loss_saved_checkpoints.csv')
    best = val.loc[val.loss.idxmin()]
    lines = ['## Pre-training', '',
             f'- Released model: validation loss logged every 500 steps up to step {int(val.step.max()):,}; '
             f'lowest {best.loss:.4f} at step {int(best.step):,}; final {val.loss.iloc[-1]:.4f}.',
             f'- Our run: training loss of the 5 saved checkpoints, from {mine.loss.iloc[0]:.4f} '
             f'(step {int(mine.step.iloc[0]):,}) to {mine.loss.iloc[-1]:.4f} (step {int(mine.step.iloc[-1]):,}).',
             '- The two are different losses (validation vs. training with dropout) and cannot be compared directly.', '',
             md_table(mine.rename(columns={'step': 'step (ours)', 'loss': 'training loss'}))]
    return '\n'.join(lines)


def test1a_section(n_boot):
    tables = DATA / 'evaluation/tables'
    spectra = pd.read_csv(tables / 'spectra.csv').set_index('row')
    mols = pd.read_csv(tables / 'mols.csv')
    y_mol = (mols[PROPS].to_numpy(dtype=np.float64) - PROP_MIN) / PROP_SCALE

    preds, rows_ref = {}, None
    for f in sorted((DATA / 'evaluation/test1a_probe/preds').glob('probe_preds_*.npz')):
        z = np.load(f)
        if rows_ref is None:
            rows_ref = z['rows']
        assert np.array_equal(rows_ref, z['rows']), f'{f.name}: different validation spectra'
        preds[f.stem.removeprefix('probe_preds_')] = z['pred']
    mol = spectra.loc[rows_ref, 'mol'].to_numpy()
    recomputed = prop_metrics(preds, y_mol[mol], mol, n_boot=n_boot, seed=0)
    recomputed.to_csv(OUT / 'test1a_probe_metrics_recomputed.csv', index=False)

    stored = pd.read_csv(DATA / 'evaluation/test1a_probe/probe_metrics.csv')
    check = check_against(recomputed, stored, ['model', 'property', 'metric'],
                          ['value', 'ci_lo', 'ci_hi'], 'Test 1a recomputed vs. cluster file') \
        if n_boot == 1000 else f'Test 1a: check skipped (n_boot={n_boot}; the cluster used 1000)'

    t = recomputed[recomputed.metric == 'mean_norm_MAE'].copy()
    t['verdict'] = [verdict(r.diff, r.diff_lo, r.diff_hi, r.metric) for r in t.itertuples()]
    t = t[['model', 'value', 'ci_lo', 'ci_hi', 'diff', 'diff_lo', 'diff_hi', 'verdict']]
    lines = ['## Test 1a: linear probe on frozen embeddings', '',
             f'{len(rows_ref):,} validation spectra of {len(np.unique(mol)):,} molecules. '
             'Metric: mean normalized MAE over 11 properties (lower is better). '
             'CIs: molecule-level bootstrap; diff = model - released_ssl, paired.', '',
             md_table(t), '', f'_{check}_']
    return '\n'.join(lines), recomputed


def test1b_section():
    per_run = pd.read_csv(DATA / 'evaluation/test1b_finetune/finetune_metrics_per_run.csv')
    g = per_run.groupby(['model', 'property', 'metric'])
    summary = g.agg(mean=('value', 'mean'), std=('value', 'std'), n_seeds=('seed', 'nunique'),
                    diff_mean=('diff', 'mean'), diff_std=('diff', 'std')).reset_index()
    stored = pd.read_csv(DATA / 'evaluation/test1b_finetune/finetune_metrics_summary.csv')
    check = check_against(summary, stored, ['model', 'property', 'metric'],
                          ['mean', 'std', 'diff_mean', 'diff_std'], 'Test 1b recomputed vs. cluster file')

    # 95% t-interval of the paired difference over seeds (each seed: both backbones fine-tuned with that seed)
    t = summary.n_seeds.map(lambda n: T_975.get(n - 1, 1.96))
    half = t * summary.diff_std / np.sqrt(summary.n_seeds)
    summary['diff_lo'], summary['diff_hi'] = summary.diff_mean - half, summary.diff_mean + half
    summary['verdict'] = [verdict(r.diff_mean, r.diff_lo, r.diff_hi, r.metric) for r in summary.itertuples()]
    summary.to_csv(OUT / 'test1b_finetune_summary_recomputed.csv', index=False)

    main = summary[summary.metric == 'mean_norm_MAE'][['model', 'n_seeds', 'mean', 'std', 'diff_mean',
                                                       'diff_lo', 'diff_hi', 'verdict']]
    props = summary[(summary.metric == 'MAE') & summary.diff_mean.notna()][
        ['model', 'property', 'mean', 'diff_mean', 'diff_lo', 'diff_hi', 'verdict']]
    lines = ['## Test 1b: fine-tuning (20 epochs, 3 seeds per backbone)', '',
             'Metric: mean normalized MAE on the validation fold (lower is better). '
             'diff = model - released_ssl, paired by seed; interval = 95% t-interval over seeds.', '',
             md_table(main), '', '### Per property (MAE in real units)', '', md_table(props), '', f'_{check}_']
    return '\n'.join(lines), summary


def test2_section():
    sim = pd.read_csv(DATA / 'evaluation/test2_similarity/similarity_metrics.csv')
    sim['verdict'] = [verdict(r.diff, r.diff_lo, r.diff_hi, r.metric) for r in sim.itertuples()]
    wide = sim.pivot(index='metric', columns='model', values='value')
    order = ['top1_same_mol', 'same_mol_auc', 'top1_tanimoto', 'top1_tanimoto_other_mol',
             'spearman_random', 'spearman_stratified']
    wide = wide.reindex([m for m in order if m in wide.index]).reset_index()
    diffs = sim[sim['diff'].notna()][['model', 'metric', 'diff', 'diff_lo', 'diff_hi', 'verdict']]
    lines = ['## Test 2: embedding similarity vs. molecular (Tanimoto) similarity', '',
             'All metrics: higher is better. CIs come from the cluster (bootstrap over molecules); '
             'they need the embeddings, which are not stored in this repository.', '',
             md_table(wide), '', '### Differences vs. released_ssl', '', md_table(diffs)]
    return '\n'.join(lines), sim


def trend_section(probe, sim):
    steps = {'released_ssl': 71_500, 'mine_227k': 227_000, 'mine_304k': 304_000,
             'mine_356k': 356_000, 'mine_372k': 372_000}
    p = probe[(probe.metric == 'mean_norm_MAE') & probe.model.isin(steps)].set_index('model')['value']
    s = sim[sim.model.isin(steps)].pivot(index='model', columns='metric', values='value')
    t = pd.DataFrame({'pre-training step': pd.Series(steps), 'probe mean norm MAE': p,
                      'top1_same_mol': s.get('top1_same_mol'), 'spearman_stratified': s.get('spearman_stratified'),
                      'same_mol_auc': s.get('same_mol_auc')}).dropna(subset=['probe mean norm MAE'])
    t = t.sort_values('pre-training step').reset_index(names='model')
    t['pre-training step'] = t['pre-training step'].map('{:,}'.format)
    return '\n'.join(['## Trend over our checkpoints', '', md_table(t)])


# ----------------------------------------------------------------------------------------------------------
# The 2026-12-16 round: released_ssl, clean_227k (ours, ungated) and gated_227k, at equal steps.
# Same validation spectra and molecule table as the December round (tables/*.csv are byte-identical),
# so the two rounds are directly comparable.
# ----------------------------------------------------------------------------------------------------------
GATED = DATA / 'gated'
GATED_REF = 'clean_227k'   # the ungated model at the same step: gated - clean is the effect of gating


def gated_pretraining_section():
    """Held-out pre-training loss of all six checkpoints (job 8367982): the fair pre-training score."""
    v = pd.read_csv(GATED / 'validation/val_loss.csv')
    t = v[['model', 'global_step', 'ffn_type', 'val_loss_w0.2', 'masked_peak_loss', 'spec1_accuracy']].copy()
    t.columns = ['model', 'step', 'FFN', 'val loss', 'masked-peak loss', 'masked-peak accuracy']
    t['step'] = t['step'].map('{:,}'.format)

    gate = v.set_index('model')['val_loss_w0.2']
    d_227 = gate['gated_227k'] - gate[GATED_REF]
    lines = ['## Gated round: pre-training score (held-out loss)', '',
             'One pass of every checkpoint over the same 235,175 held-out GeMS-A10 spectra, identical masks, '
             'retention-order weight 0.2. Lower is better. This replaces the checkpoints\' own training losses, '
             'which are not comparable (dropout on, data seen a different number of times).', '',
             md_table(t), '',
             f'- At equal steps (227,000) the gated model is {-d_227:.4f} lower ({-100 * d_227 / gate[GATED_REF]:.1f}%) '
             'than the ungated one: gating wins its own training objective.',
             '- No confidence interval: this is a single deterministic pass, not a resampled statistic.']
    return '\n'.join(lines)


def _gated_probe(n_boot, reference):
    """Recompute Test 1a for the gated round against `reference`."""
    tables = DATA / 'evaluation/tables'
    spectra = pd.read_csv(tables / 'spectra.csv').set_index('row')
    mols = pd.read_csv(tables / 'mols.csv')
    y_mol = (mols[PROPS].to_numpy(dtype=np.float64) - PROP_MIN) / PROP_SCALE

    preds, rows_ref = {}, None
    for f in sorted((GATED / 'test1a_probe/preds').glob('probe_preds_*.npz')):
        z = np.load(f)
        if rows_ref is None:
            rows_ref = z['rows']
        assert np.array_equal(rows_ref, z['rows']), f'{f.name}: different validation spectra'
        preds[f.stem.removeprefix('probe_preds_')] = z['pred']
    mol = spectra.loc[rows_ref, 'mol'].to_numpy()
    return prop_metrics(preds, y_mol[mol], mol, n_boot=n_boot, seed=0, reference=reference), rows_ref, mol


def gated_test1a_section(n_boot):
    """Test 1a for the gated round, differenced against the released model and against our ungated model."""
    vs_real, rows_ref, mol = _gated_probe(n_boot, 'released_ssl')
    vs_clean, _, _ = _gated_probe(n_boot, GATED_REF)
    vs_real.to_csv(OUT / 'gated_test1a_probe_vs_released_recomputed.csv', index=False)
    vs_clean.to_csv(OUT / 'gated_test1a_probe_vs_clean_recomputed.csv', index=False)

    if n_boot == 1000:
        checks = [check_against(vs_real, pd.read_csv(GATED / 'test1a_probe/probe_metrics.csv'),
                                ['model', 'property', 'metric'], ['value', 'ci_lo', 'ci_hi'],
                                'Test 1a vs. released_ssl: recomputed vs. cluster file'),
                  check_against(vs_clean, pd.read_csv(GATED / 'paired_vs_clean_227k/probe_metrics.csv'),
                                ['model', 'property', 'metric'], ['value', 'ci_lo', 'ci_hi'],
                                'Test 1a vs. clean_227k: recomputed vs. cluster file')]
    else:
        checks = [f'Test 1a: checks skipped (n_boot={n_boot}; the cluster used 1000)']

    def main_rows(df, label):
        t = df[df.metric == 'mean_norm_MAE'].copy()
        t['verdict'] = [verdict(r.diff, r.diff_lo, r.diff_hi, r.metric) for r in t.itertuples()]
        t.insert(1, 'difference vs.', label)
        return t[['model', 'difference vs.', 'value', 'ci_lo', 'ci_hi', 'diff', 'diff_lo', 'diff_hi', 'verdict']]

    t = pd.concat([main_rows(vs_real, 'released_ssl'),
                   main_rows(vs_clean[vs_clean.model == 'gated_227k'], GATED_REF)], ignore_index=True)
    lines = ['## Gated round, Test 1a: linear probe on frozen embeddings', '',
             f'{len(rows_ref):,} validation spectra of {len(np.unique(mol)):,} molecules; mean normalized MAE over '
             '11 properties (lower is better). Molecule-level bootstrap; every difference is paired.', '',
             md_table(t), '', '\n'.join(f'_{c}_' for c in checks)]
    return '\n'.join(lines), vs_real, vs_clean


def gated_test1b_section():
    """Test 1b for the gated round: vs. the released model (as stored) and gated - clean, paired by seed."""
    per_run = pd.read_csv(GATED / 'test1b_finetune/finetune_metrics_per_run.csv')
    g = per_run.groupby(['model', 'property', 'metric'])
    summary = g.agg(mean=('value', 'mean'), std=('value', 'std'), n_seeds=('seed', 'nunique'),
                    diff_mean=('diff', 'mean'), diff_std=('diff', 'std')).reset_index()
    check = check_against(summary, pd.read_csv(GATED / 'test1b_finetune/finetune_metrics_summary.csv'),
                          ['model', 'property', 'metric'], ['mean', 'std', 'diff_mean', 'diff_std'],
                          'Test 1b recomputed vs. cluster file')

    def t_interval(frame, mean_col, std_col, n_col):
        t = frame[n_col].map(lambda n: T_975.get(int(n) - 1, 1.96))
        half = t * frame[std_col] / np.sqrt(frame[n_col])
        return frame[mean_col] - half, frame[mean_col] + half

    summary['diff_lo'], summary['diff_hi'] = t_interval(summary, 'diff_mean', 'diff_std', 'n_seeds')
    summary['verdict'] = [verdict(r.diff_mean, r.diff_lo, r.diff_hi, r.metric) for r in summary.itertuples()]
    summary.to_csv(OUT / 'gated_test1b_finetune_summary_recomputed.csv', index=False)

    # The effect of gating: per seed, gated_227k - clean_227k, then a t-interval over the 3 paired differences.
    wide = per_run.pivot_table(index=['property', 'metric', 'seed'], columns='model', values='value').reset_index()
    wide['d'] = wide['gated_227k'] - wide[GATED_REF]
    gat = wide.groupby(['property', 'metric']).agg(diff_mean=('d', 'mean'), diff_std=('d', 'std'),
                                                   n_seeds=('seed', 'nunique')).reset_index()
    gat['diff_lo'], gat['diff_hi'] = t_interval(gat, 'diff_mean', 'diff_std', 'n_seeds')
    gat['verdict'] = [verdict(r.diff_mean, r.diff_lo, r.diff_hi, r.metric) for r in gat.itertuples()]
    gat.to_csv(OUT / 'gated_test1b_effect_of_gating.csv', index=False)

    main = summary[summary.metric == 'mean_norm_MAE'][['model', 'n_seeds', 'mean', 'std', 'diff_mean',
                                                       'diff_lo', 'diff_hi', 'verdict']]
    gmain = gat[gat.metric == 'mean_norm_MAE'][['diff_mean', 'diff_std', 'diff_lo', 'diff_hi', 'verdict']]
    seeds = wide[wide.metric == 'mean_norm_MAE'][['seed', GATED_REF, 'gated_227k', 'd']].sort_values('seed')
    props = gat[(gat.metric == 'MAE')][['property', 'diff_mean', 'diff_lo', 'diff_hi', 'verdict']]
    lines = ['## Gated round, Test 1b: fine-tuning (20 epochs, 3 seeds per backbone)', '',
             'Mean normalized MAE on the validation fold (lower is better). '
             'diff = model - released_ssl, paired by seed; 95% t-interval over the 3 seeds.', '',
             md_table(main), '',
             f'### The effect of gating: gated_227k - {GATED_REF}, paired by seed', '',
             md_table(gmain), '', 'Per seed:', '', md_table(seeds, floatfmt='{:.5f}'), '',
             '### Per property (MAE in real units), gating effect', '', md_table(props), '', f'_{check}_']
    return '\n'.join(lines), summary, gat


def gated_test2_section():
    """Test 2 for the gated round: the cluster's two runs (vs. released, and paired vs. our ungated model)."""
    real = pd.read_csv(GATED / 'test2_similarity/similarity_metrics.csv')
    clean = pd.read_csv(GATED / 'paired_vs_clean_227k/similarity_metrics.csv')
    for df in (real, clean):
        df['verdict'] = [verdict(r.diff, r.diff_lo, r.diff_hi, r.metric) for r in df.itertuples()]

    order = ['top1_same_mol', 'same_mol_auc', 'top1_tanimoto', 'top1_tanimoto_other_mol',
             'spearman_random', 'spearman_stratified']
    wide = real.pivot(index='metric', columns='model', values='value')
    wide = wide.reindex([m for m in order if m in wide.index]).reset_index()

    gat = clean[clean.model == 'gated_227k'][['metric', 'diff', 'diff_lo', 'diff_hi', 'verdict']]
    gat = gat.set_index('metric').reindex([m for m in order if m in gat.metric.values]).reset_index()
    n_worse = int((gat['diff'] < 0).sum())
    n_sig = int((gat.verdict == 'worse').sum())
    lines = ['## Gated round, Test 2: embedding similarity vs. molecular (Tanimoto) similarity', '',
             'All metrics: higher is better. Bootstrap CIs come from the cluster (they need the 1024-d '
             'embeddings, which are not stored here).', '',
             md_table(wide), '',
             f'### The effect of gating: gated_227k - {GATED_REF}, paired bootstrap (job 8372298)', '',
             md_table(gat), '',
             f'Gating is lower on {n_worse} of these {len(gat)} similarity metrics and clears the noise on '
             f'{n_sig}. Counting the linear probe of Test 1a as well, it is lower on {n_worse + 1} of '
             f'{len(gat) + 1}. With that many metrics and no multiple-comparison correction, read this as one '
             'consistent direction rather than as independent findings.', '',
             '### Differences vs. released_ssl', '',
             md_table(real[real['diff'].notna()][['model', 'metric', 'diff', 'diff_lo', 'diff_hi', 'verdict']])]
    return '\n'.join(lines), real, clean


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n_boot', type=int, default=1000, help='bootstrap replicates for Test 1a (cluster: 1000)')
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    parts = ['# Results summary (generated by results/analyze_results.py; do not edit by hand)']
    parts.append(pretraining_section())
    t1a, probe = test1a_section(args.n_boot)
    t1b, _ = test1b_section()
    t2, sim = test2_section()
    parts += [t1a, t1b, t2, trend_section(probe, sim)]

    if GATED.is_dir() and (GATED / 'validation/val_loss.csv').exists():
        parts.append('# The 2026-12-16 round: the effect of gating at equal steps')
        parts.append(gated_pretraining_section())
        g1a, _, _ = gated_test1a_section(args.n_boot)
        g1b, _, _ = gated_test1b_section()
        g2, _, _ = gated_test2_section()
        parts += [g1a, g1b, g2]
    text = '\n\n'.join(parts) + '\n'
    (OUT / 'summary.md').write_text(text)
    print(text)
    print(f'Wrote {OUT / "summary.md"}')


if __name__ == '__main__':
    main()
