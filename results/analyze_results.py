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
5. Writes results/output/summary.md and the recomputed tables as CSV.

Decision rule: a difference (model - reference) counts only if its 95% interval excludes 0.
Any model name found in the data files is included, so results for the gated variants (Method B) appear
automatically once their files are added in the same format (see results/data/gated/README.md).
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
    text = '\n\n'.join(parts) + '\n'
    (OUT / 'summary.md').write_text(text)
    print(text)
    print(f'Wrote {OUT / "summary.md"}')


if __name__ == '__main__':
    main()
