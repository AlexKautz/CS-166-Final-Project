"""Test 1b metrics: collect preds_val.npz of every fine-tune run and score it like the linear probe.

Expects <runs_dir>/<model>_seed<seed>/preds_val.npz. Writes finetune_metrics_per_run.csv (each run, with a
molecule bootstrap and a paired diff vs. the reference model trained with the same seed) and
finetune_metrics_summary.csv (mean +- std over seeds; the diff is the mean of the per-seed paired diffs).
"""
import argparse, re
from pathlib import Path
import numpy as np
import pandas as pd

from common import load_tables, normalized_targets, prop_metrics, REFERENCE

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True)
ap.add_argument('--runs_dir', required=True)
ap.add_argument('--n_boot', type=int, default=1000)
args = ap.parse_args()
res = Path(args.results)

spectra, mols, _ = load_tables(res)
Y_mol = normalized_targets(mols)
runs = {}
for d in sorted(Path(args.runs_dir).glob('*_seed*')):
    if (d / 'preds_val.npz').exists():
        name, seed = re.match(r'(.+)_seed(\d+)$', d.name).groups()
        runs.setdefault(int(seed), {})[name] = np.load(d / 'preds_val.npz')
    else:
        print(f'skipping {d.name}: no preds_val.npz (unfinished?)')

per_run = []
for seed, by_model in sorted(runs.items()):
    rows = next(iter(by_model.values()))['rows']
    for z in by_model.values():
        assert np.array_equal(z['rows'], rows)
    mol = spectra.set_index('row').loc[rows, 'mol'].to_numpy()
    m = prop_metrics({k: z['pred'] for k, z in by_model.items()}, Y_mol[mol], mol, n_boot=args.n_boot, seed=seed)
    per_run.append(m.assign(seed=seed))
per_run = pd.concat(per_run)
per_run.to_csv(res / 'finetune_metrics_per_run.csv', index=False)

g = per_run.groupby(['model', 'property', 'metric'])
summary = g.agg(mean=('value', 'mean'), std=('value', 'std'), n_seeds=('seed', 'nunique'),
                diff_mean=('diff', 'mean'), diff_std=('diff', 'std')).reset_index()
summary.to_csv(res / 'finetune_metrics_summary.csv', index=False)
print(summary[summary.metric == 'mean_norm_MAE'].to_string(index=False))
