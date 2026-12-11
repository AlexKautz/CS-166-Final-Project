"""Shared helpers for the checkpoint comparison (tests and statistics are described in results_analysis.md on the project_info branch)."""
from pathlib import Path
import numpy as np
import pandas as pd

from dreams.utils.mols import MolPropertyCalculator

PROP_CALC = MolPropertyCalculator()
PROPS = PROP_CALC.prop_names            # 11 properties, same order as the RegressionHead outputs
PROP_SCALE = np.array([PROP_CALC.min_maxs[p]['max'] - PROP_CALC.min_maxs[p]['min'] for p in PROPS])
PROP_MIN = np.array([PROP_CALC.min_maxs[p]['min'] for p in PROPS])
REFERENCE = 'released_ssl'              # every difference is reported as (model - REFERENCE)


def device_auto(precision=32):
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available() and precision != 64:
        return 'mps'
    return 'cpu'


def load_tables(results_dir):
    """spectra.csv (one row per spectrum) and mols.csv (one row per molecule), written by mol_table.py."""
    results_dir = Path(results_dir)
    spectra = pd.read_csv(results_dir / 'spectra.csv')
    mols = pd.read_csv(results_dir / 'mols.csv')
    fps = np.load(results_dir / 'morgan2048_packed.npy')
    return spectra, mols, fps


def normalized_targets(mols):
    """(n_mols, 11) min-max normalized properties, exactly as MolPropertyCalculator(min_max_norm=True)."""
    return (mols[PROPS].to_numpy(dtype=np.float64) - PROP_MIN) / PROP_SCALE


def bootstrap_weights(n_groups, n_boot, seed):
    """Multinomial resampling counts of groups (molecules): (n_boot, n_groups)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=n_boot).astype(np.float64)


def prop_metrics(preds, y_norm, groups, n_boot=1000, seed=0, reference=REFERENCE):
    """Property-prediction metrics with a molecule-level bootstrap.

    preds:  {model_name: (n_val, 11) normalized predictions}, all over the same val spectra
    y_norm: (n_val, 11) normalized targets
    groups: (n_val,) molecule index of each spectrum, for the bootstrap
    Returns a long DataFrame: model, property, metric (MAE in real units / R2 / mean_norm_MAE),
    value, ci_lo, ci_hi, diff (model - reference), diff_lo, diff_hi.
    """
    uniq, g = np.unique(groups, return_inverse=True)
    W = bootstrap_weights(len(uniq), n_boot, seed)
    W = np.vstack([np.ones(len(uniq)), W])          # row 0 = the point estimate

    def per_group(x):  # sum of x over spectra of each molecule -> (n_groups, 11)
        out = np.zeros((len(uniq), x.shape[1]))
        np.add.at(out, g, x)
        return out

    cnt = per_group(np.ones((len(g), 1)))[:, 0]
    sy, sy2 = per_group(y_norm), per_group(y_norm ** 2)
    n_b = W @ cnt                                    # (B+1,)
    sst = W @ sy2 - (W @ sy) ** 2 / n_b[:, None]      # (B+1, 11)

    stats = {}
    for name, p in preds.items():
        res = p - y_norm
        mae_norm = (W @ per_group(np.abs(res))) / n_b[:, None]   # (B+1, 11)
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
