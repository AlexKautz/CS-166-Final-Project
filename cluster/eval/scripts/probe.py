"""Test 1a: linear probe (ridge regression) from frozen embeddings to the 11 molecular properties.

For each model: standardize train embeddings, choose a ridge alpha per property by 5-fold CV grouped by
molecule (train fold only), refit on all of train, predict val. Metrics with a molecule bootstrap
(common.prop_metrics). Writes probe_metrics.csv, probe_alphas.csv and probe_preds_<model>.npz.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from common import load_tables, normalized_targets, prop_metrics, PROPS, REFERENCE

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True, help='folder with spectra.csv / mols.csv')
ap.add_argument('--emb', nargs='+', required=True, help='name=path.npz for each model')
ap.add_argument('--n_boot', type=int, default=1000)
ap.add_argument('--reference', default=REFERENCE, help='differences are reported as (model - reference)')
ap.add_argument('--out', default=None, help='output folder (default: --results)')
args = ap.parse_args()
res = Path(args.results)
out = Path(args.out) if args.out else res
out.mkdir(parents=True, exist_ok=True)

spectra, mols, _ = load_tables(res)
Y_mol = normalized_targets(mols)
ALPHAS = np.logspace(-1, 5, 25)


def ridge_path(X, Y, alphas):
    """Ridge solutions for all alphas via one eigendecomposition. X, Y already centered."""
    evals, V = np.linalg.eigh(X.T @ X)
    XtY = V.T @ (X.T @ Y)                                   # (d, k)
    return [V @ (XtY / (evals + a)[:, None]) for a in alphas]


def fit_predict(Xtr, Ytr, Xte, alphas):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    ym = Ytr.mean(0)
    Xc = (Xtr - mu) / sd
    Xte_c = (Xte - mu) / sd
    return [Xte_c @ B + ym for B in ridge_path(Xc, Ytr - ym, alphas)]


models = dict(s.split('=', 1) for s in args.emb)
preds, alpha_rows, val_rows_ref = {}, [], None
for name, pth in models.items():
    z = np.load(pth)
    emb, rows = z['emb'].astype(np.float64), z['rows']
    sp = spectra.set_index('row').loc[rows]
    tr, va = (sp['fold'] == 'train').to_numpy(), (sp['fold'] == 'val').to_numpy()
    mol = sp['mol'].to_numpy()
    Y = Y_mol[mol]

    # alpha per property by grouped CV on train
    cv_mse = np.zeros((len(ALPHAS), len(PROPS)))
    Xtr, Ytr, gtr = emb[tr], Y[tr], mol[tr]
    for f_tr, f_te in GroupKFold(n_splits=5).split(Xtr, groups=gtr):
        for k, P in enumerate(fit_predict(Xtr[f_tr], Ytr[f_tr], Xtr[f_te], ALPHAS)):
            cv_mse[k] += ((P - Ytr[f_te]) ** 2).mean(0) / 5
    best = cv_mse.argmin(0)
    if (best == 0).any() or (best == len(ALPHAS) - 1).any():
        print(f'WARNING {name}: a chosen alpha is at the edge of the grid', ALPHAS[best])

    all_P = fit_predict(Xtr, Ytr, emb[va], ALPHAS)
    P = np.stack([all_P[best[j]][:, j] for j in range(len(PROPS))], axis=1)
    preds[name] = P
    alpha_rows += [dict(model=name, property=p, alpha=ALPHAS[best[j]]) for j, p in enumerate(PROPS)]
    np.savez(out / f'probe_preds_{name}.npz', rows=rows[va], pred=P)

    if val_rows_ref is None:
        val_rows_ref, y_val, g_val = rows[va], Y[va], mol[va]
    else:
        assert np.array_equal(val_rows_ref, rows[va]), f'{name} was embedded on different val spectra'
    print(f'{name}: train {tr.sum()}, val {va.sum()}, val mean norm MAE {np.abs(P - Y[va]).mean():.4f}', flush=True)

metrics = prop_metrics(preds, y_val, g_val, n_boot=args.n_boot, reference=args.reference)
metrics.to_csv(out / 'probe_metrics.csv', index=False)
pd.DataFrame(alpha_rows).to_csv(out / 'probe_alphas.csv', index=False)
print(metrics[metrics.metric == 'mean_norm_MAE'].to_string(index=False))
