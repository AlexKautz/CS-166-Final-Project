"""Test 2: does embedding cosine similarity track structural (Tanimoto) similarity? Val fold only.

Per model:
  random:     Spearman(cosine, Tanimoto) over random spectrum pairs from different molecules
  stratified: the same over pairs balanced across 10 Tanimoto bins (equal count per bin)
  same_mol_auc: P(cosine of a same-molecule pair > cosine of a random different-molecule pair)
  top1_tanimoto: mean Tanimoto between each spectrum and its cosine nearest neighbour (self excluded)
  top1_same_mol: fraction of spectra whose nearest neighbour is the same molecule
  top1_tanimoto_other_mol: as top1_tanimoto, but the neighbour must be a different molecule (analogue search)
Bootstrap: molecules are resampled with replacement. Every replicate uses the same molecule draw and the
same pairs for every model, so differences vs. the reference are paired.
Writes similarity_metrics.csv and similarity_bins.csv (mean cosine per Tanimoto bin, for the plot).
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import load_tables, bootstrap_weights, REFERENCE

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True)
ap.add_argument('--emb', nargs='+', required=True, help='name=path.npz for each model')
ap.add_argument('--n_pairs', type=int, default=1_000_000)
ap.add_argument('--per_bin', type=int, default=20_000)
ap.add_argument('--n_boot', type=int, default=200)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--reference', default=REFERENCE, help='differences are reported as (model - reference)')
ap.add_argument('--out', default=None, help='output folder (default: --results)')
args = ap.parse_args()
res = Path(args.results)
out = Path(args.out) if args.out else res
out.mkdir(parents=True, exist_ok=True)
REFERENCE = args.reference
rng = np.random.default_rng(args.seed)

spectra, mols, fps = load_tables(res)
POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint16)
fp_cnt = POP[fps].sum(1).astype(np.float64)


def tanimoto(a, b):
    inter = POP[fps[a] & fps[b]].sum(1).astype(np.float64)
    return inter / np.maximum(fp_cnt[a] + fp_cnt[b] - inter, 1)


# ---- val spectra, embeddings (L2-normalized) --------------------------------------------------
models = dict(s.split('=', 1) for s in args.emb)
E, rows = {}, None
for name, pth in models.items():
    z = np.load(pth)
    sp = spectra.set_index('row').loc[z['rows']]
    va = (sp['fold'] == 'val').to_numpy()
    r = z['rows'][va]
    if rows is None:
        rows = r
    assert np.array_equal(rows, r), f'{name} was embedded on different val spectra'
    e = z['emb'][va].astype(np.float32)
    E[name] = e / np.linalg.norm(e, axis=1, keepdims=True)
mol = spectra.set_index('row').loc[rows, 'mol'].to_numpy()
n = len(rows)
umol, mol_local = np.unique(mol, return_inverse=True)        # val molecules 0..M-1
M = len(umol)
print(f'val: {n} spectra, {M} molecules', flush=True)

# ---- Tanimoto bins over all val molecule pairs (for the stratified sample) --------------------
BINS = np.linspace(0, 1, 11)
bin_pairs = [[] for _ in range(10)]
for a in range(M - 1):
    b = np.arange(a + 1, M)
    t = tanimoto(umol[np.full(len(b), a)], umol[b])
    k = np.minimum((t * 10).astype(int), 9)
    for j in range(10):
        sel = b[k == j]
        if len(sel):
            bin_pairs[j].append(np.stack([np.full(len(sel), a), sel], 1))
bin_pairs = [np.concatenate(p) if p else np.zeros((0, 2), int) for p in bin_pairs]
print('molecule pairs per Tanimoto bin:', [len(p) for p in bin_pairs], flush=True)


order = np.argsort(mol_local, kind='stable')          # spectra grouped by molecule
n_spec = np.bincount(mol_local, minlength=M)
start = np.concatenate([[0], np.cumsum(n_spec)[:-1]])


def random_spectrum(mols_local, rng):
    """one random spectrum of each given (local) molecule"""
    return order[start[mols_local] + (rng.random(len(mols_local)) * n_spec[mols_local]).astype(int)]


def two_spectra(mols_local, rng):
    """two different random spectra of each given molecule (molecules must have >= 2 spectra)"""
    c = n_spec[mols_local]
    k1 = (rng.random(len(c)) * c).astype(int)
    k2 = (rng.random(len(c)) * (c - 1)).astype(int)
    k2 += k2 >= k1
    return np.stack([order[start[mols_local] + k1], order[start[mols_local] + k2]], 1)


def spearman(x, y):
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


multi = np.flatnonzero(n_spec >= 2)


def pair_metrics(w_mol, rng, n_pairs, per_bin, keep_bins=False):
    """Pair-based metrics for every model given molecule weights w_mol (bootstrap multiplicities)."""
    p_mol = w_mol / w_mol.sum()
    # random different-molecule pairs (molecules drawn by weight, then a random spectrum of each)
    a, b = rng.choice(M, n_pairs, p=p_mol), rng.choice(M, n_pairs, p=p_mol)
    keep = a != b
    a, b = a[keep], b[keep]
    ia, ib = random_spectrum(a, rng), random_spectrum(b, rng)
    t_rand = tanimoto(umol[a], umol[b])
    # stratified: per bin, molecule pairs drawn with probability proportional to w_a * w_b
    sa, sb, s_bin = [], [], []
    for j, P in enumerate(bin_pairs):
        if len(P) == 0:
            continue
        pw = w_mol[P[:, 0]] * w_mol[P[:, 1]]
        if pw.sum() == 0:
            continue
        pick = P[rng.choice(len(P), per_bin, p=pw / pw.sum())]
        sa.append(pick[:, 0]); sb.append(pick[:, 1]); s_bin.append(np.full(per_bin, j))
    sa, sb, s_bin = np.concatenate(sa), np.concatenate(sb), np.concatenate(s_bin)
    isa, isb = random_spectrum(sa, rng), random_spectrum(sb, rng)
    t_strat = tanimoto(umol[sa], umol[sb])
    # same-molecule pairs (molecules with >= 2 spectra, weighted)
    pm = w_mol[multi] / w_mol[multi].sum()
    m_same = rng.choice(multi, min(n_pairs, 200_000), p=pm)
    i1 = two_spectra(m_same, rng)

    out, bins = {}, []
    for name, e in E.items():
        c_rand = (e[ia] * e[ib]).sum(1)
        c_strat = (e[isa] * e[isb]).sum(1)
        c_same = (e[i1[:, 0]] * e[i1[:, 1]]).sum(1)
        out[name] = {'spearman_random': spearman(c_rand, t_rand),
                     'spearman_stratified': spearman(c_strat, t_strat),
                     'same_mol_auc': auc(c_same, c_rand[:len(c_same)])}
        if keep_bins:
            for j in np.unique(s_bin):
                cj = c_strat[s_bin == j]
                bins.append(dict(model=name, bin_lo=BINS[j], bin_hi=BINS[j + 1], mean_cos=cj.mean(),
                                 sd_cos=cj.std(), mean_tanimoto=t_strat[s_bin == j].mean(), n=len(cj)))
    return out, bins


# ---- nearest-neighbour retrieval (per spectrum, aggregated per molecule for the bootstrap) ----
def retrieval(e):
    nn_all, nn_other = np.empty(n, int), np.empty(n, int)
    for s in range(0, n, 2048):
        S = e[s:s + 2048] @ e.T
        idx = np.arange(s, min(s + 2048, n))
        S[np.arange(len(idx)), idx] = -np.inf
        nn_all[idx] = S.argmax(1)
        S[mol_local[idx][:, None] == mol_local[None, :]] = -np.inf
        nn_other[idx] = S.argmax(1)
    return {'top1_tanimoto': tanimoto(umol[mol_local], umol[mol_local[nn_all]]),
            'top1_same_mol': (mol_local[nn_all] == mol_local).astype(float),
            'top1_tanimoto_other_mol': tanimoto(umol[mol_local], umol[mol_local[nn_other]])}


W = np.vstack([np.ones(M), bootstrap_weights(M, args.n_boot, args.seed)])
cnt = np.bincount(mol_local, minlength=M).astype(float)
ret = {}
for name, e in E.items():
    per_spec = retrieval(e)
    ret[name] = {k: (W @ np.bincount(mol_local, weights=v, minlength=M)) / (W @ cnt) for k, v in per_spec.items()}
    print(f'{name}: retrieval done', {k: round(v[0], 4) for k, v in ret[name].items()}, flush=True)

point, bins = pair_metrics(np.ones(M), np.random.default_rng(args.seed), args.n_pairs, args.per_bin, keep_bins=True)
boot = []
for b in range(1, args.n_boot + 1):
    o, _ = pair_metrics(W[b], np.random.default_rng(args.seed + b), args.n_pairs // 5, args.per_bin // 5)
    boot.append(o)
    if b % 50 == 0:
        print(f'bootstrap {b}/{args.n_boot}', flush=True)

rows_out = []
for name in E:
    vals = {k: (v[0], v[1:]) for k, v in ret[name].items()}
    for k in point[name]:
        vals[k] = (point[name][k], np.array([o[name][k] for o in boot]))
    for metric, (v, vb) in vals.items():
        row = dict(model=name, metric=metric, value=v, ci_lo=np.percentile(vb, 2.5), ci_hi=np.percentile(vb, 97.5))
        if REFERENCE in E and name != REFERENCE:
            if metric in ret[REFERENCE]:
                d = ret[name][metric] - ret[REFERENCE][metric]
                d0, db = d[0], d[1:]
            else:
                d0 = point[name][metric] - point[REFERENCE][metric]
                db = np.array([o[name][metric] - o[REFERENCE][metric] for o in boot])
            row.update(diff=d0, diff_lo=np.percentile(db, 2.5), diff_hi=np.percentile(db, 97.5))
        rows_out.append(row)
pd.DataFrame(rows_out).to_csv(out / 'similarity_metrics.csv', index=False)
pd.DataFrame(bins).to_csv(out / 'similarity_bins.csv', index=False)
print(pd.DataFrame(rows_out).to_string(index=False))
