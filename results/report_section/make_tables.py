# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas"]
# ///
"""Tables of the written results section (Proposed Method B).

Reads the result files in ../data/gated/ and writes the body of each table (a LaTeX tabular) into tables/.
The section's .tex pulls them in with \\input, so no number in it is typed by hand.

    uv run results/report_section/make_tables.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data' / 'gated'
TABS = HERE / 'tables'

ORDER = ['released_ssl', 'clean_227k', 'gated_227k']
LABEL = {'released_ssl': 'Original DreaMS', 'clean_227k': 'Ours, ungated', 'gated_227k': 'Ours, gated'}

# property -> (row label, decimals shown)
PROPS = {
    'AtomicLogP': ('logP', 3), 'NumHAcceptors': ('Hydrogen-bond acceptors', 3),
    'NumHDonors': ('Hydrogen-bond donors', 3), 'PolarSurfaceArea': ('Polar surface area', 2),
    'NumRotatableBonds': ('Rotatable bonds', 3), 'NumAromaticRings': ('Aromatic rings', 3),
    'NumAliphaticRings': ('Aliphatic rings', 3), 'FractionCSP3': ('Fraction of sp$^3$ carbons', 4),
    'QED': ('QED (drug-likeness)', 4), 'SyntheticAccessibility': ('Synthetic accessibility', 3),
    'BertzComplexity': ('Bertz complexity', 1),
}
# similarity metric -> (row label, decimals shown); all are higher-is-better
SIM = {
    'spearman_random': ('Spearman, random pairs', 3),
    'spearman_stratified': ('Spearman, stratified pairs', 3),
    'same_mol_auc': ('Same-molecule AUC', 3),
    'top1_same_mol': ('Top-1 same molecule', 3),
    'top1_tanimoto': ('Top-1 Tanimoto', 3),
    'top1_tanimoto_other_mol': ('Top-1 Tanimoto, other molecules', 3),
}


def fmt_models(values, decimals, lower_is_better):
    """Format the three models' values; bold every model that equals the best at the precision shown."""
    shown = {m: round(values[m], decimals) for m in ORDER}
    best = min(shown.values()) if lower_is_better else max(shown.values())
    return [f'\\textbf{{{shown[m]:.{decimals}f}}}' if shown[m] == best else f'{shown[m]:.{decimals}f}'
            for m in ORDER]


def fmt_diff(row, decimals):
    """Gated minus ungated with its paired 95% interval; a star marks an interval that excludes 0."""
    star = '$^{*}$' if (row.diff_lo > 0 or row.diff_hi < 0) else ''
    sign = lambda x: f'${x:+.{decimals}f}$'
    return [sign(row['diff']) + star, f'[{sign(row.diff_lo)}, {sign(row.diff_hi)}]']


def write(name, first_header, rows, last_rows=()):
    """rows / last_rows: lists of [label, original, ungated, gated, difference, interval]."""
    lines = ['\\begin{tabular}{@{}lccccc@{}}', '\\toprule',
             f'{first_header} & Original & Ours, & Ours, & Gated $-$ & 95\\% interval \\\\',
             ' & DreaMS & ungated & gated & ungated & of the difference \\\\', '\\midrule']
    lines += [' & '.join(r) + ' \\\\' for r in rows]
    if last_rows:
        lines.append('\\midrule')
        lines += [' & '.join(r) + ' \\\\' for r in last_rows]
    lines += ['\\bottomrule', '\\end{tabular}', '']
    TABS.mkdir(exist_ok=True)
    (TABS / f'{name}.tex').write_text('\n'.join(lines))
    print(f'  tables/{name}.tex')


def paired(file):
    """The gated model's rows of a file whose differences are (model - ungated), paired."""
    d = pd.read_csv(DATA / file)
    return d[d.model == 'gated_227k']


def tab_probe():
    """Linear probe on frozen embeddings: mean absolute error per property (real units) and the mean."""
    p = pd.read_csv(DATA / 'test1a_probe/probe_metrics.csv')
    d = paired('paired_vs_clean_227k/probe_metrics.csv')
    mae = p[p.metric == 'MAE'].pivot(index='property', columns='model', values='value')
    dm = d[d.metric == 'MAE'].set_index('property')
    rows = [[name] + fmt_models(mae.loc[prop], dec, True) + fmt_diff(dm.loc[prop], dec)
            for prop, (name, dec) in PROPS.items()]
    mean = p[p.metric == 'mean_norm_MAE'].set_index('model').value
    dmean = d[d.metric == 'mean_norm_MAE'].iloc[0]
    last = [['Mean (each scaled to 0--1)'] + fmt_models(mean, 4, True) + fmt_diff(dmean, 4)]
    write('tab_probe', 'Property', rows, last)


def tab_similarity():
    """Embedding cosine similarity against molecular (Tanimoto) similarity."""
    s = pd.read_csv(DATA / 'test2_similarity/similarity_metrics.csv')
    d = paired('paired_vs_clean_227k/similarity_metrics.csv').set_index('metric')
    piv = s.pivot(index='metric', columns='model', values='value')
    rows = [[name] + fmt_models(piv.loc[k], dec, False) + fmt_diff(d.loc[k], dec + 1)
            for k, (name, dec) in SIM.items()]
    write('tab_similarity', 'Metric', rows)


if __name__ == '__main__':
    tab_probe()
    tab_similarity()
