# Figures and tables of the written results section

The project's written report is not in this repository. Its **Proposed Method B** results section uses three
figures and two tables, and both scripts here rebuild them from the result files in
[`results/data/gated/`](../data/gated/), so no number in that section is typed by hand:

```bash
uv run results/report_section/make_figures.py    # -> figures/ (3 PDFs)
uv run results/report_section/make_tables.py     # -> tables/  (2 LaTeX tabulars, pulled in with \input)
```

| Output | Shows |
|:---|:---|
| `figures/fig_pretraining_loss.pdf` | held-out pre-training loss against training steps, both of our runs and the released model |
| `figures/fig_finetune.pdf` | mean normalized MAE after fine-tuning, one dot per seed |
| `figures/fig_finetune_curves.pdf` | validation error after each fine-tuning epoch (where the gated model overfits first) |
| `tables/tab_probe.tex` | Test 1a, per-property MAE of the three models, with the paired gated − ungated difference |
| `tables/tab_similarity.tex` | Test 2, the six similarity metrics, same three models and difference |

A star in the tables marks a difference whose paired 95% bootstrap interval excludes 0; bold marks the best model
at the precision shown. The numbers and their reading are in
[`results_analysis.md`](../../results_analysis.md).

These are not the eight figures of `results_analysis.md` itself, which are drawn by
[`results/make_figures.py`](../make_figures.py) into [`results/figures/`](../figures/); three of them cover the
same results in a different layout.
