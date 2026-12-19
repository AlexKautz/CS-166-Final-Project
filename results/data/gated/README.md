# Gated model results (round of 2026-12-16)

The gated model (DreaMS with a SwiGLU feed-forward network) was pre-trained as job 8244796 and evaluated on
2026-12-16/17. **Conclusion: gating lowers the pre-training loss but does not improve the model** — see
[`results_analysis.md`](../../../results_analysis.md) for the numbers and
[`gated_changes.md`](../../../gated_changes.md) for the change itself.

The result files of this round are in this folder (copied off the cluster on 2026-12-19, with usernames and
cluster paths removed; checkpoint names are kept).

## The models

All three were scored in one run of the pipeline, on the same spectra, so their numbers are directly comparable.

| Name in the result files | What it is |
|:---|:---|
| `released_ssl` | the authors' released DreaMS (`ssl_model.ckpt`, 71,500 steps) |
| `clean_227k` | our DreaMS, unchanged architecture, checkpoint at step 227,000 (job 7645801) |
| `gated_227k` | our DreaMS with the gated (SwiGLU) feed-forward network, step 227,000 (job 8244796) |

`gated_227k` − `clean_227k` at these equal steps is **the effect of gating**, and is the comparison the report
leads with. The `paired_vs_clean_227k/` folder holds the same two frozen-embedding tests computed with
`clean_227k` as the reference, so those differences are properly paired (job 8372298).

## What is here

```
validation/val_loss.csv, val_loss.json    held-out pre-training loss of all 6 checkpoints (job 8367982)
test1a_probe/
  probe_metrics.csv, probe_alphas.csv     metrics + bootstrap CIs vs. released_ssl, ridge penalty per property
  preds/probe_preds_<model>.npz           probe predictions on the 45,185 validation spectra
test1b_finetune/
  finetune_metrics_per_run.csv            each of the 9 runs (3 models x 3 seeds), with bootstrap CIs
  finetune_metrics_summary.csv            mean +- sd over seeds
  runs/<model>_seed<seed>/                training_log.csv (loss and val MAE per epoch), run_info.json
test2_similarity/
  similarity_metrics.csv, similarity_bins.csv   metrics + CIs vs. released_ssl, mean cosine per Tanimoto bin
paired_vs_clean_227k/                     Tests 1a and 2 again, paired against clean_227k (the effect of gating)
```

The validation spectra and the molecule table are the same as the December round, byte for byte
(`../evaluation/tables/mols.csv` and `spectra.csv`), so the two rounds can be compared directly. They are not
duplicated here. The 1024-d embeddings (≈ 950 MB per model) and the fine-tuning predictions are not stored in
this repository; the Test 2 confidence intervals were computed from them on the cluster.

## Recomputing

```bash
uv run results/analyze_results.py      # from the root of this branch
```

The script recomputes Tests 1a and 1b of this round from the raw predictions and the per-run results, including
the paired `gated_227k − clean_227k` difference, and checks every number against the cluster's own files (all
five checks report OK, agreeing to within 1e-12). Test 2 is read as the cluster computed it. Output goes to
[`../../output/`](../../output/): `summary.md` plus `gated_test1a_*`, `gated_test1b_*`.

## How it was produced

Models are set by `MODEL_SET=report227k` in `cluster/eval/slurm/models.sh` on the `gated` branch; jobs
`0_validate` and `1_embed`–`5_finetune_metrics` plus `2b_paired` ran on the Tufts cluster on 2026-12-16/17.
Job numbers and timings are in section 5 of [`results_analysis.md`](../../../results_analysis.md).
