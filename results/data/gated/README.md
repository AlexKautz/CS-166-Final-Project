# Gated model results: evaluation running

This folder is a placeholder. The gated model (DreaMS with a SwiGLU feed-forward network) is pre-trained (job
8244796), and its evaluation was submitted on 2026-12-16; see [`gated_changes.md`](../../../gated_changes.md).

## The model

| Name in the result files | Change | Compared with |
|:---|:---|:---|
| `gated_227k` | gated (SwiGLU) feed-forward network, pre-trained with our pipeline, checkpoint at step 227,000 | `clean_227k` (our ungated DreaMS at the same step) and `released_ssl` (released DreaMS) |

## How results get here

The evaluation pipeline on the `cluster_fixes` / `gated` branches (`cluster/eval/`) already writes everything in
the format `results/analyze_results.py` reads. To add the gated model:

1. The models are set in `cluster/eval/slurm/models.sh` on `gated` (`MODEL_SET=report227k`: `released_ssl`,
   `clean_227k`, `gated_227k`).
2. Jobs `0_validate` and `1_embed` to `5_finetune_metrics` run on the cluster (submitted 2026-12-16).
3. Copy the new files over the ones in `results/data/evaluation/` (they then contain all models, old and new):
   - `test1a_probe/probe_metrics.csv`, `probe_alphas.csv` and `preds/probe_preds_gated_227k.npz`
   - `test1b_finetune/finetune_metrics_per_run.csv`, `finetune_metrics_summary.csv` and `runs/<model>_seed<seed>/`
   - `test2_similarity/similarity_metrics.csv`, `similarity_bins.csv`
4. Run `uv run results/analyze_results.py`. The new model appears in every table automatically, with differences
   against `released_ssl`.
5. The difference against `clean_227k`, which is the effect of gating, is not computed by the script yet and has to
   be added. See section 5 of [`results_analysis.md`](../../../results_analysis.md).

Remove usernames and cluster paths from any copied `run_info.json` (keep only the checkpoint file name).
