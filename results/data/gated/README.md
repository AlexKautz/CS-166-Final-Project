# Gated model results: not available yet

This folder is a placeholder. The gated model (DreaMS with a SwiGLU feed-forward network) is implemented on the
`gated` branch but has not been pre-trained or evaluated yet; see [`gated_changes.md`](../../../gated_changes.md).

## The model

| Name in the result files | Change | Compared with |
|:---|:---|:---|
| `gated_swiglu` | gated (SwiGLU) feed-forward network, pre-trained with our pipeline | `mine_372k` (our trained DreaMS) and `released_ssl` (released DreaMS) |

## How results get here

The evaluation pipeline on the `cluster_fixes` / `gated` branches (`cluster/eval/`) already writes everything in
the format `results/analyze_results.py` reads. To add the gated model:

1. Add its checkpoint as one line in `cluster/eval/slurm/models.sh` (`MODELS`, and `FINETUNE_MODELS` for Test 1b).
2. Run jobs `1_embed` to `5_finetune_metrics` on the cluster.
3. Copy the new files over the ones in `results/data/evaluation/` (they then contain all models, old and new):
   - `test1a_probe/probe_metrics.csv`, `probe_alphas.csv` and `preds/probe_preds_gated_swiglu.npz`
   - `test1b_finetune/finetune_metrics_per_run.csv`, `finetune_metrics_summary.csv` and `runs/gated_swiglu_seed<seed>/`
   - `test2_similarity/similarity_metrics.csv`, `similarity_bins.csv`
4. Run `uv run results/analyze_results.py`. The new model appears in every table automatically, with differences
   against `released_ssl`.
5. The difference against `mine_372k`, which is the effect of gating, is not computed by the script yet and has to
   be added. See section 5 of [`results_analysis.md`](../../../results_analysis.md).

Remove usernames and cluster paths from any copied `run_info.json` (keep only the checkpoint file name).
