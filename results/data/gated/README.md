# Gated (Method B) results: not available yet

This folder is a placeholder. The Method B variants (SwiGLU feed-forward, gated attention, both) have not been
pre-trained or evaluated yet; see [`gated_changes.md`](../../../gated_changes.md).

## Planned variants

| Name in the result files | Change | Pre-training budget |
|:---|:---|:---|
| `base_71k` | none (our own run of the base model, for a fair comparison) | 71.5k steps |
| `gated_swiglu` | SwiGLU feed-forward layers | 71.5k steps |
| `gated_attn` | sigmoid gate on the attention output | 71.5k steps |
| `gated_both` | SwiGLU + gated attention | 71.5k steps |

## How results get here

The evaluation pipeline on the `cluster_fixes` / `gated` branches (`cluster/eval/`) already writes everything in
the format `results/analyze_results.py` reads. To add the variants:

1. Add each checkpoint as one line in `cluster/eval/slurm/models.sh` (`MODELS`, and `FINETUNE_MODELS` for Test 1b).
2. Run jobs `1_embed` to `5_finetune_metrics` on the cluster.
3. Copy the new files over the ones in `results/data/evaluation/` (they then contain all models, old and new):
   - `test1a_probe/probe_metrics.csv`, `probe_alphas.csv` and `preds/probe_preds_<name>.npz`
   - `test1b_finetune/finetune_metrics_per_run.csv`, `finetune_metrics_summary.csv` and `runs/<name>_seed<seed>/`
   - `test2_similarity/similarity_metrics.csv`, `similarity_bins.csv`
4. Run `uv run results/analyze_results.py`. New models appear in every table automatically.

Remove usernames and cluster paths from any copied `run_info.json` (keep only the checkpoint file name).
