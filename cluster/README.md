# Running DreaMS on the Tufts HPC cluster

The code runs from this checkout. Large files (datasets, checkpoints, outputs) live on scratch.
All paths are set in one place, [`env.sh`](env.sh), and every one can be overridden at submit time.

| Variable | Default | Holds |
|:---|:---|:---|
| `REPO` | this checkout | code |
| `DREAMS_ROOT` | `/cluster/scratch/$USER/DreaMS` | everything large |
| `DATA_DIR` | `$DREAMS_ROOT/datasets/GeMS/data` | GeMS mirror (GeMS-A10, MassSpecGym split) |
| `RUNS_DIR` | `$DREAMS_ROOT/runs` | pre-training runs (`SSL/`) and evaluation outputs (`eval/`) |
| `PRETRAINED_DIR` | `$REPO/dreams/models/pretrained` | released `ssl_model.ckpt`, `embedding_model.ckpt` |
| `PRETRAIN_RUN` | `$RUNS_DIR/SSL/full_7645801` | our checkpoints to evaluate |
| `EVAL_OUT` | `$RUNS_DIR/eval` | embeddings, results, fine-tune runs |

## Files
- `pretrain.sbatch`: full GeMS-A10 pre-training (8 x A100, paper hyper-parameters, 48 h). It trains the original
  DreaMS by default; add `--export=ALL,FFN_TYPE=swiglu` to train the model with the gated feed-forward network.
- `smoke_gated.sbatch`: 5-minute check on one GPU that the gated model trains, saves a checkpoint, and loads in the
  evaluation code.
- `eval/`: evaluation of pre-trained checkpoints against the released DreaMS model.
  - What is tested and why (Tests 1a, 1b and 2), and the results: [`results_analysis.md`](https://github.com/AlexKautz/CS-166-Final-Project/blob/project_info/results_analysis.md) on the `project_info` branch.
  - `eval/scripts/`: Python scripts (embeddings, linear probe, similarity, fine-tuning, scoring).
  - `eval/slurm/`: jobs `1_embed` to `5_finetune_metrics`; `models.sh` lists the checkpoints to compare.
- `logs/`: Slurm `.out`/`.err` files (not tracked by git).

## Before submitting
1. Replace `<YOUR_TUFTS_EMAIL>` in each `.sbatch` file with your own address (or delete the `--mail-*` lines).
2. `cd` to the root of this repository and submit from there:
   ```bash
   sbatch cluster/pretrain.sbatch
   sbatch cluster/eval/slurm/1_embed.sbatch
   ```
3. To use other locations, override variables, e.g. `sbatch --export=ALL,EVAL_OUT=$DREAMS_ROOT/eval_job7645801_vs_released cluster/eval/slurm/2_analysis.sbatch`.
