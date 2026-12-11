# Running DreaMS on the Tufts HPC cluster

- `pretrain.sbatch`: full GeMS-A10 pre-training (8 x A100, paper hyper-parameters).
- `eval/`: evaluation of a pre-trained checkpoint against the released DreaMS model.
  - `eval/TESTING_PLAN.md`: what is tested and why (Tests 1a, 1b and 2).
  - `eval/scripts/`: Python scripts (embeddings, linear probe, similarity, fine-tuning, scoring).
  - `eval/slurm/`: Slurm jobs `1_embed` to `5_finetune_metrics`; `models.sh` lists the checkpoints to compare.

Before submitting:
1. Replace `<YOUR_TUFTS_EMAIL>` in each `.sbatch` file with your own address (or delete the `--mail-*` lines).
2. Set `DREAMS_ROOT` to your scratch folder, e.g. `export DREAMS_ROOT=/cluster/scratch/$USER/DreaMS`.
3. The Slurm jobs expect the evaluation folder at `$DREAMS_ROOT/eval_job7645801_vs_released`; copy `cluster/eval/` there or edit `EVAL` in `eval/slurm/models.sh`.
