#!/bin/bash -l
# Score the fine-tune runs (needs 2_analysis for results/mols.csv, and 4_finetune).
#SBATCH -J eval-ft-metrics
#SBATCH -p batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH -t 0-00:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

module purge
module load uv
set -euo pipefail   # after module load: module scripts trip over -u
source $DREAMS_ROOT/eval_job7645801_vs_released/slurm/models.sh
cd $DREAMS_ROOT/code/DreaMS
uv run python $EVAL/scripts/finetune_metrics.py --results $EVAL/results --runs_dir $EVAL/finetune
