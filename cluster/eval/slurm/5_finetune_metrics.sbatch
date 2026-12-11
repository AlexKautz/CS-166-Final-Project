#!/bin/bash -l
# Score the fine-tune runs (needs 2_analysis for results/mols.csv, and 4_finetune).
#SBATCH -J eval-ft-metrics
#SBATCH -p batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH -t 0-00:30:00
#SBATCH --output=cluster/logs/%x-%j.out
#SBATCH --error=cluster/logs/%x-%j.err

module purge
module load uv
set -euo pipefail   # after module load: module scripts trip over -u
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/eval/slurm/models.sh"
cd "$REPO"
uv run python $EVAL/scripts/finetune_metrics.py --results $OUT/results --runs_dir $OUT/finetune
