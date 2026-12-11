#!/bin/bash -l
# Test 1b: 2 backbones x 3 seeds = 6 array tasks, 1 A100 each. Set EPOCHS (and -t) from 3_finetune_timing:
#   sbatch --export=ALL,EPOCHS=10 -t 0-04:00:00 cluster/eval/slurm/4_finetune.sbatch
#SBATCH -J eval-finetune
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48g
#SBATCH -t 1-00:00:00
#SBATCH --array=0-5
#SBATCH --output=cluster/logs/%x-%A_%a.out
#SBATCH --error=cluster/logs/%x-%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<YOUR_TUFTS_EMAIL>   # fill in before running sbatch

module purge
module load uv
set -euo pipefail   # after module load: module scripts trip over -u
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/eval/slurm/models.sh"
: "${EPOCHS:?set EPOCHS, e.g. sbatch --export=ALL,EPOCHS=10 cluster/eval/slurm/4_finetune.sbatch}"
cd "$REPO"
i=$SLURM_ARRAY_TASK_ID
IFS='|' read -r name ckpt <<< "${FINETUNE_MODELS[$((i / 3))]}"
seed=${FINETUNE_SEEDS[$((i % 3))]}
echo "task $i: $name seed $seed epochs $EPOCHS"
nvidia-smi
uv run python $EVAL/scripts/finetune.py --data $DATA --backbone "$ckpt" --seed $seed --epochs $EPOCHS \
  --out_dir $OUT/finetune/${name}_seed${seed} --workers 5
