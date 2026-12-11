#!/bin/bash -l
# ~15 min: time 100 fine-tuning batches (fp64, A100) to choose the epoch count for 4_finetune.sbatch.
#SBATCH -J eval-ft-timing
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48g
#SBATCH -t 0-00:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

module purge
module load uv
set -euo pipefail   # after module load: module scripts trip over -u
export HF_HUB_OFFLINE=1
source $DREAMS_ROOT/eval_job7645801_vs_released/slurm/models.sh
cd $DREAMS_ROOT/code/DreaMS
nvidia-smi
IFS='|' read -r name ckpt <<< "${FINETUNE_MODELS[0]}"
uv run python $EVAL/scripts/finetune.py --data $DATA --backbone "$ckpt" --out_dir $EVAL/finetune/timing \
  --probe_batches 100 --workers 5
