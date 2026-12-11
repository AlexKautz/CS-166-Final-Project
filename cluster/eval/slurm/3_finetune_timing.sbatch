#!/bin/bash -l
# ~15 min: time 100 fine-tuning batches (fp64, A100) to choose the epoch count for 4_finetune.sbatch.
#SBATCH -J eval-ft-timing
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48g
#SBATCH -t 0-00:30:00
#SBATCH --output=cluster/logs/%x-%j.out
#SBATCH --error=cluster/logs/%x-%j.err

module purge
module load uv
set -euo pipefail   # after module load: module scripts trip over -u
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/eval/slurm/models.sh"
cd "$REPO"
nvidia-smi
IFS='|' read -r name ckpt <<< "${FINETUNE_MODELS[0]}"
uv run python $EVAL/scripts/finetune.py --data $DATA --backbone "$ckpt" --out_dir $OUT/finetune/timing \
  --probe_batches 100 --workers 5
