#!/bin/bash -l
# Pre-training validation score (masked-peak + retention-order loss) of every DreaMS checkpoint on the SAME held-out
# ~233k GeMS-A10 spectra: the validation split of our pre-training runs (seed 3402, val_frac 0.01), fixed masks.
# About 20 min to load the data once, then a few minutes per checkpoint. Results: $OUT/validation/val_loss.{csv,json}
#   sbatch --export=ALL,MODEL_SET=report227k cluster/eval/slurm/0_validate.sbatch
#SBATCH -J eval-validate
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128g
#SBATCH -t 0-03:00:00
#SBATCH --output=cluster/logs/%x-%j.out
#SBATCH --error=cluster/logs/%x-%j.err

module purge
module load uv
set -euo pipefail   # after module load: module scripts trip over -u
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/eval/slurm/models.sh"
cd "$REPO"
nvidia-smi
mkdir -p $OUT/validation
CKPTS=()
for m in "${VALIDATE_MODELS[@]}"; do CKPTS+=("$m"); done
PYTHONPATH=$EVAL/scripts uv run python $EVAL/scripts/validate.py \
  --dataset_pth "$DATA_DIR/GeMS_A/GeMS_A10.hdf5" \
  --out $OUT/validation/val_loss.csv \
  --ckpt "${CKPTS[@]}"
