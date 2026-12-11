#!/bin/bash -l
# Embeddings of all 231k MassSpecGym spectra for every model in models.sh (Tests 1a and 2).
#SBATCH -J eval-embed
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH -t 0-03:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<YOUR_TUFTS_EMAIL>   # fill in before running sbatch

module purge
module load uv
set -euo pipefail   # after module load: module scripts trip over -u
export HF_HUB_OFFLINE=1
source $DREAMS_ROOT/eval_job7645801_vs_released/slurm/models.sh
cd $DREAMS_ROOT/code/DreaMS
nvidia-smi
mkdir -p $EVAL/emb
for m in "${MODELS[@]}"; do
  IFS='|' read -r name kind ckpt <<< "$m"
  if [ -f "$EVAL/emb/$name.npz" ]; then echo "skip $name (exists)"; continue; fi
  uv run python $EVAL/scripts/embed.py --data $DATA --ckpt "$ckpt" --kind $kind --out $EVAL/emb/$name.npz --workers 6
done
ls -lh $EVAL/emb
