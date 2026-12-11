#!/bin/bash -l
#SBATCH -J dreams-pretrain
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:a100:8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --mem=740g
#SBATCH -t 2-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=<YOUR_TUFTS_EMAIL>   # fill in before running sbatch

# Needs DREAMS_ROOT set first, e.g. export DREAMS_ROOT=/cluster/scratch/$USER/DreaMS
module purge
module load uv/0.9.18
export HF_HUB_OFFLINE=1
cd $DREAMS_ROOT/code/DreaMS
nvidia-smi
df -H $DREAMS_ROOT | tail -1
# Preflight: stops in about a minute if the install or the GPUs are wrong
uv run python -c "import torch, dreams; n = torch.cuda.device_count(); print('torch', torch.__version__, 'GPUs', n); assert n == 8" || exit 1

srun --export=ALL uv run python dreams/training/train.py \
  --project_name $DREAMS_ROOT/runs/SSL --job_key full_$SLURM_JOB_ID --run_name full_$SLURM_JOB_ID --no_wandb \
  --train_regime pre-training \
  --dataset_pth $DREAMS_ROOT/datasets/GeMS/data/GeMS_A/GeMS_A10.hdf5 \
  --train_objective mask_mz_hot --hot_mz_bin_size 0.05 --frac_masks 0.3 \
  --mask_peaks --mask_intens_strategy intens_p --ret_order_loss_w 0.2 \
  --dformat A --model DreaMS --max_peaks_n 60 --prec_intens 1.1 \
  --n_layers 7 --n_heads 8 --d_peak 44 --d_fourier 980 \
  --ff_peak_depth 1 --ff_fourier_depth 5 --ff_fourier_d 512 --ff_out_depth 1 \
  --fourier_strategy lin_float_int --graphormer_mz_diffs --pre_norm \
  --no_transformer_bias --attn_mech dot-product \
  --dropout 0.1 --att_dropout 0.1 --residual_dropout 0.1 --ff_dropout 0.1 \
  --lr 1e-4 --batch_size 256 --weight_decay 0 --n_warmup_steps 5000 \
  --focal_loss_gamma 5 --mz_shift_aug_p 0.2 --mz_shift_aug_max 50 \
  --ssl_probing_depth 0 --train_precision 32 --seed 3402 \
  --num_devices 8 --max_epochs 3000 --log_every_n_steps 20 \
  --val_check_interval 0.1 --save_top_k 5
