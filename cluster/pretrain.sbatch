#!/bin/bash -l
# Full GeMS-A10 pre-training with the paper's hyper-parameters (8 x A100, 48 h). Settings of our job 7645801.
# Submit from the repo root:  sbatch cluster/pretrain.sbatch
# The same job with the gated (SwiGLU) feed-forward network:  sbatch --export=ALL,FFN_TYPE=swiglu cluster/pretrain.sbatch
#SBATCH -J dreams-pretrain
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:a100:8
#SBATCH --constraint=a100-80G   # 80 GB nodes (pax007/049/050/105/106), as model 2 used. Both 8-GPU runs on the 40 GB nodes died of GPU faults (pax051, pax052)
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --mem=740g
#SBATCH -t 2-00:00:00
#SBATCH --output=cluster/logs/%x-%j.out
#SBATCH --error=cluster/logs/%x-%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=<YOUR_TUFTS_EMAIL>   # fill in before running sbatch

module purge
module load uv/0.9.18
set -euo pipefail   # after module load: module scripts trip over -u
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
cd "$REPO"
nvidia-smi
df -H "$DREAMS_ROOT" | tail -1
echo "feed-forward type: ${FFN_TYPE:-relu}"
# Preflight: stops in about a minute if the install or the GPUs are wrong
uv run python -c "import torch, dreams; n = torch.cuda.device_count(); print('torch', torch.__version__, 'GPUs', n); assert n == 8"
# GPU health check: each of the 8 tasks claims its own GPU, as training will, and runs a matmul on it.
# A broken GPU fails here in seconds instead of after the 15-min data load (or never, as in job 8232045).
srun --export=ALL --kill-on-bad-exit=1 timeout 300 uv run python -c "
import os, torch
r = int(os.environ['SLURM_LOCALID'])
torch.cuda.set_device(r)
x = torch.randn(4096, 4096, device='cuda')
s = (x @ x).sum().item()
torch.cuda.synchronize()
print(f'GPU check: local rank {r}, {torch.cuda.get_device_name(r)}, ok', flush=True)
"

# --kill-on-bad-exit: if one task dies, Slurm ends the others at once, instead of
# them waiting 30 min for an NCCL timeout (job 8221057) or until the time limit (job 8232045)
srun --export=ALL --kill-on-bad-exit=1 uv run python dreams/training/train.py \
  --project_name "$RUNS_DIR/SSL" --job_key "full_$SLURM_JOB_ID" --run_name "full_$SLURM_JOB_ID" --no_wandb \
  --ffn_type "${FFN_TYPE:-relu}" \
  --train_regime pre-training \
  --dataset_pth "$DATA_DIR/GeMS_A/GeMS_A10.hdf5" \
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
