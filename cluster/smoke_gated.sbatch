#!/bin/bash -l
# Smoke test of the gated (SwiGLU) feed-forward network: about 5 minutes on one GPU.
# It checks that the gated model trains, saves a checkpoint, and that the checkpoint loads in the evaluation code.
# It does not measure quality: it trains on 8 batches of the 50k-spectrum sample for 2 epochs.
# Submit from the repo root:  sbatch cluster/smoke_gated.sbatch
#SBATCH -J dreams-smoke-gated
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32g
#SBATCH -t 0-00:30:00
#SBATCH --output=cluster/logs/%x-%j.out
#SBATCH --error=cluster/logs/%x-%j.err

module purge
module load uv/0.9.18
set -euo pipefail   # after module load: module scripts trip over -u
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
cd "$REPO"
nvidia-smi
RUN=smoke_gated_$SLURM_JOB_ID
CKPT=$RUNS_DIR/SSL/$RUN/last.ckpt

echo "== 1. preflight: the install works, a GPU is visible, the code has the --ffn_type flag"
uv run python -c "
import torch, dreams
from dreams.models.dreams.layers import FeedForward
print('torch', torch.__version__, 'GPUs', torch.cuda.device_count(), 'dreams from', dreams.__file__)
assert torch.cuda.device_count() == 1
assert 'swiglu' in FeedForward.__doc__, 'this checkout has no gated feed-forward: is it the gated branch?'
"

echo "== 2. pre-train the gated model: paper settings, but 8 batches x 2 epochs"
srun --export=ALL uv run python dreams/training/train.py \
  --project_name "$RUNS_DIR/SSL" --job_key "$RUN" --run_name "$RUN" --no_wandb \
  --ffn_type swiglu \
  --train_regime pre-training \
  --dataset_pth "$DATA_DIR/GeMS_A/GeMS_A1_DreaMS_rand50k.hdf5" \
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
  --num_devices 1 --max_epochs 2 --overfit_batches 8 --log_every_n_steps 1

echo "== 3. the checkpoint records the gate"
uv run python -c "
import torch
c = torch.load('$CKPT', map_location='cpu')
ffn_type = c['hyper_parameters']['args'].ffn_type
gates = [k for k in c['state_dict'] if k.endswith('gate_proj.weight')]
n_params = sum(v.numel() for v in c['state_dict'].values())
print('ffn_type', ffn_type, '| gate matrices', len(gates), '| shape', tuple(c['state_dict'][gates[0]].shape), '| parameters', n_params)
assert ffn_type == 'swiglu' and len(gates) == 7
"

echo "== 4. the evaluation code loads the checkpoint and embeds spectra (every 500th MassSpecGym spectrum)"
uv run python cluster/eval/scripts/embed.py \
  --data "$DATA_DIR/auxiliary/MassSpecGym_MurckoHist_split.hdf5" \
  --ckpt "$CKPT" --kind ssl --stride 500 \
  --out "$RUNS_DIR/SSL/$RUN/emb_check.npz"

echo "== 5. clean up: the smoke checkpoint (1.3 GB) is not worth keeping"
rm "$CKPT"
ls -lh "$RUNS_DIR/SSL/$RUN"
echo "SMOKE TEST PASSED"
