"""Pre-training validation score of several DreaMS checkpoints on one identical held-out set.

Rebuilds the validation split of our pre-training runs (jobs 7645801 and 8244796) exactly as
dreams/training/train.py does: same flags as cluster/pretrain.sbatch, seed_everything(3402),
the same dataset construction, then RandomSplitDataModule(val_frac=0.01). Both runs used this
code path and seed, so they held out the same ~233k GeMS-A10 spectra. The released model was
trained by its authors on a split we cannot reproduce, so some of these spectra may have been in
its training data.

Before each checkpoint the RNG is re-seeded, so every model sees the same batches, the same masked
peaks and the same retention-order pairs. Reported per checkpoint: the masked-peak losses and
accuracy, the retention-order (RO) loss, the checkpoint's own 'Val loss', and 'Val loss (w=0.2)',
which recombines the parts with the same RO weight (0.2, the paper's) for every model.

  uv run python cluster/eval/scripts/validate.py --dataset_pth GeMS_A10.hdf5 --out val.csv \
      --ckpt released=ssl_model.ckpt mine_227k=...ckpt gated_227k=...ckpt
"""
import argparse, hashlib, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_lightning import seed_everything

import dreams.utils.data as du
from dreams.models.dreams.dreams import DreaMS
from dreams.training.train_argparse import parse_args

torch.set_float32_matmul_precision('high')

# The pre-training flags of cluster/pretrain.sbatch that affect the data (paper hyper-parameters)
PRETRAIN_FLAGS = """
--train_regime pre-training
--train_objective mask_mz_hot --hot_mz_bin_size 0.05 --frac_masks 0.3
--mask_peaks --mask_intens_strategy intens_p --ret_order_loss_w 0.2
--dformat A --model DreaMS --max_peaks_n 60 --prec_intens 1.1
--n_layers 7 --n_heads 8 --d_peak 44 --d_fourier 980
--ff_peak_depth 1 --ff_fourier_depth 5 --ff_fourier_d 512 --ff_out_depth 1
--fourier_strategy lin_float_int --graphormer_mz_diffs --pre_norm
--no_transformer_bias --attn_mech dot-product
--dropout 0.1 --att_dropout 0.1 --residual_dropout 0.1 --ff_dropout 0.1
--lr 1e-4 --batch_size 256 --weight_decay 0 --n_warmup_steps 5000
--focal_loss_gamma 5 --mz_shift_aug_p 0.2 --mz_shift_aug_max 50
--ssl_probing_depth 0 --train_precision 32 --seed 3402
""".split()
RO_W = 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_pth', required=True)
    ap.add_argument('--ckpt', nargs='+', required=True, help='name=path, one per checkpoint')
    ap.add_argument('--out', required=True, help='results .csv (a .json with the split info is written next to it)')
    ap.add_argument('--n_samples', type=int, default=None, help='smoke tests only: use the first n spectra')
    ap.add_argument('--limit_val_batches', type=float, default=1.0, help='smoke tests only')
    ap.add_argument('--device', default='auto')
    cli = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')

    sys.argv = ['train.py', '--run_name', 'val', '--project_name', 'val', '--job_key', 'val', '--no_wandb',
                '--dataset_pth', cli.dataset_pth] + PRETRAIN_FLAGS
    if cli.n_samples:
        sys.argv += ['--n_samples', str(cli.n_samples)]
    args = parse_args()

    # --- identical to dreams/training/train.py up to the data module (same order of RNG use) ---
    seed_everything(args.seed)
    spec_preproc = du.SpectrumPreprocessor(
        dformat=args.dformat, prec_intens=args.prec_intens, n_highest_peaks=args.max_peaks_n,
        spec_entropy_cleaning=args.spec_entropy_cleaning, precision=args.train_precision,
        mz_shift_aug_p=args.mz_shift_aug_p, mz_shift_aug_max=args.mz_shift_aug_max
    )
    dataset = du.MaskedSpectraDataset(
        in_pth=args.dataset_pth, spec_preproc=spec_preproc, n_samples=args.n_samples, dformat=args.dformat,
        logger=logging.getLogger('validate'), ssl_objective=args.train_objective, deterministic_mask=args.deterministic_mask,
        frac_masks=args.frac_masks, mask_prec=args.mask_prec, mask_peaks=args.mask_peaks,
        mask_intens_strategy=args.mask_intens_strategy, ret_order_pairs=args.ret_order_loss_w != 0,
        acc_est_weight=args.acc_est_weight, lsh_weight=args.lsh_weight, mask_val=args.mask_val,
        bert801010_masking=args.bert801010_masking
    )
    data_module = du.RandomSplitDataModule(
        dataset=dataset, batch_size=args.batch_size, val_frac=args.val_frac, num_workers=args.num_workers_data,
        max_var_features=dataset.data[args.max_batch_var_features] if args.max_batch_var_features else None,
    )
    # --- end of the train.py copy ---

    val_idx = np.asarray(data_module.val_subset.indices)
    split = {
        'dataset': str(args.dataset_pth), 'n_dataset': len(dataset), 'n_val': len(val_idx),
        'n_val_batches': len(val_idx) // args.batch_size, 'seed': args.seed, 'val_frac': args.val_frac,
        'val_idx_sha256': hashlib.sha256(np.sort(val_idx).tobytes()).hexdigest(),
    }
    print('validation split:', json.dumps(split), flush=True)

    device = args.device if cli.device == 'auto' else cli.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

    rows = []
    for item in cli.ckpt:
        name, pth = item.split('=', 1)
        t0 = time.time()
        model = DreaMS.load_from_checkpoint(pth, map_location='cpu')
        ckpt = torch.load(pth, map_location='cpu')
        seed_everything(args.seed)  # same batches, masks and RO pairs for every model
        trainer = pl.Trainer(accelerator=device, devices=1, logger=False, enable_checkpointing=False,
                             enable_progress_bar=False, precision=args.train_precision,
                             limit_val_batches=cli.limit_val_batches)
        res = trainer.validate(model, dataloaders=data_module.val_dataloader(), verbose=False)[0]
        res = {k: float(v) for k, v in res.items()}
        s1, s2, ro = res['Val spec1 loss'], res['Val spec2 loss'], res['Val RO loss']
        row = {
            'model': name, 'global_step': ckpt.get('global_step'),
            'ffn_type': getattr(model.hparams['args'], 'ffn_type', 'relu'),
            'ckpt_ro_w': float(model.ret_order_loss_w),
            'val_loss_w0.2': (1 - RO_W) * (s1 + s2) / 2 + RO_W * ro,
            'val_loss_ckpt': res['Val loss'], 'masked_peak_loss': (s1 + s2) / 2,
            'spec1_accuracy': res['Val spec1 accuracy'], 'ro_loss': ro,
            'minutes': round((time.time() - t0) / 60, 2), 'ckpt': pth,
        }
        rows.append(row)
        print('RESULT', json.dumps(row), flush=True)
        pd.DataFrame(rows).to_csv(cli.out, index=False)  # written after every model

    Path(cli.out).with_suffix('.json').write_text(json.dumps({'split': split, 'results': rows}, indent=2))
    print(pd.DataFrame(rows)[['model', 'global_step', 'val_loss_w0.2', 'masked_peak_loss', 'spec1_accuracy',
                              'ro_loss', 'minutes']].to_string(index=False))


if __name__ == '__main__':
    main()
