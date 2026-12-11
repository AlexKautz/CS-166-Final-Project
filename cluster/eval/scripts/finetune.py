"""Test 1b: fine-tune one pre-trained backbone on the 11 molecular properties, then predict the val fold.

Same recipe as dreams/training/fine_tune.sh (mol_props): RegressionHead(head_depth=1, dropout=0), lr 3e-5,
weight decay 0, batch 64, 100 peaks, precursor intensity 1.1, fp64, MassSpecGym Murcko split.
It uses the repo's own classes. It differs from train.py only in the plumbing:
  * no checkpoints (train.py saves a ~2.8 GB fp64 checkpoint every 1000 steps and never at the very end);
    instead the final model's val predictions are written to preds_val.npz
  * per-epoch metrics go to a CSVLogger in --out_dir (no wandb)
  * --probe_batches N: time N train + N val batches, write timing.json, and stop (to choose --epochs)
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, Subset

import dreams.utils.data as du
import dreams.utils.dformats as dformats
from dreams.definitions import FOLD
from dreams.models.heads.heads import RegressionHead

from common import device_auto

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--backbone', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--seed', type=int, default=3407)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--precision', type=int, default=64)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--probe_batches', type=int, default=0)
    ap.add_argument('--smoke', action='store_true', help='local test: a few train batches, 256 val spectra')
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(args.seed)
    device = device_auto(args.precision) if args.device == 'auto' else args.device

    dformat = dformats.DataFormatA()
    spec_preproc = du.SpectrumPreprocessor(dformat=dformat, prec_intens=1.1, n_highest_peaks=100,
                                           precision=args.precision)
    msdata = du.MSData(Path(args.data), in_mem=True)
    dataset = msdata.to_torch_dataset(spec_preproc=spec_preproc, label='mol_props', dformat=dformat)
    folds = pd.Series(msdata.get_values(FOLD))
    dm = du.SplittedDataModule(dataset=dataset, split_mask=folds, batch_size=args.batch_size,
                               num_workers=args.workers, n_train_samples=None, seed=args.seed)

    model = RegressionHead(Path(args.backbone), args.lr, 0.0, sigmoid=False, out_dim=len(dataset.prop_calc),
                           mol_props_calc=dataset.prop_calc, head_depth=1, dropout=0.0)
    if args.precision == 64:
        model = model.double()


    class Timer(pl.Callback):
        def __init__(self, n):
            self.n, self.t = n, {}

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if batch_idx == 5:                       # skip warm-up batches
                self.t['train0'] = time.perf_counter()

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if batch_idx == self.n + 4:
                self.t['train'] = (time.perf_counter() - self.t['train0']) / self.n
                t0 = time.perf_counter()
                vl = dm.val_dataloader()
                pl_module.eval()
                with torch.no_grad():
                    for i, b in enumerate(vl):
                        if i == self.n:
                            break
                        pl_module(b['spec'].to(pl_module.device), b['charge'].to(pl_module.device))
                self.t['val'] = (time.perf_counter() - t0) / self.n
                trainer.should_stop = True


    callbacks = []
    if args.probe_batches:
        timer = Timer(args.probe_batches)
        callbacks.append(timer)

    trainer = pl.Trainer(
        max_epochs=1 if args.probe_batches else args.epochs, accelerator=device, devices=1,
        precision=args.precision, logger=CSVLogger(out, name='', version=''), enable_checkpointing=False,
        num_sanity_val_steps=0, val_check_interval=1.0, log_every_n_steps=50, callbacks=callbacks,
        limit_train_batches=4 if args.smoke else 1.0,
        limit_val_batches=0 if args.probe_batches else (2 if args.smoke else 1.0),
        enable_progress_bar=False,
    )
    t_start = time.time()
    trainer.fit(model, train_dataloaders=dm.train_dataloader(), val_dataloaders=dm.val_dataloader())

    if args.probe_batches:
        n_train = (folds == 'train').sum() / args.batch_size
        n_val = (folds == 'val').sum() / args.batch_size
        epoch_min = (timer.t['train'] * n_train + timer.t['val'] * n_val) / 60
        info = dict(device=device, gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
                    sec_per_train_batch=timer.t['train'], sec_per_val_batch=timer.t['val'],
                    train_spectra_per_sec=args.batch_size / timer.t['train'], est_minutes_per_epoch=epoch_min)
        (out / 'timing.json').write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2))
        return

    # predictions of the final model on the whole val fold, in hdf5 row order
    val_rows = np.flatnonzero(folds.to_numpy() == 'val')
    if args.smoke:
        val_rows = val_rows[:256]
    loader = DataLoader(Subset(dataset, val_rows), batch_size=256, shuffle=False, num_workers=args.workers)
    model.eval()
    preds = []
    with torch.no_grad():
        for b in loader:
            preds.append(model(b['spec'].to(model.device), b['charge'].to(model.device)).double().cpu().numpy())
    preds = np.concatenate(preds)
    assert len(preds) == len(val_rows) and np.isfinite(preds).all()
    np.savez(out / 'preds_val.npz', rows=val_rows, pred=preds)
    (out / 'done.json').write_text(json.dumps(dict(epochs=args.epochs, seed=args.seed, backbone=args.backbone,
                                                   minutes=(time.time() - t_start) / 60, device=device)))
    print(f'done in {(time.time() - t_start) / 60:.1f} min -> {out}/preds_val.npz')


if __name__ == '__main__':
    main()
