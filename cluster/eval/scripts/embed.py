"""Embed MassSpecGym spectra with one frozen model.

--kind ssl:          a pre-trained DreaMS checkpoint; embedding = precursor-token output of the last layer (1024-d)
--kind contrastive:  the released embedding_model.ckpt (ContrastiveHead); embedding = its output (1024-d)
Preprocessing as in dreams.api: DataFormatA, 100 highest peaks, precursor intensity 1.1.
Writes an .npz with `emb` (n, 1024 float32) and `rows` (hdf5 row of each embedding).
"""
import argparse, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import dreams.utils.data as du
import dreams.utils.dformats as dformats
from dreams.definitions import SPECTRUM
from dreams.models.dreams.dreams import DreaMS
from dreams.models.heads.heads import ContrastiveHead
from dreams.api import PreTrainedModel

from common import device_auto

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--kind', choices=['ssl', 'contrastive'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stride', type=int, default=1, help='embed every k-th spectrum (smoke tests)')
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()

    device = device_auto() if args.device == 'auto' else args.device
    t0 = time.time()
    if args.kind == 'ssl':
        model = DreaMS.load_from_checkpoint(args.ckpt, map_location='cpu')
        model = PreTrainedModel.remove_unused_backbone_parameters(model)
        embed = lambda s: model(s)[:, 0, :]
    else:
        # backbone weights come from dreams/models/pretrained/ssl_model.ckpt, as in dreams.api
        model = PreTrainedModel.from_ckpt(Path(args.ckpt), ContrastiveHead, n_highest_peaks=100).model
        embed = lambda s: model(s)
    model = model.to(device=device, dtype=torch.float32).eval()

    msdata = du.MSData.load(Path(args.data), mode='r')
    spec_preproc = du.SpectrumPreprocessor(dformat=dformats.DataFormatA(), n_highest_peaks=100)
    dataset = msdata.to_torch_dataset(spec_preproc)
    rows = np.arange(0, len(dataset), args.stride)
    loader = DataLoader(Subset(dataset, rows), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    out = np.zeros((len(rows), model.backbone.d_model if args.kind == 'contrastive' else model.d_model), dtype=np.float32)
    i = 0
    with torch.inference_mode():
        for batch in loader:
            e = embed(batch[SPECTRUM].to(device=device, dtype=torch.float32)).float().cpu().numpy()
            out[i:i + len(e)] = e
            i += len(e)
    assert i == len(rows)
    assert np.isfinite(out).all(), 'non-finite embeddings'

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, emb=out, rows=rows)
    print(f'{args.ckpt}: {len(rows)} spectra -> {args.out} on {device} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
