"""Measure DreaMS throughput on this machine for the eval plan's timing table.

Inference: frozen SSL backbone, fp32, batch 64, 100 peaks + precursor.
Training:  backbone + 11-output linear head, forward+backward+Adam step, batch 64,
           fp64 on CPU (the paper's mol_props recipe; MPS has no fp64) and fp32 on MPS.
Prints spectra/second for each setting.
"""
import sys, time
import torch
from dreams.models.dreams.dreams import DreaMS

ckpt = sys.argv[1]
B, N_PEAKS = 64, 100


def fake_batch(dtype, device):
    g = torch.Generator().manual_seed(0)
    mz = torch.rand(B, N_PEAKS + 1, generator=g) * 950 + 50
    intens = torch.rand(B, N_PEAKS + 1, generator=g)
    intens[:, 0] = 1.1  # precursor token
    spec = torch.stack([mz, intens], dim=-1).to(dtype=dtype, device=device)
    charge = torch.ones(B, dtype=dtype, device=device)
    return spec, charge


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()


def bench(device, dtype, train, n_iter):
    model = DreaMS.load_from_checkpoint(ckpt, map_location='cpu').to(device=device, dtype=dtype)
    head = torch.nn.Linear(model.d_model, 11).to(device=device, dtype=dtype)
    spec, charge = fake_batch(dtype, device)
    if train:
        model.train()
        opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=3e-5)
    else:
        model.eval()

    def step():
        if train:
            out = head(model(spec, charge)[:, 0, :])
            loss = out.pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        else:
            with torch.no_grad():
                model(spec, charge)

    for _ in range(3):  # warm-up
        step()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        step()
    sync(device)
    dt = time.perf_counter() - t0
    return B * n_iter / dt


settings = [
    ('inference fp32', 'mps', torch.float32, False, 30),
    ('inference fp32', 'cpu', torch.float32, False, 10),
    ('train fp32', 'mps', torch.float32, True, 15),
    ('train fp64', 'cpu', torch.float64, True, 5),
]
for name, dev, dt, train, n in settings:
    if dev == 'mps' and not torch.backends.mps.is_available():
        print(f'{name} {dev}: MPS unavailable')
        continue
    try:
        print(f'{name:16s} {dev}: {bench(dev, dt, train, n):8.1f} spectra/s', flush=True)
    except Exception as e:
        print(f'{name:16s} {dev}: FAILED {type(e).__name__}: {e}', flush=True)
