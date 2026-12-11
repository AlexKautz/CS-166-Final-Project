"""Per-spectrum and per-molecule tables for the eval: fold, molecule id, 11 RDKit properties, Morgan fps.

A "molecule" is the first InChIKey block (2D connectivity), as in MassSpecGym.
Writes spectra.csv, mols.csv and morgan2048_packed.npy into --out.
"""
import argparse
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs

from common import PROP_CALC, PROPS

RDLogger.DisableLog('rdApp.*')

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--out', required=True)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

with h5py.File(args.data, 'r') as f:
    dec = lambda col: np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f[col][:]])
    smiles, inchikey, fold = dec('smiles'), dec('INCHIKEY'), dec('fold')

key = np.array([k[:14] for k in inchikey])
uniq, first_idx, mol_idx = np.unique(key, return_index=True, return_inverse=True)
spectra = pd.DataFrame({'row': np.arange(len(key)), 'fold': fold, 'mol': mol_idx})

# a molecule must sit in a single fold (Murcko split); check rather than assume
folds_per_mol = spectra.groupby('mol')['fold'].nunique()
assert (folds_per_mol == 1).all(), f'{(folds_per_mol > 1).sum()} molecules appear in more than one fold'

recs, fps = [], []
for m, i in enumerate(first_idx):
    mol = Chem.MolFromSmiles(smiles[i])
    assert mol is not None, f'unparseable SMILES for molecule {uniq[m]}: {smiles[i]}'
    props = PROP_CALC.mol_to_props(mol)
    recs.append({'mol': m, 'key': uniq[m], 'smiles': smiles[i], 'fold': fold[i], **props})
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    arr = np.zeros(2048, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bv, arr)
    fps.append(np.packbits(arr))

mols = pd.DataFrame(recs)[['mol', 'key', 'smiles', 'fold'] + PROPS]
spectra.to_csv(out / 'spectra.csv', index=False)
mols.to_csv(out / 'mols.csv', index=False)
np.save(out / 'morgan2048_packed.npy', np.stack(fps))
print(f'{len(spectra)} spectra, {len(mols)} molecules')
print(spectra.groupby('fold').agg(spectra=('row', 'size'), molecules=('mol', 'nunique')))
