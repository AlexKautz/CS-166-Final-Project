# Tour of the `cluster_fixes` branch

[`cluster_fixes`](https://github.com/AlexKautz/CS-166-Final-Project/tree/cluster_fixes) is upstream DreaMS
([`base_main`](https://github.com/AlexKautz/CS-166-Final-Project/tree/base_main)) plus what it took to pre-train and
evaluate DreaMS on the Tufts HPC cluster. It has two parts:

1. **Three small fixes to the DreaMS code** (4 files, about 20 lines). Without the first two, training does not run.
2. **A new `cluster/` folder** with the Slurm jobs for pre-training and for the evaluation in
   [`results_analysis.md`](results_analysis.md).

To see the full diff yourself, follow [Reviewing code](README.md#reviewing-code) in the README, or run:

```bash
git diff base_main...cluster_fixes --stat
```

---

## Part 1: fixes to the DreaMS code

### Fix 1: pre-training crashed at the first batch ([`dreams/utils/spectra.py`](https://github.com/AlexKautz/CS-166-Final-Project/blob/cluster_fixes/dreams/utils/spectra.py), `to_classes`)

The masked-peak objective (`--train_objective mask_mz_hot`) turns each m/z into a one-hot class. Its helper
`to_hot` calls `to_classes(..., return_num_classes=True)` and expects two values back. Upstream, the lines that
return them were commented out, so every pre-training run stopped with *"too many values to unpack"*. The fix
restores them:

```python
if return_num_classes:
    return classes, num_classes + len(special_vals)
return classes
```

### Fix 2: `--n_samples` crashed in fine-tuning ([`dreams/utils/data.py`](https://github.com/AlexKautz/CS-166-Final-Project/blob/cluster_fixes/dreams/utils/data.py), `SplittedDataModule`)

Sub-sampling the training set called `random.seed(seed.seed)` on what is already an integer. Changed to
`random.seed(seed)`.

### Fix 3: choose the device, including Apple GPUs ([`train.py`](https://github.com/AlexKautz/CS-166-Final-Project/blob/cluster_fixes/dreams/training/train.py), [`train_argparse.py`](https://github.com/AlexKautz/CS-166-Final-Project/blob/cluster_fixes/dreams/training/train_argparse.py), `spectra.py`)

Upstream picks CUDA or CPU. The new flag `--device auto|cuda|mps|cpu` (default `auto`) picks CUDA if present,
then Apple's MPS (unless `--train_precision 64`, since MPS has no float64), then CPU. On the cluster it behaves
exactly like upstream (CUDA). On a Mac it allows quick smoke tests on the GPU, about 4× faster than the CPU.
Supporting changes:

- `train.py`: no multi-GPU DDP strategy on MPS (not supported there).
- `spectra.py`: `to_hot` / `from_hot` fall back to float32 on MPS.

---

## Part 2: the `cluster/` folder

```
cluster/
├── README.md          how to submit; table of all path variables
├── env.sh             every path in one place (sourced by all jobs)
├── pretrain.sbatch    full pre-training, paper settings (our job 7645801)
├── logs/              Slurm .out/.err files (not tracked)
└── eval/
    ├── scripts/       Python: embeddings, probe, similarity, fine-tuning, scoring
    └── slurm/         jobs 1–5 and models.sh (which checkpoints to compare)
```

### Paths: [`cluster/env.sh`](https://github.com/AlexKautz/CS-166-Final-Project/blob/cluster_fixes/cluster/env.sh)

Code runs from the checkout of this repository, and large files live on scratch. Every job sources `env.sh`, so
each path is set once and can be overridden at submit time
(`sbatch --export=ALL,EVAL_OUT=/somewhere ...`):

| Variable | Default |
|:---|:---|
| `REPO` | this checkout (found from the folder you submit from) |
| `DREAMS_ROOT` | `/cluster/scratch/$USER/DreaMS` |
| `DATA_DIR` | `$DREAMS_ROOT/datasets/GeMS/data` |
| `RUNS_DIR` | `$DREAMS_ROOT/runs` |
| `PRETRAINED_DIR` | `$REPO/dreams/models/pretrained` |

It also sets `HF_HUB_OFFLINE=1`, because compute nodes have no internet. Submit every job **from the repository
root**, e.g. `sbatch cluster/pretrain.sbatch`.

### Pre-training: [`cluster/pretrain.sbatch`](https://github.com/AlexKautz/CS-166-Final-Project/blob/cluster_fixes/cluster/pretrain.sbatch)

These are the exact settings of our 372k-step run.

**Resources:**
- one node with 8 × A100, one task per GPU (Lightning DDP);
- 740 GB RAM, because GeMS-A10 is loaded fully into memory;
- 48 h, the cluster maximum and the paper's training time.

**What the job does:**
1. A one-minute preflight check stops the job early if the install or the GPU count is wrong.
2. It runs `dreams/training/train.py` with the paper's hyper-parameters: 7 layers, 8 heads, d_peak 44 + d_fourier
   980, lr 1e-4, batch 256 per GPU, 30% masking, retention-order loss 0.2, seed 3402.
3. `--no_wandb` is always on, because the default Weights & Biases project belongs to the DreaMS authors.
4. Checkpoints go to `$RUNS_DIR/SSL/full_<jobid>/`, keeping the 5 best (`--save_top_k 5`).

**Things to know:**
- There is no `--max_steps`: the run simply hits the 48 h limit (status TIMEOUT), and `last.ckpt` is the result.
- Pre-training cannot resume from a checkpoint.

### Evaluation: [`cluster/eval/`](https://github.com/AlexKautz/CS-166-Final-Project/tree/cluster_fixes/cluster/eval)

[`models.sh`](https://github.com/AlexKautz/CS-166-Final-Project/blob/cluster_fixes/cluster/eval/slurm/models.sh)
lists the checkpoints (`name|kind|path`) and the backbones to fine-tune. Adding a model to the comparison means
adding one line here. The jobs then run in order:

| Job | Resources | Script(s) | Produces |
|:---|:---|:---|:---|
| `1_embed.sbatch` | 1 A100, 3 h limit | `embed.py` | 1024-d embedding of all 231k MassSpecGym spectra, per model (`emb/<name>.npz`) |
| `2_analysis.sbatch` | CPU, 4 h limit | `mol_table.py`, `probe.py`, `similarity.py` | molecule table and fingerprints; **Test 1a** linear probe; **Test 2** cosine vs. Tanimoto |
| `3_finetune_timing.sbatch` | 1 A100, ~15 min (30 min limit) | `finetune.py --probe_batches 100` | time per epoch, to choose the epoch count |
| `4_finetune.sbatch` | job array 0–5, 1 A100 each | `finetune.py` | **Test 1b**: 2 backbones × 3 seeds, set `EPOCHS` at submit |
| `5_finetune_metrics.sbatch` | CPU | `finetune_metrics.py` | scores all fine-tune runs, paired by seed |

The scripts in [`eval/scripts/`](https://github.com/AlexKautz/CS-166-Final-Project/tree/cluster_fixes/cluster/eval/scripts):

- `common.py`: shared statistics. Properties are min-max normalized; the bootstrap is over molecules; differences
  are paired against `released_ssl`. The same code is copied into `results/analyze_results.py` on `project_info`.
- `embed.py`: loads a checkpoint (SSL or contrastive) and saves the precursor-token embedding of every spectrum.
- `mol_table.py`: one row per molecule (SMILES, fold, 11 RDKit properties) and packed Morgan fingerprints.
- `probe.py`: ridge regression per property; alpha chosen by 5-fold cross-validation grouped by molecule.
- `similarity.py`: top-1 retrieval, same-molecule AUC, and Spearman of cosine vs. Tanimoto (random and stratified pairs).
- `finetune.py`: fine-tunes a backbone with a `RegressionHead` on the 11 properties (fp64) and saves validation predictions.
- `finetune_metrics.py`: turns the saved predictions into `finetune_metrics_per_run.csv` and `_summary.csv`.
- `bench_mac.py`: measures DreaMS speed (spectra per second, inference and training) on the local machine; used to plan the cluster time budget.

**Typical submission** (from the repository root):

```bash
sbatch cluster/eval/slurm/1_embed.sbatch
sbatch --dependency=afterok:<embed job id> cluster/eval/slurm/2_analysis.sbatch
sbatch cluster/eval/slurm/3_finetune_timing.sbatch
sbatch --export=ALL,EPOCHS=20 -t 0-09:00:00 cluster/eval/slurm/4_finetune.sbatch
sbatch --dependency=afterok:<finetune array id> cluster/eval/slurm/5_finetune_metrics.sbatch
```

---

## Before running anything

1. Replace `<YOUR_TUFTS_EMAIL>` in the `.sbatch` files (or delete the `--mail-*` lines). Personal addresses are kept out of this public repository on purpose.
2. Put the data and checkpoints where `env.sh` expects them, or override the variables.
3. Pass `--no_wandb` to any training command you add.

**Lessons from running it:**
- A job that depends (`afterok`) on a job that finished long ago fails with "Job dependency problem". Depend only on jobs still in the queue.
- One fine-tune task ran out of time on a slow node. Raise `-t` or exclude that node.
