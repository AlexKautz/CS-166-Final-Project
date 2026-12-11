# Testing plan: my pre-trained DreaMS vs. the released DreaMS

**Status:** draft for review, 2026-12-04. Nothing has been run yet.

## 1. The question

Is my own pre-trained checkpoint as good as the published DreaMS model? I'll use the two metrics from our group proposal (slide 9, "Expected outcomes"):

1. **Molecular property prediction.** How well each model predicts 11 molecular properties from a spectrum.
2. **Embedding quality.** Whether the cosine similarity between two spectra's embeddings tracks the Tanimoto (structural) similarity of their molecules.

This comparison also serves as a dry run of the evaluation pipeline the group will use for methods A, B and C.

## 2. The two models

I checked both checkpoint files. They have the **same architecture** (116 M parameters, identical layer names and shapes) and the **same training settings**: 8 GPUs × batch 256, lr 1e-4, 30% masking, 60 peaks, d_peak 44 + d_fourier 980, 7 layers, 8 heads, retention-order loss 0.2. The only real difference is how long each was trained:

| | Released `ssl_model.ckpt` | Mine (`..._job7645801_ep32_...`) |
| --- | --- | --- |
| Optimizer steps | **71,500** | **372,000** (5.2×) |
| Epochs over GeMS-A10 (≈11,250 steps each) | about 6.4 | about 33 |
| Spectra seen (steps × 2048) | about 146 M | about 762 M |
| How the checkpoint was chosen | best **validation** loss (2.600) | last step. The best **training** loss was 2.378. |

**This turns the question around.** I expected my model to be under-trained, but it has 5× *more* pre-training than the released one. So the real question is whether the extra ~26 passes over the same 24 M spectra helped, did nothing, or hurt. Repeated passes over the same data can over-fit to the pre-training task. My run only tracked training loss, so the downstream tests below are the only way to tell.

The two loss numbers in the table can't be compared directly: one is validation loss, the other is training loss with dropout on. The report won't compare them.

**Reference only:** the released `embedding_model.ckpt` is the SSL model *plus* contrastive fine-tuning on structure. It isn't a fair competitor, but it's included in Test 2 as an "upper bound" line.

## 3. Data

`MassSpecGym_MurckoHist_split.hdf5`, which is already downloaded (556 MB). It has 231,104 labelled spectra with SMILES:

- `train` fold: 185,919 spectra
- `val` fold: 45,185 spectra

The folds are split by **molecular scaffold** (Murcko histogram), so the val molecules are structurally unlike the train molecules. The file has no `test` fold. To avoid reporting a number that was also used to pick a model, every Test 1 result is taken at the **last epoch**, not at the best val epoch.

## 4. Test 1: molecular property prediction

There are 11 RDKit properties, the same ones the paper uses: LogP, H-bond acceptors, H-bond donors, polar surface area, rotatable bonds, aromatic rings, aliphatic rings, Fraction sp3 carbon, QED, synthetic accessibility and Bertz complexity. The targets are min-max normalized, as in `MolPropertyCalculator`.

### 1a. Linear probe (frozen backbone). Cheap, and the cleanest test of the representation.
- Embed every spectrum with each frozen SSL model: the 1024-d precursor-token output, with 100 peaks as in the paper's fine-tuning.
- Fit a ridge regression per model on `train` embeddings → properties. Pick α by 5-fold CV on `train` only.
- Report on `val`: MAE per property (in real units, e.g. rings or Å²), R² per property, and mean normalized MAE.
- **Uncertainty:** a 95% bootstrap CI, resampling val *molecules* (InChIKey) 1,000 times, plus a paired bootstrap of the difference (mine − released).

### 1b. Full fine-tuning (the paper's recipe). The number the paper and slides refer to.
- Exactly `fine_tune.sh`: `--train_objective mol_props --lr 3e-5 --batch_size 64 --head_depth 1 --max_peaks_n 100 --prec_intens 1.1 --train_precision 64 --dropout` (default), with `--no_wandb`.
- **Same budget for both:** the paper ran 103 epochs on 8 GPUs, which is too expensive here. I'll first run a ~15 min timing job on 1 A100, then pick a fixed epoch count *E* so that one run takes ≤ 24 h (my rough estimate is 10-20 epochs). Both models get the same *E*.
- **3 seeds per model** (3407, 3408, 3409), so 6 runs total. That's 6 × 1 A100 for up to 24 h, submitted as one Slurm array. Seeds matter because the slides flag that real effects may be only about 5%.
- Report: val MAE per property at the final epoch, as mean ± std over seeds, plus the val-loss curves for both models.

## 5. Test 2: embedding similarity vs. structural similarity

Zero-shot: there's no training, just the frozen embeddings from Test 1a, on the **val** fold.

- **Structure similarity:** Tanimoto on Morgan fingerprints (radius 2, 2048 bits) from the SMILES.
- **Embedding similarity:** cosine between the 1024-d embeddings.
- **Pairs:**
  - 1 M random spectrum pairs from *different* molecules (InChIKey). Most random pairs are dissimilar, so I'll also use…
  - a **Tanimoto-stratified** sample: an equal number of pairs in each Tanimoto bin (0-0.1, …, 0.9-1.0), so similar molecules count as much as dissimilar ones.
  - **same-molecule pairs** (different spectra, same InChIKey), reported separately.
- **Metrics:**
  - Spearman ρ between cosine and Tanimoto, on random and on stratified pairs. This is the main Test 2 number.
  - **Retrieval:** for each val spectrum, find its nearest neighbour by cosine (excluding itself) and report (i) the mean Tanimoto of that neighbour to the query, and (ii) the % of queries whose neighbour is the *same molecule*.
  - A plot of mean cosine per Tanimoto bin for each model. A steeper, more monotone curve is better.
- **Uncertainty:** a bootstrap over molecules, as in 1a.

## 6. What counts as "as good"

For each headline number (mean normalized MAE in 1a and 1b, Spearman ρ, top-1 Tanimoto):

- **As good:** the 95% CI of the difference (mine − released) includes 0, or for 1b the means are within one seed-std.
- **Better / worse:** the CI excludes 0 in either direction.

I'll report what the numbers say, including if the result is mixed, e.g. better embeddings but worse property prediction.

## 7. Where things run: all on the Mac, or all on the cluster

All of the testing runs in **one place**, either the Mac or the Tufts cluster. The **LaTeX PDF is always built on the Mac**, since `pdflatex` is installed there. If the tests run on the cluster, only the small results files (CSVs and plots) get copied back.

### Measured speeds

| | Mac (M1 Max) | Cluster (1 × A100) |
| --- | --- | --- |
| Embedding (forward only, fp32, 100 peaks) | **252 spectra/s** (MPS) | ~950 spectra/s |
| Fine-tuning, paper recipe (fp64) | **5.3 spectra/s** (CPU only, because MPS can't do fp64) | ~250 spectra/s |
| Fine-tuning in fp32 instead | **59 spectra/s** (MPS) | ~320 spectra/s |

The Mac numbers were measured on 2026-12-04 with `scripts/bench_mac.py`, running the real model on synthetic batches of 64. The cluster numbers are **estimates**. They come from your pre-training job, which ran at 2.13 steps/s, or about 545 spectra/s per A100 at 60 peaks in fp32. I adjusted that for 100 peaks and for fp64. Treat both columns as ±50%.

### Time per test

| Test | Mac | Cluster |
| --- | --- | --- |
| **Setup**: copy files | ~5 min (download your 3 older checkpoints, 3.9 GB, only if decision 3 = yes) | ~5 min (upload the dataset and 2 released checkpoints, 3.1 GB) |
| **Embeddings**, 3 models (released SSL, mine, `embedding_model`) × 231 k spectra | ~1 h | ~15 min |
| + your 3 older checkpoints (decision 3) | +1 h | +15 min |
| **Test 1a** linear probe: fingerprints, properties, ridge + CV, bootstrap | ~15 min | ~15 min (CPU job) |
| **Test 2** cosine vs. Tanimoto, retrieval, bootstrap | ~10 min | ~10 min (CPU job) |
| **Test 1b** fine-tuning, per epoch, one run | **~10.5 h** fp64 / **~56 min** fp32 | ~14 min fp64 |
| 1b: 10 epochs × 2 models × 3 seeds, paper's fp64 | ✗ ~630 h (~26 days) | **~2.5 h** wall-clock (6 GPUs in parallel, ~85 GPU-h) |
| 1b: 10 epochs × 2 models × 3 seeds, fp32 | ~56 h (~2.3 days, one run at a time, Mac busy) | ~2 h wall-clock |
| 1b: 10 epochs × 2 models × **1 seed**, fp32 | ~19 h | ~2 h |
| 1b: the paper's full 103 epochs × 2 models × 3 seeds, fp64 | ✗ not feasible | ~24 h wall-clock (~145 GPU-h) |
| **Queue wait** before jobs start | none | unknown. Your 8-GPU job waited 14 h. 1-GPU jobs usually start sooner, but there's no guarantee. |
| **Report**: copy results back, build the LaTeX PDF | ~10 min (Mac) | ~10 min (Mac) |

### Totals

| Plan | Mac | Cluster |
| --- | --- | --- |
| Tests 1a + 2 only (no fine-tuning) | ~1.5-2.5 h | ~1 h + queue |
| + 1b, fp32, 10 epochs, 3 seeds | ~2.5 days | ~3 h + queue |
| + 1b, fp64 (paper's precision), 10 epochs, 3 seeds | ✗ | ~3.5 h + queue |
| + 1b, the paper's full 103 epochs | ✗ | ~1 day + queue |

**What this means:**
- **Tests 1a and 2 fit comfortably on the Mac.**
- **Test 1b only fits on the Mac in fp32.** Running in fp32 changes the paper's recipe, though it changes it the same way for both models, so the comparison stays fair. Even then the Mac is tied up for about a day, or about 2.5 days with 3 seeds.
- **On the cluster, 1b runs in the paper's fp64 and finishes in a few hours**, once the jobs get through the queue.

The fp64 estimates for the A100 are the shakiest numbers in this table. On the cluster I'd run the 15-minute timing probe first (section 4, 1b) and only then fix *E*.

> **Correction (2026-12-04):** `train.py` turns on TF32 fast math (`set_float32_matmul_precision('high')`), so your pre-training speed already includes TF32. fp64 gets no such boost on an A100: 19.5 TFLOPS versus 156 for TF32. That means fine-tuning could be **2-4× slower** than the ~250 spectra/s above, roughly 30-55 min per epoch. The timing probe (`3_finetune_timing.sbatch`) measures the real number, and *E* is chosen from it.

If the tests run on the cluster: scratch is at 30 / 100 GB, so the extra 3.1 GB is fine.

The code is in `cluster/eval/` (`scripts/`, `slurm/`); outputs (`emb/`, `results/` CSVs, `finetune/`) go to `$EVAL_OUT` on scratch (see `cluster/README.md`).

**Report outline:** summary verdict → setup (the model table above) → Test 1a → Test 1b → Test 2 → caveats → reproduction commands.

## 8. Caveats to state in the report

- **Only one pre-training run per model**, so this compares two checkpoints, not two training recipes. Seeds in 1b only capture fine-tuning noise.
- **1b uses a shorter fine-tune than the paper**, so absolute MAEs won't match the paper's figures. The comparison is still fair because both models get the same budget.
- **The released model was chosen on validation loss.** Mine is simply the last step.
- **MassSpecGym spectra may overlap GeMS pre-training spectra** (both draw from public repositories). If they do, it affects both models equally.

## 9. Decisions for you

0. **Mac or cluster?** See the tables in section 7. Everything runs in one place, and the PDF is built on the Mac either way.
1. **Fine-tune budget (1b):** 3 seeds × 2 models at ≤ 24 h each on 1 A100 is my default. The alternatives are 1 seed per model (cheaper, weaker conclusions) or skipping 1b and relying on the linear probe.
2. **Include `embedding_model` as a reference line in Test 2?** My default is yes, clearly labelled as not a fair competitor.
3. **Compare older checkpoints of mine too?** Scratch still has step 227k, 304k and 356k. Adding them to 1a and Test 2 is cheap and would show whether more training kept helping. My default is yes, for 1a and 2 only.
