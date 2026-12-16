# Results analysis

**Question.** Does gating the feed-forward network make DreaMS better? The project changes one thing: the
feed-forward block of each transformer layer gets a gate (SwiGLU; see [`gated_changes.md`](gated_changes.md)).
To judge that change, three models are compared on the same downstream tests:

| # | Model | Name in the data files | What it is | Results |
|:---|:---|:---|:---|:---|
| 1 | Real DreaMS | `released_ssl` | the authors' released weights (`ssl_model.ckpt`) | done |
| 2 | Our trained DreaMS | `mine_372k` | the unchanged architecture, pre-trained by us | done |
| 2b | Our trained DreaMS at 227k | `clean_227k` | model 2's run, checkpoint at step 227,000 | **running** |
| 3 | Our trained DreaMS, gated | `gated_227k` | the same pipeline with the gated feed-forward network, checkpoint at step 227,000 (job 8244796) | **running** |

**Update 2026-12-16.** The gated run finished 48 hours at 295,560 steps, against 372,000 for model 2: the gated block
is about 20% slower per step. To compare architectures and not training lengths, the final report compares models
2b and 3 at the **same 227,000 steps**, where both runs saved a checkpoint and the learning rate is identical. The
evaluation of models 1, 2b and 3 was submitted on 2026-12-16 (see [`gated_changes.md`](gated_changes.md#evaluation-submitted-2026-12-16)).
The model 2 results below (372k steps) remain the check of our pipeline against the real model.

Each comparison answers a different question:

- **2 vs. 1** checks that our training pipeline reproduces the real model. Whatever gap it shows is the cost of
  "trained by us", and it must not be credited to or blamed on gating.
- **3 vs. 2b** is the effect of gating. Both models come from our pipeline and have the same number of steps, so
  this is the comparison that counts.
- **3 vs. 1** is context: how the gated model stands against the published one.

**Answer so far.**

| Test | Metric (direction) | 1 Real DreaMS | 2 Ours | 3 Ours, gated | 2 vs. 1 | 3 vs. 2b |
|:---|:---|:---|:---|:---|:---|:---|
| 1a Linear probe | mean norm. MAE (↓) | 0.0652 | 0.0662 | pending | worse (+1.5%) | pending |
| 1b Fine-tuning | mean norm. MAE (↓) | 0.0599 | 0.0593 | pending | no difference | pending |
| 2 Similarity | top-1 same molecule (↑) | 0.883 | 0.875 | pending | worse (−0.9%) | pending |
| 2 Similarity | Spearman, stratified (↑) | 0.676 | 0.669 | pending | no difference | pending |

- **2 vs. 1:** our model matches the real one after fine-tuning and is about 1% worse on frozen embeddings. The gap
  is small but outside the noise. Our pipeline reproduces DreaMS closely enough to serve as the baseline.
- **3 vs. 2b:** not known yet. The gated model is pre-trained (job 8244796), and the evaluation of models 1, 2b and 3
  is running (submitted 2026-12-16).

All numbers below come from the files in [`results/data/`](results/data/) and can be recomputed with:

```bash
uv run results/analyze_results.py      # from the root of this branch; needs only numpy and pandas
```

The script writes [`results/output/summary.md`](results/output/summary.md) with every table in full.

---

## 1. Pre-training

Models 1 and 2 have the same architecture (7 layers, 8 heads, d = 1024, 116 M parameters) and the same
hyper-parameters: batch 8 × 256, learning rate 1e-4 with the Noam schedule, 30% masking, 60 peaks, seed 3402.
Our run used 8 × A100 on the Tufts HPC cluster (job 7645801) and stopped at the 48-hour limit. Model 3 will use
the same data, hyper-parameters and pipeline as model 2, and differ only in the feed-forward block.

| | 1 Real DreaMS | 2 Ours | 2b Ours, 227k | 3 Ours, gated |
|:---|:---|:---|:---|:---|
| Checkpoint | `ssl_model.ckpt` | `last.ckpt` of job 7645801 | `epoch=19-step=227000.ckpt` of job 7645801 | `epoch=19-step=227000.ckpt` of job 8244796 |
| Feed-forward block | standard | standard | standard | gated (SwiGLU) |
| Parameters | 116.06 M | 116.06 M | 116.06 M | 116.04 M |
| Optimizer steps | 71,500 | 372,000 | 227,000 | 227,000 |
| Passes over GeMS-A10 | ≈ 6.4 | ≈ 33 | ≈ 20 | ≈ 20 |
| Learning rate at stop | 2.6e-5 | 1.2e-5 | 1.5e-5 | 1.5e-5 |
| Cumulative learning rate (Σ ηₜ) | 3.0 | 7.9 | pending | pending |
| Checkpoint chosen by | lowest validation loss (2.600) | last step (training loss 2.378 at step 371,000) | equal steps (training loss 2.426) | equal steps (training loss 2.405) |

- Our model trained 5.2× longer than the real one. Because the learning rate decays as 1/√step, the extra 300k
  steps were many small updates in the low-learning-rate tail, not a repeat of the early large ones.
- The losses of models 1 and 2 cannot be compared. The real model logged validation loss. Ours logged only training
  loss, which is computed with dropout on, on data seen up to 33 times. Its steady fall (2.426 at 227k → 2.378 at
  371k) says nothing about downstream quality, which is why the comparison is made on downstream tasks.
- A fair pre-training score for all of them is being computed (job 8367982): the validation loss of each checkpoint
  on the same ~233,000 held-out GeMS-A10 spectra (the validation split of both our runs), with identical masks.
  The real model's training split is unknown, so some of these spectra may have been in its training data.

Data: [`results/data/pretraining/`](results/data/pretraining/). These are the loss histories stored in the two
checkpoint files.

## 2. How the models are evaluated

The data is the MassSpecGym spectra (231k) with their Murcko-histogram train/validation split. The validation fold
has 45,185 spectra of 5,706 molecules, and no molecule appears in both folds. Every model is scored on 11 molecular
properties (logP, H-bond donors/acceptors, polar surface area, rotatable bonds, ring counts, Fsp3, QED, synthetic
accessibility, Bertz complexity).

| Test | What it measures | Metric (direction) |
|:---|:---|:---|
| **1a** Linear probe | How much property information the *frozen* embedding holds: ridge regression from embedding to the 11 properties | mean normalized MAE (↓) |
| **1b** Fine-tuning | How good a *starting point* the weights are: whole network trained 20 epochs, 3 seeds per backbone | mean normalized MAE (↓) |
| **2** Similarity | Whether spectra that look alike come from similar molecules: cosine similarity of embeddings vs. Tanimoto similarity of Morgan fingerprints | top-1 retrieval, AUC, Spearman (↑) |

**Statistics.**
- **Mean normalized MAE:** each property is min-max scaled to [0, 1], its MAE computed, and the 11 MAEs averaged.
- **Uncertainty, Tests 1a and 2:** a bootstrap over *molecules* (1000 replicates). Each replicate redraws molecules
  with replacement and keeps all their spectra, because spectra of one molecule are not independent.
- **Paired differences:** the same replicate is applied to both models before subtracting.
- **Uncertainty, Test 1b:** each seed is a pair (both backbones fine-tuned with that seed). The interval is a 95%
  t-interval over the 3 paired differences.
- **Decision rule:** a difference counts only if its 95% interval excludes 0.

**Two differences are reported.**
- **Δ vs. real** = model − `released_ssl`, for models 2 and 3.
- **Δ gating** = `gated_227k` − `clean_227k`, the effect of the change at equal steps.

## 3. Results

Model 3 cells read *pending* until the gated model is trained and evaluated.

### Test 1a: linear probe (frozen embeddings)

| Model | Mean norm. MAE [95% CI] | Δ vs. real [95% CI] | Δ gating [95% CI] | Verdict |
|:---|:---|:---|:---|:---|
| 1 Real DreaMS | 0.0652 [0.0638, 0.0666] | | | |
| 2 Ours | 0.0662 [0.0648, 0.0676] | +0.0010 [+0.0003, +0.0016] | | worse than real |
| 3 Ours, gated | pending | pending | pending | pending |

Ours is about 1.5% worse than the real model, a small but real gap.

### Test 1b: fine-tuning (whole network, 20 epochs, 3 seeds)

| Model | Mean norm. MAE (mean ± sd over seeds) | Δ vs. real [95% t-interval] | Δ gating [95% t-interval] | Verdict |
|:---|:---|:---|:---|:---|
| 1 Real DreaMS | 0.0599 ± 0.0003 | | | |
| 2 Ours | 0.0593 ± 0.0005 | −0.0006 [−0.0023, +0.0011] | | no difference from real |
| 3 Ours, gated | pending | pending | pending | pending |

None of the 11 properties differs between models 1 and 2 either (all per-property intervals include 0). After
fine-tuning, the frozen-test deficit disappears.

### Test 2: embedding similarity vs. molecular similarity

| Metric (all ↑) | 1 Real | 2 Ours | 3 Ours, gated | Δ ours vs. real [95% CI] | Verdict | Δ gating [95% CI] | Verdict |
|:---|:---|:---|:---|:---|:---|:---|:---|
| Top-1 neighbour is the same molecule | 0.883 | 0.875 | pending | −0.008 [−0.010, −0.006] | worse | pending | pending |
| Same-molecule AUC | 0.974 | 0.972 | pending | −0.0015 [−0.0026, −0.0006] | worse | pending | pending |
| Top-1 neighbour Tanimoto | 0.925 | 0.918 | pending | −0.006 [−0.008, −0.005] | worse | pending | pending |
| Top-1 Tanimoto, other molecules only | 0.322 | 0.321 | pending | −0.001 [−0.004, +0.002] | no difference | pending | pending |
| Spearman (cosine vs. Tanimoto), random pairs | 0.181 | 0.184 | pending | +0.002 [−0.004, +0.007] | no difference | pending | pending |
| Spearman, pairs stratified by Tanimoto | 0.676 | 0.669 | pending | −0.007 [−0.016, +0.004] | no difference | pending | pending |

Ours is slightly worse than the real model at recognizing *the same molecule*, but no different at ranking
*different* molecules by similarity.

Bin-by-bin cosine vs. Tanimoto: [`similarity_bins.csv`](results/data/evaluation/test2_similarity/similarity_bins.csv).

### Does training length matter? Earlier checkpoints of our run

Model 2 trained 5.2× longer than model 1, so the gap between them could come from training length. Earlier
checkpoints of our run test that.

| Checkpoint | Step | Probe MAE (↓) | Top-1 same mol. (↑) | Spearman strat. (↑) | Same-mol. AUC (↑) |
|:---|:---|:---|:---|:---|:---|
| 1 Real DreaMS | 71,500 | 0.0652 | 0.883 | 0.676 | 0.974 |
| Ours at 227k | 227,000 | 0.0663 | 0.877 | 0.671 | 0.973 |
| Ours at 304k | 304,000 | 0.0664 | 0.876 | 0.668 | 0.973 |
| Ours at 356k | 356,000 | 0.0663 | 0.875 | 0.671 | 0.972 |
| 2 Ours (372k) | 372,000 | 0.0662 | 0.875 | 0.669 | 0.972 |

Flat from 227k to 372k. Whatever separates our model from the real one happened before 227k steps, or comes from
differences between the two runs (for example how the checkpoint was chosen), not from the last 145k steps.

The data files hold one more reference model, `released_embedding` (the real model after supervised contrastive
fine-tuning). It saw labels, so it is not part of the three-way comparison. Its numbers are in
[`summary.md`](results/output/summary.md).

## 4. Interpretation

### 2 vs. 1: is our training a valid baseline?

Yes. After fine-tuning the two models tie. On frozen embeddings ours is about 1% worse, with intervals that exclude
0, and that gap does not move between 227k and 372k steps. Training 5.2× longer than the authors bought nothing
measurable on these tasks.

For the gated comparison this means:

- **Compare model 3 with model 2, not with model 1.** A gated model that scores 1% below the real one on the frozen
  tests would be level with our baseline, not worse because of gating.
- **Noise level.** In fine-tuning, seed-to-seed sd is ≈ 0.0003–0.0005 (about 0.5–1% of the metric). The ~5% gain
  SwiGLU gave in its original paper would be detectable. A 1% gain needs 3 seeds and paired intervals, as used here.

### 3 vs. 2: does gating help?

_Pending._ To be filled in from the Δ gating columns:

| Test | Δ gating | Verdict |
|:---|:---|:---|
| 1a Linear probe | pending | pending |
| 1b Fine-tuning | pending | pending |
| 2 Similarity (same molecule) | pending | pending |
| 2 Similarity (ranking different molecules) | pending | pending |

### Limitations

- One pre-training run per model.
- Models 1 and 2 differ in training length and in how the checkpoint was chosen, not only in who trained them.
- Model 3 trains like model 2, until the 48-hour limit, so its step count will be close to model 2's 372k but
  not equal. The flat trend above suggests a small mismatch at that length does not matter.
- 20 fine-tuning epochs, chosen to fit the cluster's time limit (a timing job measured 20 min per epoch), not the paper's schedule.
- Test 2 intervals were computed on the cluster from the 1024-d embeddings (≈ 6 GB), which are not stored here.
- Real-model fine-tune run seed 3407 timed out on a slow node and was rerun. Only the completed rerun is used.

## 5. Adding the gated results

The evaluation pipeline already writes one row per model, so model 3 goes through the same jobs as models 1 and 2.
The steps are in [`results/data/gated/README.md`](results/data/gated/README.md). After they are run:

1. `uv run results/analyze_results.py` picks up `clean_227k` and `gated_227k` automatically and reports them against
   `released_ssl` (Δ vs. real).
2. Δ gating (`gated_227k` − `clean_227k`) is not computed by the script yet. It needs the same paired bootstrap and
   paired t-interval with `clean_227k` as the reference.
3. Replace every *pending* in this document, including the pre-training table in section 1.

## 6. Data files

```
results/
├── analyze_results.py               statistics script (this document's numbers)
├── output/                          written by the script
│   ├── summary.md                   all tables in full
│   ├── test1a_probe_metrics_recomputed.csv
│   └── test1b_finetune_summary_recomputed.csv
└── data/
    ├── pretraining/
    │   ├── released_val_loss.csv                    validation loss stored in ssl_model.ckpt (every 500 steps)
    │   └── mine_train_loss_saved_checkpoints.csv    training loss at our 5 saved checkpoints
    ├── evaluation/
    │   ├── tables/
    │   │   ├── mols.csv          one row per molecule: SMILES, fold, the 11 property values
    │   │   └── spectra.csv       one row per spectrum: fold and molecule index
    │   ├── test1a_probe/
    │   │   ├── preds/probe_preds_<model>.npz   probe predictions on the 45,185 validation spectra
    │   │   ├── probe_metrics.csv               metrics + bootstrap CIs (cluster output)
    │   │   └── probe_alphas.csv                ridge penalty chosen per property
    │   ├── test1b_finetune/
    │   │   ├── finetune_metrics_per_run.csv    each run, with bootstrap CIs (cluster output)
    │   │   ├── finetune_metrics_summary.csv    mean ± sd over seeds (cluster output)
    │   │   └── runs/<model>_seed<seed>/        training_log.csv (loss and val MAE per epoch), run_info.json
    │   └── test2_similarity/
    │       ├── similarity_metrics.csv          metrics + bootstrap CIs (cluster output)
    │       └── similarity_bins.csv             mean cosine per Tanimoto bin
    └── gated/README.md                         placeholder for the gated model's results
```

**What the script recomputes and what it reads:**
- **Test 1a:** recomputed from the raw predictions. It matches the cluster's `probe_metrics.csv` to within 1e-12.
- **Test 1b:** the summary is rebuilt from the per-run results and matches `finetune_metrics_summary.csv`.
- **Test 2:** read as computed on the cluster.

The code that produced these files (embedding, probe, fine-tuning, similarity) is in `cluster/eval/` on the
[`cluster_fixes`](cluster_fixes.md) branch.
