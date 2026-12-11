# Results analysis

**Question.** Does more pre-training make DreaMS better? We pre-trained DreaMS ourselves for 372,000 steps, 5.2× the
released model's 71,500, and compared the two on downstream tasks. This comparison also fixes the baseline, the
noise level and the training budget for the Method B (gated) variants, whose results will go in the last section.

**Answer.** No. After fine-tuning, the two models tie. On frozen embeddings ours is about 1% worse: the gap is small
but outside the noise. It is already there at 227k steps and does not change up to 372k.

All numbers below come from the files in [`results/data/`](results/data/) and can be recomputed with:

```bash
uv run results/analyze_results.py      # from the root of this branch; needs only numpy and pandas
```

The script writes [`results/output/summary.md`](results/output/summary.md) with every table in full.

---

## 1. Pre-training

Both models have the same architecture (7 layers, 8 heads, d = 1024, 116 M parameters) and the same
hyper-parameters: batch 8 × 256, learning rate 1e-4 with the Noam schedule, 30% masking, 60 peaks, seed 3402.
Our run used 8 × A100 on the Tufts HPC cluster (job 7645801) and stopped at the 48-hour limit.

| | Released (`ssl_model.ckpt`) | Ours (`last.ckpt`) | Ratio |
|:---|:---|:---|:---|
| Optimizer steps | 71,500 | 372,000 | 5.2× |
| Passes over GeMS-A10 | ≈ 6.4 | ≈ 33 | 5.2× |
| Learning rate at stop | 2.6e-5 | 1.2e-5 | 0.44× |
| Cumulative learning rate (Σ ηₜ) | 3.0 | 7.9 | 2.6× |
| Checkpoint chosen by | lowest validation loss (2.600) | last step (training loss 2.378 at step 371,000) | |

- Because the learning rate decays as 1/√step, the extra 300k steps were many small updates in the low-learning-rate
  tail, not a repeat of the early large ones.
- The losses cannot be compared. The released model logged validation loss. Ours logged only training loss, which
  is computed with dropout on, on data seen up to 33 times. Its steady fall (2.426 at 227k → 2.378 at 371k) says
  nothing about downstream quality, which is why the comparison is made on downstream tasks.

Data: [`results/data/pretraining/`](results/data/pretraining/). These are the loss histories stored in the two
checkpoint files.

## 2. How the models were evaluated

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
- **Paired differences:** model − released, with the same replicate applied to both models before subtracting.
- **Uncertainty, Test 1b:** each seed is a pair (both backbones fine-tuned with that seed). The interval is a 95%
  t-interval over the 3 paired differences.
- **Decision rule:** a difference counts only if its 95% interval excludes 0.

**Hypotheses, stated before the results.**
- **H1, more training helps:** ours is better, and it improves from 227k to 372k.
- **H0, saturation:** no difference, flat trend.
- **H2, over-specialization:** ours is worse on some tests, possibly frozen tests worse while fine-tuning recovers.

Reference lines:
- **released_embedding** is the released model after supervised contrastive fine-tuning. It saw labels, so it is
  not a fair competitor.
- **mine_227k / 304k / 356k** are earlier checkpoints of our run, which show the trend.

## 3. Results

### Test 1a: linear probe (frozen embeddings)

| Model | Mean norm. MAE [95% CI] | Δ vs. released [95% CI] | Verdict |
|:---|:---|:---|:---|
| released_ssl | 0.0652 [0.0638, 0.0666] | | |
| mine_372k | 0.0662 [0.0648, 0.0676] | +0.0010 [+0.0003, +0.0016] | worse |
| released_embedding | 0.0690 [0.0676, 0.0704] | +0.0038 [+0.0031, +0.0045] | worse |

Ours is about 1.5% worse, a small but real gap. The contrastively fine-tuned released_embedding is the worst here:
supervised fine-tuning reshaped the space for retrieval, not for linear read-out of properties.

### Test 1b: fine-tuning (whole network, 20 epochs, 3 seeds)

| Model | Mean norm. MAE (mean ± sd over seeds) | Δ vs. released [95% t-interval] | Verdict |
|:---|:---|:---|:---|
| released_ssl | 0.0599 ± 0.0003 | | |
| mine_372k | 0.0593 ± 0.0005 | −0.0006 [−0.0023, +0.0011] | no difference |

None of the 11 properties differs either (all per-property intervals include 0). After fine-tuning, the frozen-test
deficit disappears.

### Test 2: embedding similarity vs. molecular similarity

| Metric | released_ssl | mine_372k | Δ [95% CI] | Verdict |
|:---|:---|:---|:---|:---|
| Top-1 neighbour is the same molecule | 0.883 | 0.875 | −0.008 [−0.010, −0.006] | worse |
| Same-molecule AUC | 0.974 | 0.972 | −0.0015 [−0.0026, −0.0006] | worse |
| Top-1 neighbour Tanimoto | 0.925 | 0.918 | −0.006 [−0.008, −0.005] | worse |
| Top-1 Tanimoto, other molecules only | 0.322 | 0.321 | −0.001 [−0.004, +0.002] | no difference |
| Spearman (cosine vs. Tanimoto), random pairs | 0.181 | 0.184 | +0.002 [−0.004, +0.007] | no difference |
| Spearman, pairs stratified by Tanimoto | 0.676 | 0.669 | −0.007 [−0.016, +0.004] | no difference |

Ours is slightly worse at recognizing *the same molecule*, but no different at ranking *different* molecules by
similarity. released_embedding is best at retrieval (top-1 same molecule 0.899) but much worse on random-pair
Spearman (0.10). Contrastive training sharpens near neighbours at the cost of the global layout.

Bin-by-bin cosine vs. Tanimoto: [`similarity_bins.csv`](results/data/evaluation/test2_similarity/similarity_bins.csv).

### Trend over our checkpoints

| Checkpoint | Step | Probe MAE (↓) | Top-1 same mol. (↑) | Spearman strat. (↑) | Same-mol. AUC (↑) |
|:---|:---|:---|:---|:---|:---|
| released_ssl | 71,500 | 0.0652 | 0.883 | 0.676 | 0.974 |
| mine_227k | 227,000 | 0.0663 | 0.877 | 0.671 | 0.973 |
| mine_304k | 304,000 | 0.0664 | 0.876 | 0.668 | 0.973 |
| mine_356k | 356,000 | 0.0663 | 0.875 | 0.671 | 0.972 |
| mine_372k | 372,000 | 0.0662 | 0.875 | 0.669 | 0.972 |

Flat from 227k to 372k. Whatever separates our model from the released one happened before 227k steps, or comes
from differences between the two runs (for example how the checkpoint was chosen), not from training length.

## 4. Interpretation

| Hypothesis | Prediction | Observed | Supported? |
|:---|:---|:---|:---|
| H1 more training helps | better, improving trend | not better anywhere; flat trend | no |
| H0 saturation | no difference, flat | fine-tuning and similarity ranking: no difference; flat trend | **mostly** |
| H2 over-specialization | worse, worsening trend | frozen tests ~1% worse, but trend flat | slightly |

**Conclusion.** Pre-training past ≈ 70k steps buys nothing measurable on these tasks. The best-supported reading is
H0 with a slight H2 tilt.

**What this means for Method B.**
- **Training budget:** compare variants at the released model's budget (≈ 71.5k steps, about 10 h on 8 × A100), not
  at 372k. Longer training adds cost without adding signal.
- **Fair reference:** compare against our own base run at the same budget, so the comparison does not mix the method
  with run differences.
- **Noise level:** in fine-tuning, seed-to-seed sd is ≈ 0.0003–0.0005 (about 0.5–1% of the metric). The ~5% gain
  SwiGLU gave in its original paper would be detectable. A 1% gain needs 3 seeds and paired intervals, as used here.

**Limitations.**
- One pre-training run per length.
- 20 fine-tuning epochs, chosen to fit the cluster's time limit (a timing job measured 20 min per epoch), not the paper's schedule.
- Test 2 intervals were computed on the cluster from the 1024-d embeddings (≈ 6 GB), which are not stored here.
- Released fine-tune run seed 3407 timed out on a slow node and was rerun. Only the completed rerun is used.

## 5. Method B (gated) results: pending

The gated variants have not been trained yet (see [`gated_changes.md`](gated_changes.md)). This section will hold the
same tables for four models pre-trained at the same 71.5k-step budget. How their files get added is described in
[`results/data/gated/README.md`](results/data/gated/README.md).

| Model | Change | Test 1a probe MAE (↓) | Test 1b fine-tune MAE (↓) | Test 2 top-1 same mol. (↑) | Test 2 Spearman strat. (↑) |
|:---|:---|:---|:---|:---|:---|
| base_71k | none (own baseline) | pending | pending | pending | pending |
| gated_swiglu | SwiGLU feed-forward | pending | pending | pending | pending |
| gated_attn | gated attention | pending | pending | pending | pending |
| gated_both | SwiGLU + gated attention | pending | pending | pending | pending |

Differences will be reported against `base_71k` (paired, same decision rule) and, for context, against released_ssl.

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
    └── gated/README.md                         placeholder for the Method B results
```

**What the script recomputes and what it reads:**
- **Test 1a:** recomputed from the raw predictions. It matches the cluster's `probe_metrics.csv` to within 1e-12.
- **Test 1b:** the summary is rebuilt from the per-run results and matches `finetune_metrics_summary.csv`.
- **Test 2:** read as computed on the cluster.

The code that produced these files (embedding, probe, fine-tuning, similarity) is in `cluster/eval/` on the
[`cluster_fixes`](cluster_fixes.md) branch.
