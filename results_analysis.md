# Results analysis

**Question.** Does gating the feed-forward network make DreaMS better? The project changes one thing: the
feed-forward block of each transformer layer gets a gate (SwiGLU; see [`gated_changes.md`](gated_changes.md)).
To judge that change, three models are compared on the same downstream tests:

| # | Model | Name in the data files | What it is | Results |
|:---|:---|:---|:---|:---|
| 1 | Real DreaMS | `released_ssl` | the authors' released weights (`ssl_model.ckpt`) | done |
| 2 | Our trained DreaMS | `mine_372k` | the unchanged architecture, pre-trained by us | done |
| 2b | Our trained DreaMS at 227k | `clean_227k` | model 2's run, checkpoint at step 227,000 | done |
| 3 | Our trained DreaMS, gated | `gated_227k` | the same pipeline with the gated feed-forward network, checkpoint at step 227,000 (job 8244796) | done |

**Update 2026-12-16.** The gated run finished 48 hours at 295,560 steps, against 372,000 for model 2: the gated block
is about 20% slower per step. To compare architectures and not training lengths, the final report compares models
2b and 3 at the **same 227,000 steps**, where both runs saved a checkpoint and the learning rate is identical. The
evaluation of models 1, 2b and 3 was submitted on 2026-12-16 (see [`gated_changes.md`](gated_changes.md#evaluation-submitted-2026-12-16)).
The model 2 results below (372k steps) remain the check of our pipeline against the real model.
All of it finished on 2026-12-17.

Each comparison answers a different question:

- **2 vs. 1** checks that our training pipeline reproduces the real model. Whatever gap it shows is the cost of
  "trained by us", and it must not be credited to or blamed on gating.
- **3 vs. 2b** is the effect of gating. Both models come from our pipeline and have the same number of steps, so
  this is the comparison that counts.
- **3 vs. 1** is context: how the gated model stands against the published one.

**Answer: gating does not help.** It lowers the pre-training loss but makes the model worse downstream.

| Test | Metric (direction) | 1 Real | 2b Ours 227k | 3 Ours, gated 227k | 2b vs. 1 | **3 vs. 2b** |
|:---|:---|:---|:---|:---|:---|:---|
| Pre-training | val loss (↓) | 2.594 | 2.426 | **2.417** | better | **gated better** |
| 1a Linear probe | mean norm. MAE (↓) | 0.0652 | 0.0663 | 0.0669 | worse (+1.7%) | no difference |
| 1b Fine-tuning | mean norm. MAE (↓) | 0.0599 | 0.0600 | 0.0620 | no difference | **worse (+3.3%)** |
| 2 Similarity | top-1 same molecule (↑) | 0.883 | 0.877 | 0.875 | worse (−0.8%) | no difference |
| 2 Similarity | Spearman, random pairs (↑) | 0.181 | 0.183 | 0.173 | no difference | **worse (−5.3%)** |

- **2b vs. 1:** our model matches the real one after fine-tuning and is about 1–2% worse on frozen embeddings. The
  gap is small but outside the noise. Our pipeline reproduces DreaMS closely enough to serve as the baseline.
- **3 vs. 2b:** the gated model wins on the objective it was trained on (val loss 2.417 against 2.426, measured on
  identical held-out spectra) and loses everywhere else. It is 3.3% worse after fine-tuning, and lower on 6 of the 7
  frozen-embedding metrics. Nothing favours gating with an interval excluding 0. The fine-tuning deficit is
  overfitting: all three models reach the same best error, and the gated one reaches it first and then rises
  twice as far (section 3, Test 1b).
- **3 vs. 1:** the gated model is 3.4% worse than the real DreaMS after fine-tuning, with an interval excluding 0,
  where our ungated model is level with it. That is the cleanest statement of the result, because the ungated model
  sits between them: the loss goes gated < clean < real, and the downstream quality goes the other way.

All numbers below come from the files in [`results/data/`](results/data/) and can be recomputed with:

```bash
uv run results/analyze_results.py      # from the root of this branch; needs only numpy and pandas
uv run results/make_figures.py         # redraws the eight figures in results/figures/
```

The script writes [`results/output/summary.md`](results/output/summary.md) with every table in full. The
figures of the same numbers are in [`results/figures/`](results/figures/).

---

## 1. Pre-training

Models 1 and 2 have the same architecture (7 layers, 8 heads, d = 1024, 116 M parameters) and the same
hyper-parameters: batch 8 × 256, learning rate 1e-4 with the Noam schedule, 30% masking, 60 peaks, seed 3402.
Our run used 8 × A100 on the Tufts HPC cluster (job 7645801) and stopped at the 48-hour limit. Model 3 used
the same data, hyper-parameters and pipeline as model 2 (job 8244796, also 8 × A100 for 48 hours), and differs
only in the feed-forward block.

| | 1 Real DreaMS | 2 Ours | 2b Ours, 227k | 3 Ours, gated |
|:---|:---|:---|:---|:---|
| Checkpoint | `ssl_model.ckpt` | `last.ckpt` of job 7645801 | `epoch=19-step=227000.ckpt` of job 7645801 | `epoch=19-step=227000.ckpt` of job 8244796 |
| Feed-forward block | standard | standard | standard | gated (SwiGLU) |
| Parameters | 116.06 M | 116.06 M | 116.06 M | 116.04 M |
| Optimizer steps | 71,500 | 372,000 | 227,000 | 227,000 |
| Passes over GeMS-A10 | ≈ 6.4 | ≈ 33 | ≈ 20 | ≈ 20 |
| Learning rate at stop | 2.6e-5 | 1.2e-5 | 1.5e-5 | 1.5e-5 |
| Cumulative learning rate (Σ ηₜ) | 3.0 | 7.9 | not computed; identical for 2b and 3 ||
| **Held-out val loss** (job 8367982) | **2.594** | **2.368** | **2.426** | **2.417** |
| Checkpoint chosen by | lowest validation loss (2.600) | last step (training loss 2.378 at step 371,000) | equal steps (training loss 2.426) | equal steps (training loss 2.405) |

- Our model trained 5.2× longer than the real one. Because the learning rate decays as 1/√step, the extra 300k
  steps were many small updates in the low-learning-rate tail, not a repeat of the early large ones.
- The losses of models 1 and 2 cannot be compared. The real model logged validation loss. Ours logged only training
  loss, which is computed with dropout on, on data seen up to 33 times. Its steady fall (2.426 at 227k → 2.378 at
  371k) says nothing about downstream quality, which is why the comparison is made on downstream tasks.
- The **held-out val loss** row makes the four comparable: one pass of each checkpoint over the same 235,175 GeMS-A10
  spectra (the validation split of both our runs, seed 3402), with identical masks for every model and the same
  retention-order weight 0.2. The real model's training split is unknown, so some of these spectra may have been in
  its training data, which if anything flatters it. Masked-peak accuracy follows the same order: 20.7% (real),
  22.7% (ours 227k), 23.0% (gated 227k), 23.3% (ours 372k).
- **Gating wins this objective and only this objective.** At equal steps the gated model's loss is 0.010 lower
  (0.4%) than the ungated one's. Its final checkpoint (295,560 steps, 2.382) also beats our ungated 304k checkpoint
  (2.391) with fewer steps. Every downstream test in section 3 goes the other way.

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

Δ gating is `gated_227k − clean_227k`, computed paired (job 8372298 for Tests 1a and 2: the same resampled
molecules and the same spectrum pairs for both models in every replicate; job 8367986 for Test 1b: the same seeds).

### Test 1a: linear probe (frozen embeddings)

| Model | Mean norm. MAE [95% CI] | Δ vs. real [95% CI] | Δ gating [95% CI] | Verdict |
|:---|:---|:---|:---|:---|
| 1 Real DreaMS | 0.0652 [0.0638, 0.0666] | | | |
| 2 Ours (372k) | 0.0662 [0.0648, 0.0676] | +0.0010 [+0.0003, +0.0016] | | worse than real |
| 2b Ours (227k) | 0.0663 [0.0650, 0.0677] | +0.0011 [+0.0004, +0.0017] | | worse than real |
| 3 Ours, gated | 0.0669 [0.0654, 0.0683] | +0.0016 [+0.0010, +0.0023] | +0.0005 [−0.0001, +0.0012] | **no difference** |

Ours is about 1.5% worse than the real model, a small but real gap. **Gating adds nothing here:** the gated model is
0.8% worse than the ungated one at the same step, but the paired interval includes 0.

### Test 1b: fine-tuning (whole network, 20 epochs, 3 seeds)

| Model | Mean norm. MAE (mean ± sd over seeds) | Δ vs. real [95% t-interval] | Δ gating [95% t-interval] | Verdict |
|:---|:---|:---|:---|:---|
| 1 Real DreaMS | 0.0599 ± 0.0003 | | | |
| 2 Ours (372k) | 0.0593 ± 0.0005 | −0.0006 [−0.0023, +0.0011] | | no difference from real |
| 2b Ours (227k) | 0.0600 ± 0.0006 | +0.0001 [−0.0016, +0.0018] | | no difference from real |
| 3 Ours, gated | 0.0620 ± 0.0007 | **+0.0020 [+0.0011, +0.0030]** | +0.0020 [−0.0005, +0.0044] | **worse than real (+3.4%)** |

None of the 11 properties differs between models 1 and 2 either (all per-property intervals include 0). After
fine-tuning, the frozen-test deficit disappears.

**This is the main result.** The gated model is 3.4% worse than the real DreaMS, with an interval excluding 0, while
both ungated versions of our model are level with it. The direct Δ gating is the same size (+3.3%) but its interval
includes 0: the three per-seed differences are +0.0023, +0.0009 and +0.0027, and the middle one widens the
t-interval. With 3 seeds that test is weak, so the comparison against the real model carries the weight. The two
statements agree in sign and size.

Per property, gating hurts most on AtomicLogP (R² 0.226 against 0.308 ungated) and aromatic-ring count
(R² −0.121 against −0.022; both models are useless at this one). No property favours the gated model.

**The gap is overfitting, not a lower ceiling.** Per epoch (mean of the 3 seeds, from the training logs in
`test1b_finetune/runs/`), all three models bottom out at the same error, and the gated model's deficit appears
only afterwards:

| | 1 Real | 2b Ours, ungated | 3 Ours, gated |
|:---|:---|:---|:---|
| Best epoch | 9 | 6 | **4** |
| Lowest mean norm. MAE | 0.0579 | 0.0580 | 0.0580 |
| At epoch 20 (the reported number) | 0.0599 | 0.0600 | 0.0620 |
| Rise from the minimum | +0.0020 | +0.0020 | **+0.0040** |

The gated model reaches the common minimum first and then rises twice as far. Its reported 3.4% deficit is the
end of that rise: it is not that the gated weights cannot reach the same error, but that they leave it sooner.
The curves are plotted in [`fig6_finetune_curves.pdf`](results/figures/fig6_finetune_curves.pdf).

### Test 2: embedding similarity vs. molecular similarity

| Metric (all ↑) | 1 Real | 2 Ours | 3 Ours, gated | Δ ours vs. real [95% CI] | Verdict | Δ gating [95% CI] | Verdict |
|:---|:---|:---|:---|:---|:---|:---|:---|
| Top-1 neighbour is the same molecule | 0.883 | 0.877 | 0.875 | −0.0067 [−0.0083, −0.0050] | worse | −0.0020 [−0.0040, +0.0001] | no difference |
| Same-molecule AUC | 0.974 | 0.973 | 0.971 | −0.0009 [−0.0020, −0.0000] | worse | **−0.0017 [−0.0029, −0.0004]** | **worse** |
| Top-1 neighbour Tanimoto | 0.925 | 0.919 | 0.917 | −0.0056 [−0.0069, −0.0041] | worse | **−0.0024 [−0.0039, −0.0010]** | **worse** |
| Top-1 Tanimoto, other molecules only | 0.322 | 0.320 | 0.317 | −0.0018 [−0.0051, +0.0015] | no difference | −0.0038 [−0.0073, +0.0001] | no difference |
| Spearman (cosine vs. Tanimoto), random pairs | 0.181 | 0.183 | 0.173 | +0.0014 [−0.0051, +0.0069] | no difference | **−0.0097 [−0.0163, −0.0035]** | **worse** |
| Spearman, pairs stratified by Tanimoto | 0.676 | 0.671 | 0.676 | −0.0051 [−0.0142, +0.0040] | no difference | +0.0055 [−0.0054, +0.0155] | no difference |

Column "2b Ours" is `clean_227k` and "3 Ours, gated" is `gated_227k`; both Δ columns are paired.

Ours is slightly worse than the real model at recognizing *the same molecule*, but no different at ranking
*different* molecules by similarity. **Gating is lower on 6 of these 7 metrics** (all but stratified Spearman) and
clears the noise on 3 of them. The largest relative effect is Spearman over random pairs, −5.3%: how well cosine
similarity tracks structural similarity across unrelated molecules. No metric favours gating.

Caveat: 7 metrics, so some correction is due. Under Bonferroni (×7, normal approximation to the bootstrap
intervals) top-1 Tanimoto (p ≈ 0.001 → 0.007) and Spearman-random (p ≈ 0.003 → 0.020) still hold; same-molecule AUC
(p ≈ 0.009 → 0.060) does not. Read the set as a consistent direction rather than seven independent findings.

Bin-by-bin cosine vs. Tanimoto, for these three models:
[`similarity_bins.csv`](results/data/gated/test2_similarity/similarity_bins.csv).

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

### 3 vs. 2b: does gating help?

**No.** Gating improves the pre-training objective and nothing else.

| Test | Δ gating (gated − ungated, same 227k steps) | Verdict |
|:---|:---|:---|
| Pre-training val loss | −0.010 (0.4% lower, better) | **gating wins** |
| 1a Linear probe | +0.0005 [−0.0001, +0.0012] | no difference |
| 1b Fine-tuning | +0.0020 [−0.0005, +0.0044]; vs. real +0.0020 [+0.0011, +0.0030] | **gating loses (+3.3%)** |
| 2 Similarity (same molecule) | AUC −0.0017 [−0.0029, −0.0004] | **gating loses** |
| 2 Similarity (ranking different molecules) | Spearman random −0.0097 [−0.0163, −0.0035] | **gating loses** |

The result is a dissociation between the pre-training objective and downstream quality. The gated model predicts
masked peaks better (loss 2.417 against 2.426, accuracy 23.0% against 22.7%) yet transfers worse.

**The reading we settled on: gating makes the model less adaptable.** The fine-tuning curves (Test 1b above) show
the gated model reaching the same minimum error as the other two, four epochs earlier, and then overfitting twice
as fast. It is not short of capacity for the task; it leaves the good solution sooner. The structural explanation
is the split of the hidden layer: to keep the parameter count equal, the path that carries information forward
shrinks from 4·d to 8⁄3·d, two-thirds of its former width, and a gate is added beside it. The narrower path is what
has to adapt to a new task, while the gate helps only with the task the model was trained on — which is exactly the
pattern in the numbers: better pre-training loss, worse transfer.

A second reading cannot be ruled out with this evidence, and the two are not exclusive: SwiGLU's multiplicative
interaction may simply fit the masked-peak task in ways that do not generalize to molecular structure — better
spectrum reconstruction, not better chemistry.

Worth stating plainly in the report: the effect sizes are small (3.3% on fine-tuning, under 1% on most frozen
metrics). The honest claim is "gating did not help and probably hurt slightly", not "gating breaks the model".

### What would follow from this

Neither question is answered here; both are one pre-training run each.

- **Change the widths.** Gate without shrinking the matrices (4·d kept, a third matrix added: about 1.5× the
  feed-forward weights, ≈25% more parameters in the whole model), or split the hidden layer unevenly, so the
  forward path stays wide and only the gate is narrow. If adaptability lives in the forward path, both should
  recover the loss in fine-tuning while keeping the better pre-training loss.
- **Is it the data or the architecture?** Check whether the same dissociation appears in a language transformer,
  such as the T5 of Shazeer (2020) where SwiGLU helped, or whether something about mass spectra triggers it.
  Model size is the other axis: this is a 116 M-parameter model.

### Limitations

- One pre-training run per model, so run-to-run variation in pre-training is unmeasured. The 3 fine-tuning seeds
  measure only fine-tuning noise.
- Models 1 and 2 differ in training length and in how the checkpoint was chosen, not only in who trained them.
- Model 3 reached only 295,560 steps in the same 48 hours (the gated block is ≈20% slower per step), which is why
  models 2b and 3 are compared at 227,000 steps instead. The flat trend above says that choice of length is not
  what decides the comparison.
- 20 fine-tuning epochs, chosen to fit the cluster's time limit (a timing job measured 20 min per epoch), not the paper's schedule.
- Test 2 intervals were computed on the cluster from the 1024-d embeddings (≈ 6 GB), which are not stored here.
- Real-model fine-tune run seed 3407 timed out on a slow node and was rerun. Only the completed rerun is used.
- The Δ gating interval for Test 1b rests on 3 seeds and includes 0; the model-3-vs-real interval does not. The
  report should lead with the latter and give the former as the direct test.

## 5. Reproducing this

Everything ran on the Tufts HPC cluster from the `gated` branch, `MODEL_SET=report227k` in
`cluster/eval/slurm/models.sh` (models `released_ssl`, `clean_227k`, `gated_227k`):

| Job | Script | What it did |
|:---|:---|:---|
| 8367982 | `0_validate.sbatch` | held-out pre-training loss of all 6 checkpoints, 37 min |
| 8367983 | `1_embed.sbatch` | embeddings of the 231k MassSpecGym spectra, 19 min |
| 8367984 | `2_analysis.sbatch` | Tests 1a and 2 against the real model, 19 min |
| 8367985_[0-8] | `4_finetune.sbatch` | Test 1b, 3 models × 3 seeds × 20 epochs, 6:46–7:52 h each |
| 8367986 | `5_finetune_metrics.sbatch` | scoring of the 9 fine-tuning runs |
| 8372298 | `2b_paired.sbatch` | Tests 1a and 2 again, paired against `clean_227k` |

All six finished with exit code 0 and no errors. Locally,
`uv run results/analyze_results.py` recomputes the numbers from [`results/data/`](results/data/).

## 6. Data files

```
results/
├── analyze_results.py               statistics script (this document's numbers)
├── make_figures.py                  draws the figures below from the same data
├── figures/                         fig1-fig8 as PDF (fine-tuning, pre-training, effect of gating, ...)
├── report_section/                  the written section's 3 figures and 2 tables, from the same data
├── output/                          written by the script
│   ├── summary.md                   all tables in full, both rounds
│   ├── test1a_probe_metrics_recomputed.csv
│   ├── test1b_finetune_summary_recomputed.csv
│   ├── gated_test1a_probe_vs_released_recomputed.csv
│   ├── gated_test1a_probe_vs_clean_recomputed.csv
│   ├── gated_test1b_finetune_summary_recomputed.csv
│   └── gated_test1b_effect_of_gating.csv        per-seed gated − ungated, with t-intervals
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
    └── gated/                                   the 2026-12-16 round (released_ssl, clean_227k, gated_227k)
        ├── README.md                            what is here and how it was produced
        ├── validation/                          val_loss.csv/.json: held-out loss of all 6 checkpoints
        ├── test1a_probe/                        probe_metrics.csv, probe_alphas.csv, preds/ (as above)
        ├── test1b_finetune/                     finetune_metrics_*.csv, runs/<model>_seed<seed>/ (as above)
        ├── test2_similarity/                    similarity_metrics.csv, similarity_bins.csv (as above)
        └── paired_vs_clean_227k/                Tests 1a and 2 paired against the ungated 227k model
```

The `evaluation/` folder is the December round (released vs. our 372k model); `gated/` is the December 16 round
that added the 227k pair. Both are kept, because the December round is the pipeline check cited in section 4.

**What the script recomputes and what it reads**, for both rounds:
- **Test 1a:** recomputed from the raw predictions. It matches the cluster's `probe_metrics.csv` to within 1e-12.
- **Test 1b:** the summary is rebuilt from the per-run results and matches `finetune_metrics_summary.csv`. For the
  gated round it also computes Δ gating from the three per-seed differences.
- **Test 2:** read as computed on the cluster, for both references (`released_ssl` and `clean_227k`).
- All five checks of recomputed against cluster-written numbers report OK.

The code that produced these files (embedding, probe, fine-tuning, similarity) is in `cluster/eval/` on the
[`cluster_fixes`](cluster_fixes.md) branch.
