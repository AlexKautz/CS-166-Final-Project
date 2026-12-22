# Tour of the `gated` branch

[`gated`](https://github.com/AlexKautz/CS-166-Final-Project/tree/gated) holds the project's one architecture
change: a gate in the feed-forward network of each transformer layer (SwiGLU; Shazeer, 2020). It branches off
[`cluster_fixes`](cluster_fixes.md), so it keeps the bug fixes and the cluster scripts.

**Scope.** Only the feed-forward network is gated. Gates elsewhere in the model, such as on the attention output,
were explored earlier and are not part of this project.

## Current state

| Step | Status |
|:---|:---|
| Code change and flag | done |
| Local checks on a Mac (below) | done |
| Smoke test on the cluster (`cluster/smoke_gated.sbatch`, below) | done, passed |
| Pre-training of the gated model | done: job 8244796, 48 h, 295,560 steps (two earlier attempts lost a GPU, below) |
| Validation loss of every checkpoint on the same held-out spectra | done: job 8367982 |
| Evaluation of the report's three models (released, ungated 227k, gated 227k) | done 2026-12-17: **gating does not help**, below |

To see the full diff yourself:

```bash
git diff cluster_fixes...gated --stat     # 9 files, including the evaluation additions below
git diff cluster_fixes...gated -- dreams/ # the model change alone: 2 files
```

## The change

The original feed-forward block (`FeedForward` in
[`dreams/models/dreams/layers.py`](https://github.com/AlexKautz/CS-166-Final-Project/blob/gated/dreams/models/dreams/layers.py))
is two linear layers with a ReLU between them and a hidden size of 4 × d:

```
y = out_proj( relu( in_proj(x) ) )
```

The gated block replaces the ReLU with a learned gate. A second projection of the input, passed through SiLU,
multiplies the first one element by element:

```
y = out_proj( silu( gate_proj(x) ) ⊙ in_proj(x) )
```

The gate is a third weight matrix, so the hidden size is scaled by ⅔ (4 × d → 8⁄3 × d, which is 4096 → 2730 for
d = 1024) to keep the parameter count the same.

| | Original (`relu`) | Gated (`swiglu`) |
|:---|:---|:---|
| Weight matrices per block | 2 (`in_proj`, `out_proj`) | 3 (`in_proj`, `out_proj`, `gate_proj`) |
| Hidden size (d = 1024) | 4096 | 2730 |
| Parameters per block | 8,388,608 | 8,386,560 |
| Values stored in a checkpoint, whole model (7 layers) | 116,057,426 | 116,043,090 (−0.01%) |

## What changed, file by file

| File | Change |
|:---|:---|
| [`dreams/models/dreams/layers.py`](https://github.com/AlexKautz/CS-166-Final-Project/blob/gated/dreams/models/dreams/layers.py) | `FeedForward` reads `args.ffn_type`. For `swiglu` it sets the hidden size to 8⁄3 × d, adds `gate_proj` (initialized like the other two projections), and computes the gated output. A checkpoint with no `ffn_type` is treated as `relu`. |
| [`dreams/training/train_argparse.py`](https://github.com/AlexKautz/CS-166-Final-Project/blob/gated/dreams/training/train_argparse.py) | New flag `--ffn_type relu\|swiglu`, default `relu`. Refuses `swiglu` with `--vanilla_transformer`, which uses PyTorch's own layers. |
| [`cluster/pretrain.sbatch`](https://github.com/AlexKautz/CS-166-Final-Project/blob/gated/cluster/pretrain.sbatch) | Passes `--ffn_type "${FFN_TYPE:-relu}"`. Train the gated model with `sbatch --export=ALL,FFN_TYPE=swiglu cluster/pretrain.sbatch`. |
| [`cluster/smoke_gated.sbatch`](https://github.com/AlexKautz/CS-166-Final-Project/blob/gated/cluster/smoke_gated.sbatch) | New. A 5-minute job on one GPU: trains the gated model on 8 batches for 2 epochs, checks that the checkpoint records the gate, and embeds spectra from it with the evaluation code. |
| [`cluster/eval/scripts/validate.py`](https://github.com/AlexKautz/CS-166-Final-Project/blob/gated/cluster/eval/scripts/validate.py), [`cluster/eval/slurm/0_validate.sbatch`](https://github.com/AlexKautz/CS-166-Final-Project/blob/gated/cluster/eval/slurm/0_validate.sbatch) | New. Pre-training validation loss of several checkpoints on the same held-out spectra, below. |
| [`cluster/eval/slurm/models.sh`](https://github.com/AlexKautz/CS-166-Final-Project/blob/gated/cluster/eval/slurm/models.sh) | New model set `MODEL_SET=report227k`: the three models of the final report, below. |
| `cluster/README.md`, `README.md` | Documentation. |

**The default is unchanged.** Without the flag the code is the original DreaMS. The flag is saved in the checkpoint,
so the evaluation code needs no change: it rebuilds whichever block the checkpoint was trained with.

## Local checks (Mac, done)

| Check | Result |
|:---|:---|
| Released `ssl_model.ckpt` embedded with the code before the change and with `gated` code (463 spectra) | identical, max difference 0.0 |
| Gated block output equals the formula above | yes |
| Parameter count | table above |
| Pre-training smoke run, `relu` and `swiglu` (paper settings, 4 batches × 2 epochs) | both finish and save `last.ckpt` |
| Gated checkpoint: `ffn_type = swiglu` saved, `gate_proj` in every layer | yes |
| Evaluation code on the gated checkpoint: `embed.py`, and one epoch of `finetune.py --smoke` | both run |

## Cluster smoke test (done)

`cluster/smoke_gated.sbatch` ran as job 8220735 on one GPU and completed in 2 min 45 s with no errors.

| Step | Result |
|:---|:---|
| Preflight | one GPU visible; Python imports this checkout |
| Pre-training of the gated model (paper settings, 8 batches × 2 epochs) | finished |
| Checkpoint | `ffn_type = swiglu`, 7 gate matrices of 2730 × 1024, 116,043,090 values (as on the Mac) |
| `embed.py` on the gated checkpoint | 463 spectra embedded |

The local checks and the smoke test show that the code runs, on the Mac and on the cluster, and that the default is
untouched. They say nothing about whether gating helps: the smoke run is 16 training steps.

## Pre-training of the gated model

Same settings as our ungated run (job 7645801): 8 × A100, the paper's hyper-parameters, seed 3402, until the
48-hour limit. Only `FFN_TYPE=swiglu` differs.

| Job | Node (type) | Result |
|:---|:---|:---|
| 8221057 | pax051 (`a100-40G`) | failed after 53 min: one GPU raised `CUDA error: unrecognized error code` at the first training step, and the other seven waited 30 min for it |
| 8232045 | pax052 (`a100-40G`) | cancelled after 7 h 23 min: one GPU was unavailable at start-up, and the other seven waited with no timeout |
| **8244796** | pax105 (`a100-80G`) | **done**: 48 h (TIMEOUT, as planned), **295,560 steps**, no errors |

Both failures were GPU faults, not the code: the second one happened before any model code ran, and the ungated
run had trained for 48 h on an `a100-80G` node. Since then `cluster/pretrain.sbatch` (on `cluster_fixes`) asks for
that node type, checks every GPU before loading data, and ends the job as soon as one task dies.

The gated model is about 20% slower per step than the ungated one (295,560 against 372,000 steps in 48 h). The
report therefore compares the two at the **same number of steps, 227,000**, where both runs saved a checkpoint.
Equal steps also means an identical learning-rate schedule (both are at 1.48e-5 at step 227,000).

## Evaluation (submitted 2026-12-16)

**The report's three models** (`MODEL_SET=report227k` in `cluster/eval/slurm/models.sh`):

| Name in the result files | Model | Pre-training steps |
|:---|:---|:---|
| `released_ssl` | the authors' released DreaMS | 71,500 |
| `clean_227k` | our ungated DreaMS (job 7645801) | 227,000 |
| `gated_227k` | our gated DreaMS (job 8244796) | 227,000 |

**Two steps, the second starting only if the first succeeds** (Slurm `afterok`):

1. **Validation** (job 8367982): the pre-training loss (masked peaks and retention order) of six checkpoints, the
   three above plus our ungated 304k and 372k and the gated final 295,560, on the same ~233,000 held-out GeMS-A10
   spectra. These are the validation split of both our pre-training runs (seed 3402, 1%), and the random masks are
   re-seeded for each checkpoint, so every model is scored on identical inputs. The released model's own training
   split is unknown, so some of these spectra may have been in its training data.
2. **Evaluation of the three models:** embeddings (job 8367983), Tests 1a and 2 (8367984), Test 1b fine-tuning with
   3 models × 3 seeds × 20 epochs (array 8367985, 9 runs), and its scoring (8367986). The released model is
   evaluated again with the same code, so all three numbers come from one run.

## Result

**Gating lowers the pre-training loss but does not improve the model.** Full numbers in
[`results_analysis.md`](results_analysis.md); in short, at the same 227,000 steps:

| | Ungated | Gated | Effect of gating |
|:---|:---|:---|:---|
| Held-out pre-training loss (↓) | 2.426 | **2.417** | gated better by 0.4% |
| Test 1b fine-tuning, mean norm. MAE (↓) | 0.0600 | 0.0620 | **gated worse by 3.3%** |
| Test 1a linear probe, mean norm. MAE (↓) | 0.0663 | 0.0669 | no difference |
| Test 2 Spearman, random pairs (↑) | 0.183 | 0.173 | **gated worse by 5.3%** |

The ungated model matches the released DreaMS after fine-tuning (+0.0001, interval includes 0); the gated model is
3.4% worse than it (+0.0020, interval excludes 0). The gated block is also about 20% slower per step. So the gated
model wins the objective it was trained on and loses every downstream test.

The fine-tuning deficit is overfitting rather than a lower ceiling: all three models reach the same best error
(0.058), but the gated one reaches it at epoch 4 instead of 6 and 9, and then rises twice as far by epoch 20. The
reading in [`results_analysis.md`](results_analysis.md#3-vs-2b-does-gating-help) is that keeping the parameter
count equal narrows the forward path of the block from 4·d to 8⁄3·d, and that this is the part that has to adapt to
a new task, while the gate helps only with the task trained on.

## Change log

- **2026-12-11.** Added the SwiGLU feed-forward block and `--ffn_type` (`layers.py`, `train_argparse.py`), the
  `FFN_TYPE` switch in `cluster/pretrain.sbatch`, and `cluster/smoke_gated.sbatch`. The smoke test passed on the
  cluster the same day (job 8220735), and the pre-training of the gated model was submitted (job 8221057).
- **2026-12-12.** Jobs 8221057 and 8232045 lost a GPU on `a100-40G` nodes. `cluster/pretrain.sbatch` now asks for
  `a100-80G` nodes, checks every GPU first and uses `srun --kill-on-bad-exit=1`. Resubmitted as job 8244796.
- **2026-12-15.** Job 8244796 finished: 48 h, 295,560 steps.
- **2026-12-16.** The report compares the models at 227,000 steps. Added `validate.py` / `0_validate.sbatch` and the
  `report227k` model set, and submitted validation (job 8367982) and the evaluation (jobs 8367983 to 8367986).
  Added `--reference` / `--out` to `probe.py` and `similarity.py` plus `2b_paired.sbatch`, so the frozen-embedding
  tests can be paired against the ungated model instead of the released one (job 8372298).
- **2026-12-17.** All evaluation jobs finished with exit code 0. Results above and in `results_analysis.md`.
- **2026-12-19.** The result files of the round were copied into `results/data/gated/`, `analyze_results.py` was
  extended to cover it, and the eight figures in `results/figures/` were added.
- **2026-12-21.** Added the overfitting evidence from the fine-tuning curves and the reading that follows from it
  (`results_analysis.md`), and `results/report_section/`, which rebuilds the written section's figures and tables
  from the committed data.
