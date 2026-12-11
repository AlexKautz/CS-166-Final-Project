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
| Pre-training of the gated model | submitted on 2026-12-11 (job 8221057), waiting in the queue |
| Evaluation against our trained DreaMS and the released DreaMS | not started |

To see the full diff yourself:

```bash
git diff cluster_fixes...gated --stat     # 7 files, +118 −12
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
| `cluster/README.md`, `cluster/eval/slurm/models.sh`, `README.md` | Documentation, and a commented-out line showing where the gated model goes in the evaluation. |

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

## Next

1. Pre-training of the gated model: job 8221057, submitted with
   `sbatch --export=ALL,FFN_TYPE=swiglu cluster/pretrain.sbatch`. It uses the settings of our trained DreaMS
   (8 × A100, the paper's hyper-parameters) and, like that run, trains until the 48-hour limit, so the two models
   differ only in the feed-forward block. The result will be `last.ckpt` of that run.
2. Add it to `cluster/eval/slurm/models.sh` and run the evaluation. The results fill the *pending* cells of
   [`results_analysis.md`](results_analysis.md).

## Change log

- **2026-12-11.** Added the SwiGLU feed-forward block and `--ffn_type` (`layers.py`, `train_argparse.py`), the
  `FFN_TYPE` switch in `cluster/pretrain.sbatch`, and `cluster/smoke_gated.sbatch`. The smoke test passed on the
  cluster the same day (job 8220735), and the pre-training of the gated model was submitted (job 8221057).
