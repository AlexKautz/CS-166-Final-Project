# Tour of the `gated` branch

[`gated`](https://github.com/AlexKautz/CS-166-Final-Project/tree/gated) is where **Method B** of the project goes:
SwiGLU feed-forward layers (Shazeer, 2020) and a sigmoid gate on the attention output (Qiu et al., 2025). It
branches off [`cluster_fixes`](cluster_fixes.md), so it keeps the bug fixes and the cluster scripts.

## Current state: no changes yet

The branch is a copy of `cluster_fixes`. The only difference is the project box at the top of its README:

```bash
git diff cluster_fixes...gated --stat     # README.md | 2 +-
```

Nothing has been implemented, trained or evaluated. This tour will be filled in as the work lands.

## Planned changes

All in [`dreams/models/dreams/layers.py`](https://github.com/AlexKautz/CS-166-Final-Project/blob/gated/dreams/models/dreams/layers.py)
and the training arguments. Defaults must reproduce today's DreaMS exactly, so released checkpoints still load.

| Change | Where | Status |
|:---|:---|:---|
| Flags `--ffn_type relu\|swiglu` and `--attn_gate none\|headwise\|elementwise` | `dreams/training/train_argparse.py` | not started |
| SwiGLU feed-forward: `silu(xW) ⊙ (xV)`, hidden size scaled by ⅔ to keep the parameter count | `FeedForward` in `layers.py` | not started |
| Gated attention: `sigmoid(x W_g)` multiplied onto the attention output before the output projection | `MultiheadAttention.forward` in `layers.py` | not started |
| Checks: defaults match the released model; parameter counts; Mac smoke test of each variant | local | not started |
| Pre-training of 4 variants at 71.5k steps (base, SwiGLU, gate, both) | `cluster/pretrain.sbatch` + new flags | not started |
| Evaluation with the existing pipeline (`cluster/eval/`) | `cluster/eval/slurm/models.sh` | not started |

Results will be added to section 5 of [`results_analysis.md`](results_analysis.md#5-method-b-gated-results-pending).

## Change log

_Empty. Add one entry per change: what changed, in which file, and why._
