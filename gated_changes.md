# Tour of the `gated` branch

[`gated`](https://github.com/AlexKautz/CS-166-Final-Project/tree/gated) is where the project's one architecture
change goes: a gate in the feed-forward network of each transformer layer (SwiGLU; Shazeer, 2020). It branches off
[`cluster_fixes`](cluster_fixes.md), so it keeps the bug fixes and the cluster scripts.

**Scope.** Only the feed-forward network is gated. Gates elsewhere in the model, such as on the attention output,
were explored earlier and are not part of this project.

## Current state: no changes yet

The branch is a copy of `cluster_fixes`. The only difference is the project box at the top of its README:

```bash
git diff cluster_fixes...gated --stat     # README.md | 2 +-
```

Nothing has been implemented, trained or evaluated. This tour will be filled in as the work lands.

## The change

Today's feed-forward block (`FeedForward` in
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

The extra projection adds parameters, so the hidden size is scaled by ⅔ (4 × d → 8⁄3 × d) to keep the parameter
count about equal to the base model.

## Planned work

Defaults must reproduce today's DreaMS exactly, so the released checkpoints still load.

| Change | Where | Status |
|:---|:---|:---|
| Flag `--ffn_type relu\|swiglu` (default `relu`) | `dreams/training/train_argparse.py` | not started |
| SwiGLU feed-forward with hidden size scaled by ⅔ | `FeedForward` in `layers.py` | not started |
| Checks: default matches the released model; parameter count; Mac smoke test | local | not started |
| Pre-training of the gated model | `cluster/pretrain.sbatch` + the new flag | not started |
| Evaluation with the existing pipeline (`cluster/eval/`) | `cluster/eval/slurm/models.sh` | not started |

Results will fill the *pending* cells of [`results_analysis.md`](results_analysis.md), where the gated model is
compared with our trained DreaMS and with the released DreaMS.

## Change log

_Empty. Add one entry per change: what changed, in which file, and why._
