| **CS 166 Final Project** · [Project info](https://github.com/AlexKautz/CS-166-Final-Project/blob/project_info/README.md) |
|:---|
| **`project_info`**: Information about the CS 166 final project and its branches. |

# CS 166 Final Project

**Authors:** Alex Kautz, Maya Deen, Aditya Gupta, and Claude by Anthropic

Extending DreaMS, a transformer for MS/MS spectra (Bushuiev et al., *Nature Biotechnology* 2025). This repository is a fork of [pluskal-lab/DreaMS](https://github.com/pluskal-lab/DreaMS). The code and markdown files in this repository were generated collaboratively with AI. 

## Branches

| Branch | What it is |
|:---|:---|
| [`project_info`](https://github.com/AlexKautz/CS-166-Final-Project/tree/project_info) | Information about the CS 166 final project and its branches. |
| [`base_main`](https://github.com/AlexKautz/CS-166-Final-Project/tree/base_main) | An unchanged copy of the upstream DreaMS source code, the baseline for all other branches. |
| [`cluster_fixes`](https://github.com/AlexKautz/CS-166-Final-Project/tree/cluster_fixes) | DreaMS with the changes and Slurm scripts needed to train and evaluate it on the Tufts HPC cluster. |
| [`gated`](https://github.com/AlexKautz/CS-166-Final-Project/tree/gated) | `cluster_fixes` plus a gated (SwiGLU) feed-forward network, switched on with `--ffn_type swiglu`. |

## Documents

| File | What it is |
|:---|:---|
| [`results_analysis.md`](results_analysis.md) | Results of pre-training and evaluation for three models: released DreaMS, our trained DreaMS, and our trained DreaMS with the gated feed-forward network (done: gating did not help). Data in [`results/data/`](results/data/); recompute with `uv run results/analyze_results.py`. |
| [`results/figures/`](results/figures/) | Eight figures of the results, drawn from the data files by [`results/make_figures.py`](results/make_figures.py) (`uv run results/make_figures.py`). |
| [`results/report_section/`](results/report_section/) | The three figures and two tables used in the written report's results section, rebuilt from the same data files. |
| [`cluster_fixes.md`](cluster_fixes.md) | Tour of the `cluster_fixes` branch: the code fixes and the Slurm jobs for pre-training and evaluation. |
| [`gated_changes.md`](gated_changes.md) | Tour of the `gated` branch: the gated feed-forward network, what changed and how it was checked. |

## Reviewing code

Two comparisons matter:

| Comparison | Shows |
|:---|:---|
| `base_main` → `cluster_fixes` | everything changed to run DreaMS on the Tufts cluster |
| `cluster_fixes` → `gated` | the gated feed-forward network |

### Setup (once)

```bash
git clone https://github.com/AlexKautz/CS-166-Final-Project.git
cd CS-166-Final-Project
for b in base_main cluster_fixes gated; do git branch --track $b origin/$b; done
```

Run `git fetch origin` later to pick up new commits.

The three-dot form `A...B` shows only what branch `B` changed since it split off from `A`, which is what a review needs.

### git

```bash
# base_main -> cluster_fixes
git log --oneline base_main..cluster_fixes           # commits
git diff --stat base_main...cluster_fixes            # files changed
git diff base_main...cluster_fixes                   # full diff

# cluster_fixes -> gated
git log --oneline cluster_fixes..gated
git diff --stat cluster_fixes...gated
git diff cluster_fixes...gated
```

Add `-- <path>` to limit any of these to one folder, e.g. `git diff base_main...cluster_fixes -- cluster/`.

### lazygit

lazygit has no command-line flag for comparing branches; the comparison is done inside the app.

```bash
lazygit branch    # opens with the Branches panel focused
```

1. Select the starting branch (`base_main`, or `cluster_fixes` for the second comparison) and press `W`, then choose **Diff base_main** (or **Diff cluster_fixes**).
2. Move the selection to the other branch (`cluster_fixes`, or `gated`). The main panel shows the diff between the two.
3. Press `Enter` on the selected branch to browse its commits and changed files while the diff stays active.
4. Press `W` again for more options (such as reversing the direction), or `Esc` to leave diff mode.

### VS Code

VS Code's built-in **Source Control Graph** compares a branch with another branch and shows every changed file in one multi-file diff. No extension is needed.

First check out the newer branch of the pair, so its latest commit is at the top of the graph, and open the repo:

```bash
# base_main -> cluster_fixes
git switch cluster_fixes
code .

# cluster_fixes -> gated
git switch gated
code .
```

Then, in VS Code:

1. Open the Source Control view (`Ctrl+Shift+G`, or `⌃⇧G` on macOS) and find the **Source Control Graph**.
2. Right-click the top commit (the tip of the branch you checked out).
3. Choose **Compare with...** and pick the older branch of the pair (`base_main`, or `cluster_fixes`).

The older branch is shown on the left and the newer one on the right. If `code` is not found, run *Shell Command: Install 'code' command in PATH* from the Command Palette.

### VSCodium

VSCodium is the open-source build of VS Code and has the same built-in Source Control Graph. Open the repo with its `codium` command, then follow the same three steps as for VS Code:

```bash
# base_main -> cluster_fixes
git switch cluster_fixes
codium .

# cluster_fixes -> gated
git switch gated
codium .
```
