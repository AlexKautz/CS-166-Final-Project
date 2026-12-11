| **CS 166 Final Project** · [Project info](https://github.com/AlexKautz/CS-166-Final-Project/blob/project_info/README.md) |
|:---|
| **`project_info`**: Information about the CS 166 final project and its branches. |

# CS 166 Final Project

**Author:** Alex Kautz

Extending DreaMS, a transformer for MS/MS spectra (Bushuiev et al., *Nature Biotechnology* 2025). This repository is a fork of [pluskal-lab/DreaMS](https://github.com/pluskal-lab/DreaMS).

## Branches

| Branch | What it is |
|:---|:---|
| [`project_info`](https://github.com/AlexKautz/CS-166-Final-Project/tree/project_info) | Information about the CS 166 final project and its branches. |
| [`base_main`](https://github.com/AlexKautz/CS-166-Final-Project/tree/base_main) | An unchanged copy of the upstream DreaMS source code, the baseline for all other branches. |
| [`cluster_fixes`](https://github.com/AlexKautz/CS-166-Final-Project/tree/cluster_fixes) | DreaMS with the changes and Slurm scripts needed to train and evaluate it on the Tufts HPC cluster. |
| [`gated`](https://github.com/AlexKautz/CS-166-Final-Project/tree/gated) | Method B work branch for the SwiGLU and gated-attention changes, currently identical to `cluster_fixes`. |

## Reviewing code

Two comparisons matter:

| Comparison | Shows |
|:---|:---|
| `base_main` → `cluster_fixes` | everything changed to run DreaMS on the Tufts cluster |
| `cluster_fixes` → `gated` | the Method B (gating) changes |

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

VS Code compares files, not branches, so `git difftool` opens each changed file in turn as a side-by-side diff. Close the diff tab to see the next file. Needs the `code` command in your `PATH` (in VS Code: Command Palette → *Shell Command: Install 'code' command in PATH*).

```bash
# base_main -> cluster_fixes
git difftool -y -x "code --wait --diff" base_main...cluster_fixes

# cluster_fixes -> gated
git difftool -y -x "code --wait --diff" cluster_fixes...gated
```

Add `-- <path>` to review one folder at a time, e.g. `git difftool -y -x "code --wait --diff" base_main...cluster_fixes -- cluster/`.

### VSCodium

The open-source build of VS Code works the same way with its `codium` command:

```bash
# base_main -> cluster_fixes
git difftool -y -x "codium --wait --diff" base_main...cluster_fixes

# cluster_fixes -> gated
git difftool -y -x "codium --wait --diff" cluster_fixes...gated
```
