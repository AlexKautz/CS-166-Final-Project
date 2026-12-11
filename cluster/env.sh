# Shared paths for every Slurm job in cluster/. Sourced by the .sbatch files.
#
# Submit every job from the root of this repository, e.g.
#   sbatch cluster/pretrain.sbatch
#   sbatch cluster/eval/slurm/1_embed.sbatch
# The code runs from this checkout; large files (data, checkpoints, outputs) live on scratch.
# Override any variable at submit time:  sbatch --export=ALL,DREAMS_ROOT=/path,EVAL_OUT=/path ...

# This checkout (the job runs from a copy of the .sbatch file, so locate the repo from the submit folder)
REPO=${REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null || echo "${SLURM_SUBMIT_DIR:-$PWD}")}

# Large files
DREAMS_ROOT=${DREAMS_ROOT:-/cluster/scratch/$USER/DreaMS}
DATA_DIR=${DATA_DIR:-$DREAMS_ROOT/datasets/GeMS/data}             # local mirror of HF dataset roman-bushuiev/GeMS
RUNS_DIR=${RUNS_DIR:-$DREAMS_ROOT/runs}                           # training runs and evaluation outputs
PRETRAINED_DIR=${PRETRAINED_DIR:-$REPO/dreams/models/pretrained}  # released ssl_model.ckpt, embedding_model.ckpt

# Compute nodes have no internet: never try to download from Hugging Face
export HF_HUB_OFFLINE=1
