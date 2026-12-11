# Models compared in the evaluation, and where inputs and outputs live. Sourced by the eval .sbatch files.
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"

PRE=$PRETRAINED_DIR
RUN=${PRETRAIN_RUN:-$RUNS_DIR/SSL/full_7645801}   # folder with our own pre-training checkpoints
EVAL=$REPO/cluster/eval                           # evaluation code (this repo)
OUT=${EVAL_OUT:-$RUNS_DIR/eval}                   # embeddings, results, fine-tune runs (scratch)
DATA=$DATA_DIR/auxiliary/MassSpecGym_MurckoHist_split.hdf5

# name|kind|checkpoint
MODELS=(
  "released_ssl|ssl|$PRE/ssl_model.ckpt"
  "mine_372k|ssl|$RUN/last.ckpt"
  "released_embedding|contrastive|$PRE/embedding_model.ckpt"
  "mine_227k|ssl|$RUN/epoch=19-step=227000.ckpt"
  "mine_304k|ssl|$RUN/epoch=26-step=304000.ckpt"
  "mine_356k|ssl|$RUN/epoch=31-step=356000.ckpt"
  # the gated model, once it is pre-trained (also add it to FINETUNE_MODELS):
  # "gated_swiglu|ssl|$RUNS_DIR/SSL/full_<jobid>/last.ckpt"
)
# the two backbones that get fine-tuned in Test 1b
FINETUNE_MODELS=("released_ssl|$PRE/ssl_model.ckpt" "mine_372k|$RUN/last.ckpt")
FINETUNE_SEEDS=(3407 3408 3409)
