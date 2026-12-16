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

# MODEL_SET=report227k: the final report's three models, compared at equal pre-training steps (227k for ours).
# Checkpoints are the sha256-checked copies in ~/dreams_models (home is not purged, unlike scratch).
#   sbatch --export=ALL,MODEL_SET=report227k ...   (4_finetune.sbatch also needs --array=0-8)
if [ "${MODEL_SET:-}" = report227k ]; then
  H=${MODELS_HOME:-$HOME/dreams_models}
  OUT=${EVAL_OUT:-$RUNS_DIR/eval_report227k}
  DATA=$H/MassSpecGym_MurckoHist_split.hdf5
  RELEASED=$H/released_ssl_model.ckpt
  CLEAN_227K=$H/DreaMS_SSL_GeMS-A10_job7645801_ep19_step227000.ckpt
  GATED_227K=$H/DreaMS_SSL_GeMS-A10_job8244796_gated_swiglu_ep19_step227000.ckpt
  MODELS=(
    "released_ssl|ssl|$RELEASED"
    "clean_227k|ssl|$CLEAN_227K"
    "gated_227k|ssl|$GATED_227K"
  )
  FINETUNE_MODELS=("released_ssl|$RELEASED" "clean_227k|$CLEAN_227K" "gated_227k|$GATED_227K")
  # 0_validate.sbatch scores every checkpoint we have, not only the three report models (name=path)
  VALIDATE_MODELS=(
    "released_ssl=$RELEASED"
    "clean_227k=$CLEAN_227K"
    "clean_304k=$H/DreaMS_SSL_GeMS-A10_job7645801_ep26_step304000.ckpt"
    "clean_372k_final=$H/DreaMS_SSL_GeMS-A10_job7645801_ep32_2026-12-02.ckpt"
    "gated_227k=$GATED_227K"
    "gated_295k_final=$H/DreaMS_SSL_GeMS-A10_job8244796_gated_swiglu_ep25_2026-12-15.ckpt"
  )
fi
