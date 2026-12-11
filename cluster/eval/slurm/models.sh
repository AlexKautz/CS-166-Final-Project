# Models compared in the eval. Sourced by the sbatch scripts. name|kind|checkpoint path on the cluster
PRE=$DREAMS_ROOT/code/DreaMS/dreams/models/pretrained
RUN=$DREAMS_ROOT/runs/SSL/full_7645801
MODELS=(
  "released_ssl|ssl|$PRE/ssl_model.ckpt"
  "mine_372k|ssl|$RUN/last.ckpt"
  "released_embedding|contrastive|$PRE/embedding_model.ckpt"
  "mine_227k|ssl|$RUN/epoch=19-step=227000.ckpt"
  "mine_304k|ssl|$RUN/epoch=26-step=304000.ckpt"
  "mine_356k|ssl|$RUN/epoch=31-step=356000.ckpt"
)
# the two backbones that get fine-tuned in Test 1b
FINETUNE_MODELS=("released_ssl|$PRE/ssl_model.ckpt" "mine_372k|$RUN/last.ckpt")
FINETUNE_SEEDS=(3407 3408 3409)
EVAL=$DREAMS_ROOT/eval_job7645801_vs_released
DATA=$DREAMS_ROOT/datasets/GeMS/data/auxiliary/MassSpecGym_MurckoHist_split.hdf5
