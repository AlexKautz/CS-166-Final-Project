#!/bin/bash -l
# CPU job: Tests 1a and 2 again, with the differences paired against a chosen reference model instead of
# released_ssl. Same embeddings, same bootstrap seed. Needs 1_embed to have finished.
# Example: sbatch --export=ALL,MODEL_SET=report227k,PAIR_REF=clean_227k,PAIR_MODELS="clean_227k gated_227k" \
#            cluster/eval/slurm/2b_paired.sbatch
#SBATCH -J eval-paired
#SBATCH -p batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH -t 0-02:00:00
#SBATCH --output=cluster/logs/%x-%j.out
#SBATCH --error=cluster/logs/%x-%j.err

module purge
module load uv
set -euo pipefail   # after module load: module scripts trip over -u
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/eval/slurm/models.sh"
cd "$REPO"
: "${PAIR_REF:?set PAIR_REF, e.g. clean_227k}"
: "${PAIR_MODELS:?set PAIR_MODELS, e.g. \"clean_227k gated_227k\"}"
R=$OUT/results                      # spectra.csv / mols.csv from 2_analysis
P=$OUT/results_vs_$PAIR_REF
EMB=()
for name in $PAIR_MODELS; do EMB+=("$name=$OUT/emb/$name.npz"); done
uv run python $EVAL/scripts/probe.py --results $R --emb "${EMB[@]}" --reference $PAIR_REF --out $P
uv run python $EVAL/scripts/similarity.py --results $R --emb "${EMB[@]}" --reference $PAIR_REF --out $P
ls -lh $P
