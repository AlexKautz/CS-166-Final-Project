#!/bin/bash -l
# CPU job: molecule table, Test 1a (linear probe), Test 2 (cosine vs Tanimoto). Needs 1_embed to have finished.
#SBATCH -J eval-analysis
#SBATCH -p batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH -t 0-04:00:00
#SBATCH --output=cluster/logs/%x-%j.out
#SBATCH --error=cluster/logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<YOUR_TUFTS_EMAIL>   # fill in before running sbatch

module purge
module load uv
set -euo pipefail   # after module load: module scripts trip over -u
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/eval/slurm/models.sh"
cd "$REPO"
R=$OUT/results
mkdir -p $R
[ -f $R/mols.csv ] || uv run python $EVAL/scripts/mol_table.py --data $DATA --out $R
EMB=()
for m in "${MODELS[@]}"; do IFS='|' read -r name kind ckpt <<< "$m"; EMB+=("$name=$OUT/emb/$name.npz"); done
uv run python $EVAL/scripts/probe.py --results $R --emb "${EMB[@]}"
uv run python $EVAL/scripts/similarity.py --results $R --emb "${EMB[@]}"
ls -lh $R
