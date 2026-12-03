#!/usr/bin/env bash
# Submit the architecture sweep as two dependency chains (the gpu QOS allows 2 GPUs per user).
#   bash scripts/sweep.sh                      # all 8 archs, seed 0
#   ARCHS="latemem_route hier" SEED=1 bash scripts/sweep.sh
# Env passed through to scripts/run.sbatch: EPOCHS N_FACTS HOLDOUT REPORT_EVERY MAX_HOURS EVAL_N
# Extra sbatch flags via SBATCH_FLAGS, e.g. SBATCH_FLAGS="-C l40s|a6000|a40".
# DEP0 / DEP1: job IDs the two lanes should start after (e.g. runs already on the GPUs).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
ARCHS=${ARCHS:-"vanilla pkm_replace pkm_parallel tokmem hier attnmem latemem latemem_route"}
SEED=${SEED:-0}
read -r -a arr <<< "$ARCHS"
prev=("${DEP0:-}" "${DEP1:-}")
i=0
for a in "${arr[@]}"; do
  lane=$((i % 2))
  dep=""; [ -n "${prev[$lane]}" ] && dep="--dependency=afterany:${prev[$lane]}"
  # shellcheck disable=SC2086
  jid=$(ARCH=$a SEED=$SEED sbatch --parsable $dep ${SBATCH_FLAGS:-} -J "krs-$a-s$SEED" scripts/run.sbatch)
  echo "lane $lane: $a seed $SEED -> job $jid ${dep:+(after ${prev[$lane]})}"
  prev[$lane]=$jid
  i=$((i + 1))
done
echo "lane tails: ${prev[0]} ${prev[1]}"
