#!/bin/bash
# Shared-metric evaluation (scripts/shared_evals.py) over a list of finished runs, one after another.
# Submit from the repository root (the job cds to the submit directory):
#   cd /oscar/home/exu51/projects/llm-knowledge-reasoning-separation && LANE=A sbatch scripts/shared_eval.sbatch   # six runs
#   cd /oscar/home/exu51/projects/llm-knowledge-reasoning-separation && LANE=B sbatch scripts/shared_eval.sbatch   # the other six
#   RUNS="/oscar/scratch/exu51/krs-runs/w2/latemem-s0 ..." sbatch scripts/shared_eval.sbatch                      # an explicit list
#   RUNS=... PREFLIGHT=0 EVAL_ARGS="--n 16 --n_gen 8 --n_relearn 8 --relearn_steps 8 --n_edit 8 --edit_steps 8" sbatch -p gpu-debug -t 0:20:00 scripts/shared_eval.sbatch
# Before the list, a preflight runs the first checkpoint with tiny sizes (throwaway output) and the job stops if it fails.
# Writes <run>/shared.json after every section and appends to <run>/shared.log; results.json is not touched.
#SBATCH -J krs-shared
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PY=/oscar/home/exu51/opsd-venv/bin/python
export HF_HOME=/oscar/scratch/exu51/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
W=/oscar/scratch/exu51/krs-runs
case "${LANE:-}" in
  A) RUNS="$W/w2/vanilla-s0 $W/w2/pkm_replace-s0 $W/w2/pkm_parallel-s0 $W/w2/tokmem-s0 $W/w2/hier-s0 $W/w2/attnmem-s0" ;;
  B) RUNS="$W/w2/latemem-s0 $W/w2/latemem_route-s0 $W/w2/latemem_route-s1 $W/w2/pkm_parallel-s1 $W/w3/latemem_route_tqa-s0 $W/w3/latemem_route_neg-s0" ;;
  "") : "${RUNS:?set LANE=A, LANE=B or RUNS=\"<dir> <dir> ...\"}" ;;
  *) echo "unknown LANE=$LANE (A or B)"; exit 2 ;;
esac
mkdir -p logs
echo "[env] node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) git=$(git rev-parse --short HEAD) lane=${LANE:-custom}"
echo "[runs] $RUNS"
first=${RUNS%% *}
if [ "${PREFLIGHT:-1}" = 1 ]; then
  echo "[preflight] tiny sizes on $first $(date +%H:%M:%S)"
  if ! $PY scripts/shared_evals.py --run "$first" --n 4 --n_gen 2 --max_new 3 --n_relearn 4 --relearn_steps 2 --n_edit 4 --edit_steps 2 --out shared_preflight.json; then
    echo "[FAILED] preflight on $first; nothing else run"; exit 1
  fi
  rm -f "$first/shared_preflight.json"
  echo "[preflight] ok $(date +%H:%M:%S)"
fi
fail=0
for RUN in $RUNS; do
  echo "[start] $RUN $(date +%H:%M:%S)"
  # shellcheck disable=SC2086
  if $PY scripts/shared_evals.py --run "$RUN" ${EVAL_ARGS:-} 2>&1 | tee -a "$RUN/shared.log"; then
    echo "[ok] $RUN $(date +%H:%M:%S)"
  else
    echo "[FAILED] $RUN"; fail=1
  fi
done
exit $fail
