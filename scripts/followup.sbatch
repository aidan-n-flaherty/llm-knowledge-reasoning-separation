#!/bin/bash
# Follow-up on every finished run, one GPU, sequential: (1) scripts/mi_probe.py -> <run>/mi.json (answer information by layer,
# the report's L8 measured post hoc); (2) the memory-only edit with values-only training -> <run>/shared_edit_values.json
# (Adi's / Louis's protocol; the lanes trained all memory parameters).
#   cd /oscar/home/exu51/projects/llm-knowledge-reasoning-separation && sbatch scripts/followup.sbatch
#   RUNS="..." MI_ARGS="--n_train 64 --n_test 16 --n_oracle 16 --steps 20" EDIT_ARGS="--n_edit 4 --edit_steps 2" sbatch -p gpu-debug -t 0:20:00 scripts/followup.sbatch
#SBATCH -J krs-follow
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PY=/oscar/home/exu51/opsd-venv/bin/python
export HF_HOME=/oscar/scratch/exu51/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
W=/oscar/scratch/exu51/krs-runs
RUNS=${RUNS:-"$W/w2/vanilla-s0 $W/w2/latemem_route-s0 $W/w2/latemem-s0 $W/w2/pkm_parallel-s0 $W/w2/pkm_replace-s0 $W/w2/tokmem-s0 $W/w2/hier-s0 $W/w2/attnmem-s0 $W/w2/latemem_route-s1 $W/w2/pkm_parallel-s1 $W/w3/latemem_route_tqa-s0 $W/w3/latemem_route_neg-s0"}
mkdir -p logs
echo "[env] node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) git=$(git rev-parse --short HEAD)"
fail=0
for RUN in $RUNS; do
  echo "[start] $RUN $(date +%H:%M:%S)"
  # shellcheck disable=SC2086
  if $PY scripts/mi_probe.py --run "$RUN" ${MI_ARGS:-} 2>&1 | tee -a "$RUN/mi.log"; then echo "[ok] mi $RUN $(date +%H:%M:%S)"; else echo "[FAILED] mi $RUN"; fail=1; fi
  if [ "${SKIP_EDIT:-0}" != 1 ]; then
    # shellcheck disable=SC2086
    if $PY scripts/shared_evals.py --run "$RUN" --skip table,lens,relearn --edit_params values --out shared_edit_values.json ${EDIT_ARGS:-} 2>&1 | tee -a "$RUN/shared.log"; then
      echo "[ok] edit-values $RUN $(date +%H:%M:%S)"; else echo "[FAILED] edit-values $RUN"; fail=1; fi
  fi
done
exit $fail
