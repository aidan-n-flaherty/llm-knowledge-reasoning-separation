#!/bin/bash
# Train one architecture with the three-pass harness, then run the evaluation suite on it.
#
#   ARCH=pkm_parallel SEED=0 sbatch scripts/run.sbatch
#   ARCH=vanilla SMOKE=1 sbatch -p gpu-debug -t 0:30:00 scripts/run.sbatch     # tiny end-to-end check
#
# Env knobs (defaults): ARCH=pkm_replace SEED=0 N_FACTS=3000 HOLDOUT=500 N_TRIVIA=4000 TRIVIA_HOLDOUT=500 EPOCHS=50 REPORT_EVERY=10
#   RUNS=/oscar/scratch/exu51/krs-runs  MAX_HOURS=3.5 (clean stop + eval before the 5 h limit)  EVAL_N=120  SMOKE=0
#   CFG=mem_keys=448 (model config overrides)  TAG=_big (suffix for the run directory)
#   N_FACTS=-1 (TriviaQA-only run: no NQ facts, NQ eval groups skipped)
#   N_NEGATIVE=8000 (fourth pass: never-stored TriviaQA questions with memory ON -> refusal; 0 = original three passes)
#   NO_EVAL=1 EXTRA_ARGS="--max_steps 500 --eval_examples 4" REPORT_EVERY=1000  (train-only screening run)
# Resubmitting the same ARCH/SEED resumes from the epoch checkpoint in the run directory.
#SBATCH -J krs
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 05:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

PY=/oscar/home/exu51/opsd-venv/bin/python
export HF_HOME=/oscar/scratch/exu51/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4

ARCH=${ARCH:-pkm_replace}; SEED=${SEED:-0}; N_FACTS=${N_FACTS:-3000}; HOLDOUT=${HOLDOUT:-500}
N_TRIVIA=${N_TRIVIA:-4000}; TRIVIA_HOLDOUT=${TRIVIA_HOLDOUT:-500}; N_NEGATIVE=${N_NEGATIVE:-0}
EPOCHS=${EPOCHS:-50}; REPORT_EVERY=${REPORT_EVERY:-10}; RUNS=${RUNS:-/oscar/scratch/exu51/krs-runs}
MAX_HOURS=${MAX_HOURS:-3.5}; EVAL_N=${EVAL_N:-120}; SMOKE=${SMOKE:-0}; CFG=${CFG:-}; TAG=${TAG:-}
NO_EVAL=${NO_EVAL:-0}            # 1: train only (screening runs)
# shellcheck disable=SC2206
EXTRA=(${EXTRA_ARGS:-})          # extra train.py flags, e.g. EXTRA_ARGS="--max_steps 500 --eval_examples 4"
if [ "$SMOKE" = 1 ]; then
  [ "${N_FACTS:-}" = -1 ] || N_FACTS=256; HOLDOUT=64; N_TRIVIA=256; TRIVIA_HOLDOUT=64; EPOCHS=1; REPORT_EVERY=1; RUNS=$RUNS/smoke; EVAL_N=8
  EXTRA=(--max_steps 12 --eval_examples 4)
fi
OUT=$RUNS/$ARCH$TAG-s$SEED
mkdir -p "$OUT" logs

echo "[env] node=$(hostname) job=${SLURM_JOB_ID:-none} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) git=$(git rev-parse --short HEAD) arch=$ARCH seed=$SEED out=$OUT"
$PY train.py --arch "$ARCH" --seed "$SEED" --n_facts "$N_FACTS" --holdout "$HOLDOUT" \
  --n_trivia "$N_TRIVIA" --trivia_holdout "$TRIVIA_HOLDOUT" --n_negative "$N_NEGATIVE" --epochs "$EPOCHS" \
  --report_every "$REPORT_EVERY" --out "$OUT" --max_hours "$MAX_HOURS" --cfg "$CFG" "${EXTRA[@]}" 2>&1 | tee "$OUT/train.log"

if [ "$NO_EVAL" = 1 ]; then
  echo "[skip] evals (NO_EVAL=1)"
elif [ "$SMOKE" = 1 ]; then
  $PY evals.py --run "$OUT" --n "$EVAL_N" --n_nll 32 --n_coqa 16 --relearn_steps 10 --n_edit 2 2>&1 | tee "$OUT/eval.log"
else
  $PY evals.py --run "$OUT" --n "$EVAL_N" --n_edit 10 2>&1 | tee "$OUT/eval.log"
fi
echo "[done] $OUT"
