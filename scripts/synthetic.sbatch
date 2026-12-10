#!/bin/bash
# Adi's synthetic benchmark (synthetic_tests/, from origin/adi) run on every architecture of this branch.
#   cd /oscar/home/exu51/projects/llm-knowledge-reasoning-separation && sbatch scripts/synthetic.sbatch   # pilot preset, seeds 0 1 2, then the full preset for seed 0
#   PRESETS=pilot SEEDS=0 EXTRA="--steps 20 --edit-steps 5" sbatch -p gpu-debug -t 0:15:00 scripts/synthetic.sbatch
# Outputs: $OUT/<preset>-s<seed>/<arch>-<variant>/metrics.json (+ metrics.csv per run directory).
#SBATCH -J krs-synth
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PY=/oscar/home/exu51/opsd-venv/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
OUT=${OUT:-/oscar/scratch/exu51/krs-runs/synthetic}
ARCHS=${ARCHS:-"pkm_replace pkm_parallel tokmem hier attnmem latemem latemem_route"}
SEEDS=${SEEDS:-"0 1 2"}
PRESETS=${PRESETS:-"pilot full"}
EXTRA=${EXTRA:-}
echo "[env] node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) git=$(git rev-parse --short HEAD) out=$OUT"
fail=0
for PRESET in $PRESETS; do
  for SEED in $SEEDS; do
    [ "$PRESET" = full ] && [ "$SEED" != 0 ] && continue      # the full preset only for seed 0 (time)
    D=$OUT/$PRESET-s$SEED
    [ -e "$D/metrics.csv" ] && { echo "[skip] $D done"; continue; }
    rm -rf "$D"
    echo "[start] $PRESET seed $SEED $(date +%H:%M:%S)"
    # shellcheck disable=SC2086
    if $PY -m synthetic_tests --preset "$PRESET" --seed "$SEED" --arch $ARCHS --models proposed pkm standard --out "$D" $EXTRA 2>&1 | tee "$OUT/$PRESET-s$SEED.log"; then
      echo "[ok] $PRESET seed $SEED $(date +%H:%M:%S)"
    else
      echo "[FAILED] $PRESET seed $SEED"; fail=1
    fi
  done
done
exit $fail
