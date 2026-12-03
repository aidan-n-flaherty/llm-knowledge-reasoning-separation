#!/bin/bash
# Re-run the evaluation suite on an existing run directory (after an evals.py change).
#   RUN=/oscar/scratch/exu51/krs-runs/w2/hier-s0 sbatch scripts/eval.sbatch
#   RUN=... EVAL_ARGS="--n 8 --n_nll 32 --n_coqa 16 --relearn_steps 10 --n_edit 2" sbatch -p gpu-debug -t 0:20:00 scripts/eval.sbatch
#SBATCH -J krs-eval
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PY=/oscar/home/exu51/opsd-venv/bin/python
export HF_HOME=/oscar/scratch/exu51/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
echo "[env] node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) run=$RUN"
# shellcheck disable=SC2086
$PY evals.py --run "$RUN" ${EVAL_ARGS:---n 120 --n_edit 10} 2>&1 | tee -a "$RUN/eval.log"
echo "[done] $RUN"
