#!/bin/bash
# Full-size GPU check of all architectures + a re-run of the eval suite on the smoke run.
#   sbatch scripts/check.sbatch
#SBATCH -J krs-check
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 0:40:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PY=/oscar/home/exu51/opsd-venv/bin/python
export HF_HOME=/oscar/scratch/exu51/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
echo "[env] node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
$PY scripts/gpu_check.py
$PY evals.py --run /oscar/scratch/exu51/krs-runs/smoke/pkm_parallel-s0 --n 8 --n_nll 32 --n_coqa 16 --relearn_steps 10 --n_edit 2
echo "[done] check"
