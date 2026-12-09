#!/bin/bash
# usage: stress/run_stress.sh <run-name> <train_stress.py args...>   (resumable; then full evals.py)
set -e
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 TRITON_CACHE_DIR=/tmp/krs_triton TORCHINDUCTOR_CACHE_DIR=/tmp/krs_inductor HF_HUB_OFFLINE=1
name=$1; shift
R=../../runs/pretrain/$name
../../.venv/bin/python stress/train_stress.py --run $R "$@"
[ -f $R/final.pt ] && [ ! -f $R/evals.json ] && ../../.venv/bin/python evals.py --run $R
echo ALL_DONE
