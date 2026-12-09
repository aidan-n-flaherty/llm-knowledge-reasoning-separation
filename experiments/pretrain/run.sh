#!/bin/bash
# usage: run.sh <run-name> <train.py args...>   (resumable: re-running continues from last.pt)
# then runs the full evals on the final checkpoint.
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 TRITON_CACHE_DIR=/tmp/krs_triton TORCHINDUCTOR_CACHE_DIR=/tmp/krs_inductor HF_HUB_OFFLINE=1
name=$1; shift
R=../../runs/pretrain/$name
../../.venv/bin/python train.py --run $R "$@"
[ -f $R/final.pt ] && ../../.venv/bin/python evals.py --run $R
