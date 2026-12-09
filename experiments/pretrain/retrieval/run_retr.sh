#!/bin/bash
# usage: run_retr.sh <run-name> <train_retr.py args...>   (resumable from last.pt) ; then evals_retr.py on final.pt
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 TRITON_CACHE_DIR=/tmp/krs_triton_retr TORCHINDUCTOR_CACHE_DIR=/tmp/krs_inductor_retr HF_HUB_OFFLINE=1
name=$1; shift
R=../../../runs/pretrain/$name
../../../.venv/bin/python train_retr.py --run $R "$@"
[ -f $R/final.pt ] && ../../../.venv/bin/python evals_retr.py --run $R
exit 0
