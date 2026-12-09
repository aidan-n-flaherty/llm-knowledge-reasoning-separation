#!/bin/bash
# usage: dense/run_dense.sh <run-name> <train_dense.py args...>   (resumable from last.pt); then evals_dense.py
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 TRITON_CACHE_DIR=/tmp/krs_triton_dense TORCHINDUCTOR_CACHE_DIR=/tmp/krs_inductor_dense HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
name=$1; shift
R=../../../runs/pretrain/$name
../../../.venv/bin/python train_dense.py --run $R "$@"
[ -f $R/final.pt ] && [ ! -f $R/evals.json ] && ../../../.venv/bin/python evals_dense.py --run $R
echo ALL_DONE
