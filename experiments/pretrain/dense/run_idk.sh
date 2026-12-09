#!/bin/bash
# usage: dense/run_idk.sh <run-name> <train_idk.py args...>   (resumable); then evals_dense.py and evals_idk.py
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 TRITON_CACHE_DIR=/tmp/krs_triton_dense TORCHINDUCTOR_CACHE_DIR=/tmp/krs_inductor_dense HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
name=$1; shift
R=../../../runs/pretrain/$name
../../../.venv/bin/python train_idk.py --run $R "$@"
[ -f $R/final.pt ] && [ ! -f $R/evals.json ] && ../../../.venv/bin/python evals_dense.py --run $R
[ -f $R/final.pt ] && [ ! -f $R/idk_evals.json ] && ../../../.venv/bin/python evals_idk.py --runs $R
echo ALL_DONE
