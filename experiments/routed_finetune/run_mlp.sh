#!/bin/bash
# GPU job, main arm: shared part = full-rank deltas on all MLP up/down weights (lr 5e-5), fact block lr 3e-4.
# 1500-step runs (results/extra): add --steps 1500 --tag _long1500
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
PY=../../.venv/bin/python
for s in ${SEEDS:-0 1}; do for c in ${CONDS:-B0 B3 B3p B2 B1}; do
  [ -f results/runs/${c}_s${s}_mlp.json ] && continue
  echo "=== $c seed $s mlp"; $PY -u routed.py --cond $c --seed $s --s_mode mlp --lr ${FLR:-3e-4} --lr_s 5e-5 --vram_gb 13.0 2>&1 | grep --line-buffered -v "Loading\|falling\|Using the latest\|Found the latest"
done; done
echo ALL_DONE
