#!/bin/bash
# GPU job, LoRA arm (exploratory, seed 0 only): shared part = rank-16 LoRA on MLP gate/up/down, lr 2e-4 for both parts.
# outputs land in results/runs/; move them to results/lora_arm_s0/ (analyze.py lora reads that dir).
# These runs predate the masked pass and the bf16 base, hence the flags below (KL used bs 8 / max_len 160 then; now 6 / 128).
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
PY=../../.venv/bin/python
for s in ${SEEDS:-0}; do for c in ${CONDS:-B0 B1 B1p}; do
  [ -f results/lora_arm_s0/${c}_s$s.json ] && continue
  echo "=== $c seed $s"; $PY -u routed.py --cond $c --seed $s --s_mode lora --lr 2e-4 --lr_s 2e-4 --mask_pass 0 --base_bf16 0 --bs_kl 8 --vram_gb 13 2>&1 | grep --line-buffered -v "Loading\|falling\|Using the latest\|Found the latest"
done; done
echo ALL_DONE
