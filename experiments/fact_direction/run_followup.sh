#!/bin/bash
# follow-up pipeline (GPU job). Stages per model are independent except subspace needs extract_cf.
export HF_HUB_OFFLINE=1 MPLCONFIGDIR=/tmp/mpl MEM_GB=${MEM_GB:-15} PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
PY=../../.venv/bin/python
for m in ${MODELS:-0.8B 2B}; do
  extra=""; [ "$m" = "4B" ] && extra="--bf16"
  echo "=== $m extract_cf"; $PY extract_cf.py --model Qwen/Qwen3.5-$m-Base $extra --bs 16
  echo "=== $m lp_prior"; $PY lp_prior.py --model Qwen/Qwen3.5-$m-Base $extra
  echo "=== $m trace"; $PY causal_trace.py --model Qwen/Qwen3.5-$m-Base $extra
  echo "=== $m subspace"; $PY subspace.py --model Qwen/Qwen3.5-$m-Base $extra
done
echo PIPELINE_DONE
