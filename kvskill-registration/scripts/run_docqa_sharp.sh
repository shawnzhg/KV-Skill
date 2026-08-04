#!/usr/bin/env bash
# Ablation: sharp (softmax) vs blurry (linear) read on document-grounded skills.
# Example: bash scripts/run_docqa_sharp.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY}

run_sharp() {  # $1=dataset $2=slots $3=out $4=need
  [ -f "$3/result.json" ] && { echo "[$(date)] SKIP $3"; return 0; }
  until [ -f "$3/result.json" ]; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if [ "$FREE" -lt "$4" ]; then echo "[$(date)] ${FREE}MiB free — wait 5m: $3"; sleep 300; continue; fi
    echo "[$(date)] ${FREE}MiB — SHARP READ $1 slots=$2 -> $3"
    $PY scripts/longhealth_kv.py --dataset "$1" --seed 0 --slots "$2" --long_mode pool \
        --read_softmax --read_temp 12.0 --steps 1200 \
        --conds "kv_t3,wrong_t3" --out "$3" && break
    echo "[$(date)] failed $3 — retry 5m"; sleep 300
  done
}

run_sharp longhealth 1024 outputs/lh_sharp_s0_n1024 18000
run_sharp quality    1024 outputs/qual_sharp_s0_n1024 12000
echo "=== SHARP-READ ABLATION COMPLETE $(date) ==="
