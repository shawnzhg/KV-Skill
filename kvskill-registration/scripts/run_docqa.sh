#!/usr/bin/env bash
# Doc-grounded kv_t3 runs on LongHealth/QuALITY with full-document coverage (long_mode=pool),
# sweeping slot count on seed 0 then running kv-only conditions on seeds 1-2.
# Example: bash scripts/run_docqa.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY}

run_one() {  # $1=dataset $2=seed $3=slots $4=conds $5=outdir $6=need_MiB
  [ -f "$5/result.json" ] && { echo "[$(date)] SKIP $5 (done)"; return 0; }
  until [ -f "$5/result.json" ]; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if [ "$FREE" -lt "$6" ]; then echo "[$(date)] ${FREE}MiB free (<$6) — wait 4m: $5"; sleep 240; continue; fi
    echo "[$(date)] ${FREE}MiB free — RUN $1 seed=$2 slots=$3 conds=$4 -> $5"
    $PY scripts/longhealth_kv.py --dataset "$1" --seed "$2" --slots "$3" --long_mode pool \
        --conds "$4" --steps 1200 --out "$5" && break
    echo "[$(date)] failed: $5 — retry in 4m"; sleep 240
  done
}

# ---- slot sweep on LongHealth seed 0 ----
for SL in 1024 2048; do
  run_one longhealth 0 $SL "base,text,kv_t3,wrong_t3" outputs/lh_pool_s0_n$SL 18000
done

# ---- QuALITY seed 0, full conditions (docs ~5.4k tok) ----
run_one quality 0 1024 "base,text,kv_t3,wrong_t3" outputs/qual_pool_s0_n1024 12000

# ---- extra seeds: kv-only ----
for S in 1 2; do
  run_one longhealth $S 2048 "kv_t3,wrong_t3" outputs/lh_pool_s${S}_n2048 18000
  run_one quality    $S 1024 "kv_t3,wrong_t3" outputs/qual_pool_s${S}_n1024 12000
done

echo "=== DOC-QA SUITE COMPLETE $(date) ==="
