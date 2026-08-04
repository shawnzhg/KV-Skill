#!/usr/bin/env bash
# Runs one document-grounded kv_t3 registration, serialized via flock.
# Example: bash scripts/docqa_lock.sh <dataset> <seed> <slots> <conds> <outdir> [extra args...]
set -uo pipefail
cd "$(dirname "$0")/.."
DS=$1; SEED=$2; SLOTS=$3; CONDS=$4; OUT=$5; shift 5

[ -f "$OUT/result.json" ] && { echo "[$(date)] SKIP $OUT (done)"; exit 0; }

export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY}

until [ -f "$OUT/result.json" ]; do
  flock /tmp/docqa_registration.lock bash -c "
    FREE=\$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if [ \"\$FREE\" -lt 20000 ]; then echo \"[\$(date)] ${OUT}: only \${FREE}MiB free — releasing lock, retry\"; exit 9; fi
    echo \"[\$(date)] ${OUT}: \${FREE}MiB free — RUN (lock held)\"
    $PY scripts/longhealth_kv.py --dataset $DS --seed $SEED --slots $SLOTS \
        --long_mode pool --steps 1200 --conds '$CONDS' --out $OUT $*
  "
  rc=$?
  [ -f "$OUT/result.json" ] && break
  echo "[$(date)] $OUT: attempt rc=$rc — retry in 5m"; sleep 300
done
echo "[$(date)] DONE $OUT"
