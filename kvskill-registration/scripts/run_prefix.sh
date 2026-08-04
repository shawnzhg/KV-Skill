#!/usr/bin/env bash
# Trains the SoftSkill prefix baseline on Qwen3.5-4B, then evaluates it on our items.
# Example: bash scripts/run_prefix.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY}
SS=${KVSKILL_REGISTRATION_ROOT}/../SoftSkill
export PYTHONPATH=$SS/.deps_qwen35:$SS

gate() { while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  [ "$FREE" -ge "$1" ] && { echo "[$(date)] ${FREE}MiB -> go"; return 0; }
  echo "[$(date)] ${FREE}MiB (need $1) — wait 10m"; sleep 600; done; }

train_one() {  # $1=config $2=split_dir $3=out_root
  [ -f "$SS/$3/best_prefix.pt" ] && return 0
  until [ -f "$SS/$3/best_prefix.pt" ]; do
    gate 37000
    (cd $SS && $PY scripts/train_soft_prefix.py --config "$1" --split_dir "$2" \
        --model_name Qwen/Qwen3.5-4B --cfg-options soft_prefix.inference_backend=local_hf \
        --out_root "$3") && break
    echo "[$(date)] prefix train failed ($3) — retry 10m"; sleep 600
  done
}

train_one configs/searchqa/soft_prefix.yaml data/searchqa_split outputs/softskill_searchqa_qwen35
train_one configs/livemathematicianbench/soft_prefix.yaml \
    ${KVSKILL_REGISTRATION_ROOT}/../KV_skill/data/livemathematicianbench_split \
    outputs/softskill_livemath_qwen35

[ -f outputs/matched_eval_prefix/searchqa_their400_prefix_n400_b64.json ] || true
$PY scripts/eval_prefix_matched.py --task searchqa \
    --prefix $SS/outputs/softskill_searchqa_qwen35/best_prefix.pt \
    --n 300 --budget 2048 --sample_seed 0 --out outputs/matched_eval_prefix || true
$PY scripts/eval_prefix_matched.py --task livemath \
    --prefix $SS/outputs/softskill_livemath_qwen35/best_prefix.pt \
    --n 0 --budget 6144 --out outputs/matched_eval_prefix || true
echo "=== PREFIX BASELINE COMPLETE $(date) ==="
