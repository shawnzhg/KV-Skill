#!/usr/bin/env bash
# Full-GPU work queue: waits for enough free GPU memory, then runs the LongHealth, hard-math,
# and prefix-baseline jobs in sequence. Idempotent and resume-safe.
# Example: bash scripts/run_night.sh
set -uo pipefail
cd "$(dirname "$0")/.."

export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY}
MATH=aime,jeebench,theoremqa

wait_for_gpu() {  # $1 = MiB required
  while true; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    [ "$FREE" -ge "$1" ] && { echo "[$(date)] ${FREE}MiB free -> proceeding"; return 0; }
    echo "[$(date)] only ${FREE}MiB free (need $1) — waiting 10 min"; sleep 600
  done
}

reg_done() {  # $1 = dir, $2 = expected skill count
  $PY - "$1" "$2" <<'EOF'
import sys, torch
try:
    ck = torch.load(f"{sys.argv[1]}/interface_registered.pt", map_location="cpu")
    sys.exit(0 if len(ck.get("registered", [])) >= int(sys.argv[2]) else 1)
except Exception:
    sys.exit(1)
EOF
}

# ---------------- J1: LongHealth (large-doc demonstrator) --------------------
if [ ! -f outputs/longhealth_kv/result.json ]; then
  echo "=== J1 LongHealth registration + full eval $(date) ==="
  until [ -f outputs/longhealth_kv/result.json ]; do
    wait_for_gpu 20000
    $PY scripts/longhealth_kv.py --steps 1200 --slots 1024 --out outputs/longhealth_kv && break
    echo "[$(date)] J1 attempt failed — retrying"; sleep 600
  done
fi

# ---------------- J1b: LongHealth seeds 1,2 (multi-seed rigor) ---------------
for S in 1 2; do
  if [ ! -f outputs/longhealth_kv_s$S/result.json ]; then
    echo "=== J1b LongHealth seed $S $(date) ==="
    until [ -f outputs/longhealth_kv_s$S/result.json ]; do
      wait_for_gpu 20000
      $PY scripts/longhealth_kv.py --steps 1200 --slots 1024 --seed $S \
          --conds kv_t3,wrong_t3 --out outputs/longhealth_kv_s$S && break
      echo "[$(date)] J1b seed $S failed — retrying"; sleep 600
    done
  fi
done

# ---------------- J2: register the 3 hard-math skills, 3 seeds ---------------
for S in 0 1 2; do
  REG=outputs/registered_math3_s$S
  if ! reg_done $REG 3; then
    echo "=== J2 math registration seed $S $(date) ==="
    until reg_done $REG 3; do
      wait_for_gpu 20000
      $PY scripts/register_benchmarks.py --ckpt outputs/uni_diverse_full/interface_best.pt \
          --seed $S --out $REG --only $MATH --no_eval
      reg_done $REG 3 && break
      echo "[$(date)] seed $S incomplete — retrying"; sleep 600
    done
  fi
  echo "=== J2 seed $S matched eval $(date) ==="
  $PY scripts/eval_matched_all.py --tasks $MATH --conds kv_t3,wrong_t3 \
      --t3 $REG/interface_registered.pt --t3_all --n 60 --sample_seed 0 \
      --out outputs/matched_hard_s$S
done

# ---------------- J3: SoftSkill prefix baseline on Qwen3.5-4B ----------------
SS=${KVSKILL_REGISTRATION_ROOT}/../SoftSkill
export PYTHONPATH=$SS/.deps_qwen35:$SS
[ -f $SS/outputs/softskill_searchqa_qwen35/best_prefix.pt ] || {
  wait_for_gpu 20000
  (cd $SS && $PY scripts/train_soft_prefix.py --config configs/searchqa/soft_prefix.yaml \
      --split_dir data/searchqa_split --model_name Qwen/Qwen3.5-4B \
      --cfg-options soft_prefix.inference_backend=local_hf \
      --out_root outputs/softskill_searchqa_qwen35); }
[ -f $SS/outputs/softskill_livemath_qwen35/best_prefix.pt ] || {
  wait_for_gpu 20000
  (cd $SS && $PY scripts/train_soft_prefix.py --config configs/livemathematicianbench/soft_prefix.yaml \
      --split_dir ${KVSKILL_REGISTRATION_ROOT}/../KV_skill/data/livemathematicianbench_split \
      --model_name Qwen/Qwen3.5-4B --cfg-options soft_prefix.inference_backend=local_hf \
      --out_root outputs/softskill_livemath_qwen35); }
[ -f outputs/matched_eval_prefix/searchqa_prefix_n300_b2048.json ] || \
  $PY scripts/eval_prefix_matched.py --task searchqa \
      --prefix $SS/outputs/softskill_searchqa_qwen35/best_prefix.pt \
      --n 300 --budget 2048 --sample_seed 0 --out outputs/matched_eval_prefix
[ -f outputs/matched_eval_prefix/livemath_prefix_n124_b6144.json ] || \
  $PY scripts/eval_prefix_matched.py --task livemath \
      --prefix $SS/outputs/softskill_livemath_qwen35/best_prefix.pt \
      --n 0 --budget 6144 --out outputs/matched_eval_prefix

# ---------------- J4: multi-seed wrong_t3 on the six MCQ tasks ---------------
for S in 1 2; do
  $PY scripts/eval_matched_all.py --tasks csqa,openbookqa,arc,sciq,qasc,boolq \
      --conds wrong_t3 --t3 outputs/registered_bench9_s$S/interface_registered.pt --t3_all \
      --n 300 --sample_seed 0 --out outputs/matched_kvskill_s$S
done

echo "=== NIGHT QUEUE COMPLETE $(date) ==="
