#!/usr/bin/env bash
# Remaining non-doc-QA work: hard-math registrations (3 seeds) + the SoftSkill prefix
# baseline. Shares /tmp/docqa_registration.lock with the doc-QA programme.
# Example: bash scripts/run_rest.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY}
SS=${KVSKILL_REGISTRATION_ROOT}/../SoftSkill
MATH=jeebench,theoremqa

reg_done() { $PY - "$1" "$2" <<'EOF'
import sys, torch
try:
    ck = torch.load(f"{sys.argv[1]}/interface_registered.pt", map_location="cpu")
    sys.exit(0 if len(ck.get("registered", [])) >= int(sys.argv[2]) else 1)
except Exception:
    sys.exit(1)
EOF
}

# ---- math registrations, 3 seeds ----
for S in 0 1 2; do
  REG=outputs/registered_math_s$S
  until reg_done $REG 2; do
    flock /tmp/docqa_registration.lock bash -c "
      FREE=\$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
      [ \"\$FREE\" -lt 16000 ] && { echo \"[\$(date)] math s$S: \${FREE}MiB free — release\"; exit 9; }
      echo \"[\$(date)] math s$S: \${FREE}MiB — REGISTER\"
      $PY scripts/register_benchmarks.py --ckpt outputs/uni_diverse_full/interface_best.pt \
          --seed $S --out $REG --only $MATH --no_eval
    "
    reg_done $REG 2 && break
    echo "[$(date)] math s$S incomplete — retry 5m"; sleep 300
  done
  [ -f outputs/matched_math_s$S/theoremqa_n60_b4096.json ] || \
    $PY scripts/eval_matched_all.py --tasks $MATH --conds kv_t3,wrong_t3 \
        --t3 $REG/interface_registered.pt --t3_all --n 60 --sample_seed 0 \
        --out outputs/matched_math_s$S
done

# ---- SoftSkill prefix baseline on Qwen3.5-4B (their trainer, our items) ----
export PYTHONPATH=$SS/.deps_qwen35:$SS
[ -f $SS/outputs/softskill_searchqa_qwen35/best_prefix.pt ] || \
  flock /tmp/docqa_registration.lock bash -c "cd $SS && $PY scripts/train_soft_prefix.py \
      --config configs/searchqa/soft_prefix.yaml --split_dir data/searchqa_split \
      --model_name Qwen/Qwen3.5-4B --cfg-options soft_prefix.inference_backend=local_hf \
      --out_root outputs/softskill_searchqa_qwen35"
[ -f $SS/outputs/softskill_livemath_qwen35/best_prefix.pt ] || \
  flock /tmp/docqa_registration.lock bash -c "cd $SS && $PY scripts/train_soft_prefix.py \
      --config configs/livemathematicianbench/soft_prefix.yaml \
      --split_dir ${KVSKILL_REGISTRATION_ROOT}/../KV_skill/data/livemathematicianbench_split \
      --model_name Qwen/Qwen3.5-4B --cfg-options soft_prefix.inference_backend=local_hf \
      --out_root outputs/softskill_livemath_qwen35"
[ -f outputs/matched_eval_prefix/searchqa_prefix_n300_b2048.json ] || \
  $PY scripts/eval_prefix_matched.py --task searchqa \
      --prefix $SS/outputs/softskill_searchqa_qwen35/best_prefix.pt \
      --n 300 --budget 2048 --sample_seed 0 --out outputs/matched_eval_prefix
[ -f outputs/matched_eval_prefix/livemath_prefix_n124_b6144.json ] || \
  $PY scripts/eval_prefix_matched.py --task livemath \
      --prefix $SS/outputs/softskill_livemath_qwen35/best_prefix.pt \
      --n 0 --budget 6144 --out outputs/matched_eval_prefix

echo "=== REMAINING WORK COMPLETE $(date) ==="
