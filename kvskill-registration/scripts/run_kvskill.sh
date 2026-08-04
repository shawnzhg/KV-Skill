#!/usr/bin/env bash
# Registers derived KV skills into one shared adapter across 9 benchmarks and 3 seeds,
# then runs matched-budget evals with wrong-skill identity controls; idempotent and
# resume-safe at task/item granularity. Example: bash scripts/run_kvskill.sh
set -uo pipefail
cd "$(dirname "$0")/.."

export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY}
SS=${KVSKILL_REGISTRATION_ROOT}/../SoftSkill
ALL9=searchqa,livemath,csqa,openbookqa,arc,sciq,qasc,boolq,gpqa

if pgrep -f "register_benchmark[s]|eval_matched_al[l]|eval_prefix_matche[d]|train_soft_prefi[x]" >/dev/null; then
  echo "KV-Skill pipeline already running:"; pgrep -af "register_benchmark[s]|eval_matched_al[l]"
  exit 1
fi

reg_complete() {  # true iff all 9 skills are in the rolling artifact
  $PY - "$1" <<'EOF'
import sys, torch
try:
    ck = torch.load(f"{sys.argv[1]}/interface_registered.pt", map_location="cpu")
    sys.exit(0 if len(ck.get("registered", [])) >= 9 else 1)
except Exception:
    sys.exit(1)
EOF
}

for S in 0 1 2; do
  REG=outputs/registered_bench9_s$S
  echo "== SEED $S: registration (9 skills, sequential + replay) =="
  # retries resume at the next unregistered skill rather than restarting the seed
  until reg_complete $REG; do
    $PY scripts/register_benchmarks.py --ckpt outputs/uni_diverse_full/interface_best.pt \
        --seed $S --out $REG --no_eval
    reg_complete $REG && break
    echo "[$(date)] seed $S registration incomplete (likely GPU contention) — retrying in 30 min"
    sleep 1800
  done
  echo "== SEED $S: registration COMPLETE =="

  echo "== SEED $S: matched evals =="
  if [ "$S" = "0" ]; then
    # tasks still missing base/text get the full 4-condition table
    $PY scripts/eval_matched_all.py --tasks arc,sciq,qasc,boolq,gpqa \
        --conds base,text,kv_t3,wrong_t3 --t3 $REG/interface_registered.pt --t3_all \
        --n 300 --sample_seed 0 --out outputs/matched_eval_all
    # tasks with base/text already measured get kv_t3 + wrong_t3 only
    $PY scripts/eval_matched_all.py --tasks searchqa,livemath,csqa,openbookqa \
        --conds kv_t3,wrong_t3 --t3 $REG/interface_registered.pt --t3_all \
        --n 300 --sample_seed 0 --out outputs/matched_kvskill_s0
  else
    # kv_t3 everywhere; wrong_t3 on the headroom tasks
    $PY scripts/eval_matched_all.py --tasks searchqa,livemath,gpqa \
        --conds kv_t3,wrong_t3 --t3 $REG/interface_registered.pt --t3_all \
        --n 300 --sample_seed 0 --out outputs/matched_kvskill_s$S
    $PY scripts/eval_matched_all.py --tasks csqa,openbookqa,arc,sciq,qasc,boolq \
        --conds kv_t3 --t3 $REG/interface_registered.pt --t3_all \
        --n 300 --sample_seed 0 --out outputs/matched_kvskill_s$S
  fi
done

echo "== SoftSkill prefix baseline on Qwen3.5-4B =="
export PYTHONPATH=$SS/.deps_qwen35:$SS
[ -f $SS/outputs/softskill_searchqa_qwen35/best_prefix.pt ] || \
  (cd $SS && $PY scripts/train_soft_prefix.py --config configs/searchqa/soft_prefix.yaml \
      --split_dir data/searchqa_split --model_name Qwen/Qwen3.5-4B \
      --cfg-options soft_prefix.inference_backend=local_hf \
      --out_root outputs/softskill_searchqa_qwen35)
[ -f $SS/outputs/softskill_livemath_qwen35/best_prefix.pt ] || \
  (cd $SS && $PY scripts/train_soft_prefix.py --config configs/livemathematicianbench/soft_prefix.yaml \
      --split_dir ${KVSKILL_REGISTRATION_ROOT}/../KV_skill/data/livemathematicianbench_split \
      --model_name Qwen/Qwen3.5-4B \
      --cfg-options soft_prefix.inference_backend=local_hf \
      --out_root outputs/softskill_livemath_qwen35)
[ -f outputs/matched_eval_prefix/searchqa_prefix_n300_b2048.json ] || \
  $PY scripts/eval_prefix_matched.py --task searchqa \
      --prefix $SS/outputs/softskill_searchqa_qwen35/best_prefix.pt \
      --n 300 --budget 2048 --sample_seed 0 --out outputs/matched_eval_prefix
[ -f outputs/matched_eval_prefix/livemath_prefix_n124_b6144.json ] || \
  $PY scripts/eval_prefix_matched.py --task livemath \
      --prefix $SS/outputs/softskill_livemath_qwen35/best_prefix.pt \
      --n 0 --budget 6144 --out outputs/matched_eval_prefix

echo "== KV-SKILL PIPELINE COMPLETE $(date) =="
