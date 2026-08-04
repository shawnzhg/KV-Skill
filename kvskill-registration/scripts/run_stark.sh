#!/usr/bin/env bash
# Registers STaRK schema skills (Prime/MAG x rerank/type) into one shared adapter per seed,
# then runs matched-budget evals with a cross-domain wrong-skill control. Idempotent and
# resume-safe: registration resumes per task, eval resumes per item.
# Example: HUB=openai/gpt-oss-20b SEEDS=0 bash scripts/run_stark.sh
set -uo pipefail
cd "$(dirname "$0")/.."

export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HUB_CACHE}
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY}

STARK3=stark_prime,stark_prime_type,stark_mag
N_SKILLS=3
HUB="${HUB:-Qwen/Qwen3.5-4B}"
if [ "$HUB" = "Qwen/Qwen3.5-4B" ]; then HUBTAG=""; else
  HUBTAG="_$(echo "$HUB" | sed -E 's#.*/##; s/[^A-Za-z0-9]//g' | tr 'A-Z' 'a-z')"
fi
BASE_CKPT="${BASE_CKPT:-outputs/uni_diverse_full/interface_best.pt}"
SEEDS="${SEEDS:-0 1 2}"
NEVAL="${NEVAL:-300}"
# must match between registration and eval
SLOTS="${SLOTS:-1024}"

seed_busy() {
  pgrep -f "(register_benchmarks|eval_matched_all)\.py.*stark_s$1([^0-9]|$)" >/dev/null
}

# ---- data guard: fail loudly BEFORE requesting a GPU ----
for d in data/stark_prime_split data/stark_prime_type_split data/stark_mag_split; do
  [ -f "$d/train/items.json" ] && [ -f "$d/test/items.json" ] || { echo "MISSING $d -- run scripts/data/prepare_stark.py first"; exit 1; }
done
for f in data/skills/stark_prime_skill.md data/skills/stark_mag_skill.md "$BASE_CKPT"; do
  [ -f "$f" ] || { echo "MISSING $f"; exit 1; }
done

reg_complete() {  # true iff all N_SKILLS STaRK skills are in the rolling artifact
  $PY - "$1" "$N_SKILLS" <<'PYEOF'
import sys, torch
try:
    ck = torch.load(f"{sys.argv[1]}/interface_registered.pt", map_location="cpu")
    sys.exit(0 if len(ck.get("registered", [])) >= int(sys.argv[2]) else 1)
except Exception:
    sys.exit(1)
PYEOF
}

for S in $SEEDS; do
  REG=outputs/registered_stark${HUBTAG}_s$S
  if seed_busy "$S"; then
    echo "== SEED $S already being processed by another job -- skipping =="
    pgrep -af "(register_benchmarks|eval_matched_all)\.py.*stark_s$S([^0-9]|$)"
    continue
  fi
  echo "== SEED $S: registering $N_SKILLS STaRK schema skills (300 steps each, slots=$SLOTS, hub=$HUB) =="
  until reg_complete $REG; do
    $PY scripts/register_benchmarks.py --hub "$HUB" --ckpt $BASE_CKPT --only $STARK3 \
        --slots $SLOTS --steps 300 --seed $S --out $REG --no_eval
    reg_complete $REG && break
    echo "[$(date)] seed $S registration incomplete (likely GPU contention) -- retrying in 30 min"
    sleep 1800
  done
  echo "== SEED $S: registration COMPLETE =="

  if [ "$S" = "0" ]; then CONDS=base,text,kv_t3,wrong_t3; else CONDS=kv_t3,wrong_t3; fi
  echo "== SEED $S: matched eval ($CONDS, n=$NEVAL, hub=$HUB) =="
  $PY scripts/eval_matched_all.py --hub "$HUB" --tasks $STARK3 --conds $CONDS \
      --slots $SLOTS --t3_all --t3 $REG/interface_registered.pt \
      --n $NEVAL --sample_seed 0 --out outputs/matched_stark${HUBTAG}_s$S
done

echo "STARK PROGRAMME DONE (hub: $HUB, seeds: $SEEDS)"
