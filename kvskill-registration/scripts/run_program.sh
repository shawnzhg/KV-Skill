#!/bin/bash
# Runs the full remaining registration/eval program (T1-T6) in dependency order.
# Each stage skips itself if its output already exists.
# Example: bash scripts/run_program.sh --stage hard
set -u
cd ${KVSKILL_REGISTRATION_ROOT}
PY=python
STAGE="${2:-all}"
run () { echo -e "\n\n##### $* #####\n"; "$@" || echo "!!! stage failed: $* (continuing)"; }

# ---------- T1: LongHealth large-doc demonstrator ----------
if [ "$STAGE" = all ] || [ "$STAGE" = longhealth ]; then
  if [ ! -f outputs/longhealth_kv_s0/result.json ]; then
    run $PY scripts/longhealth_kv.py --steps 1200 --slots 1024 --seed 0 --out outputs/longhealth_kv_s0
  fi
  for s in 1 2; do
    [ -f outputs/longhealth_kv_s$s/result.json ] || \
      run $PY scripts/longhealth_kv.py --steps 1200 --slots 1024 --seed $s --out outputs/longhealth_kv_s$s
  done
fi

# ---------- T2: hard-math headroom probe (gates whether they enter the table) ----------
if [ "$STAGE" = all ] || [ "$STAGE" = hard ]; then
  [ -s outputs/headroom_hard.json ] || \
    run $PY scripts/headroom_hard.py --tasks aime,jeebench,theoremqa --n 25 --budget 3072 \
        --out outputs/headroom_hard.json
fi

# ---------- T3: register the new tasks into each seed's shared adapter ----------
if [ "$STAGE" = all ] || [ "$STAGE" = register ]; then
  for s in 0 1 2; do
    mkdir -p outputs/registered_bench12_s$s
    [ -f outputs/registered_bench12_s$s/interface_registered.pt ] || \
      cp outputs/registered_bench9_s$s/interface_registered.pt outputs/registered_bench12_s$s/
    run $PY scripts/register_benchmarks.py --ckpt outputs/uni_diverse_full/interface_best.pt \
        --seed $s --no_eval --out outputs/registered_bench12_s$s
  done
fi

# ---------- T3b: matched-budget eval of the new tasks, 3 seeds ----------
if [ "$STAGE" = all ] || [ "$STAGE" = evalhard ]; then
  for s in 0 1 2; do
    [ -f outputs/registered_bench12_s$s/interface_registered.pt ] || continue
    run $PY scripts/eval_matched_all.py --tasks aime,jeebench,theoremqa \
        --conds base,text,kv_t3,wrong_t3 --t3 outputs/registered_bench12_s$s/interface_registered.pt \
        --t3_all --n 0 --out outputs/matched_hard_s$s
  done
fi

# ---------- T3c: forgetting check -- re-eval the original 9 on the extended adapter ----------
if [ "$STAGE" = all ] || [ "$STAGE" = recheck ]; then
  for s in 0 1 2; do
    [ -f outputs/registered_bench12_s$s/interface_registered.pt ] || continue
    run $PY scripts/eval_matched_all.py --tasks csqa,openbookqa,arc,sciq,qasc,boolq,gpqa \
        --conds kv_t3 --t3 outputs/registered_bench12_s$s/interface_registered.pt --t3_all --n 200 \
        --out outputs/matched_bench12_s$s
  done
fi

# ---------- T5: multi-seed wrong_t3 on the six MCQ tasks ----------
if [ "$STAGE" = all ] || [ "$STAGE" = wrongseeds ]; then
  for s in 1 2; do
    run $PY scripts/eval_matched_all.py --tasks csqa,openbookqa,arc,sciq,qasc,boolq --conds wrong_t3 \
        --t3 outputs/registered_bench9_s$s/interface_registered.pt --t3_all --n 300 \
        --out outputs/matched_kvskill_s$s
  done
fi

# ---------- T6: assemble the table ----------
run $PY scripts/build_table.py --md KV_T3_TABLE.md
echo -e "\n##### PROGRAM COMPLETE — see KV_T3_TABLE.md #####"
