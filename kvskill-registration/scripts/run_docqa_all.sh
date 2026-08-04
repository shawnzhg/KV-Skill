#!/usr/bin/env bash
# Full document-grounded programme, serialized through scripts/docqa_lock.sh: a 2x2 ablation
# (slot count x linear-vs-softmax read) plus multi-seed columns on LongHealth and QuALITY.
# Example: bash scripts/run_docqa_all.sh
set -uo pipefail
cd "$(dirname "$0")/.."
L=scripts/docqa_lock.sh

# ---- LongHealth ----
bash $L longhealth 0 1024 "base,text,kv_t3,wrong_t3" outputs/lh_pool_s0_n1024
bash $L longhealth 0 1024 "kv_t3,wrong_t3"           outputs/lh_sharp_s0_n1024 --read_softmax
bash $L longhealth 0 2048 "kv_t3,wrong_t3"           outputs/lh_pool_s0_n2048

# ---- QuALITY ----
bash $L quality 0 1024 "base,text,kv_t3,wrong_t3" outputs/qual_pool_s0_n1024
bash $L quality 0 1024 "kv_t3,wrong_t3"           outputs/qual_sharp_s0_n1024 --read_softmax

# ---- extra seeds on the LINEAR arms ----
for S in 1 2; do
  bash $L longhealth $S 1024 "kv_t3,wrong_t3" outputs/lh_pool_s${S}_n1024
  bash $L quality    $S 1024 "kv_t3,wrong_t3" outputs/qual_pool_s${S}_n1024
done

echo "=== DOC-QA PROGRAMME COMPLETE $(date) ==="
