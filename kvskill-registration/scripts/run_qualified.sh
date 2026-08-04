#!/usr/bin/env bash
# kv_t3 on the datasets that passed the headroom gate (see scripts/headroom_hard.py): per
# task x 3 seeds, register into a shared adapter then run a matched-budget eval; seed 0 also
# carries base/text. Registrations serialize through /tmp/docqa_registration.lock.
# Example: bash scripts/run_qualified.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY}

reg_done() { $PY - "$1" "$2" <<'EOF'
import sys, torch
try:
    ck = torch.load(f"{sys.argv[1]}/interface_registered.pt", map_location="cpu")
    sys.exit(0 if len(ck.get("registered", [])) >= int(sys.argv[2]) else 1)
except Exception:
    sys.exit(1)
EOF
}

register_locked() {  # $1=only-list $2=seed $3=out $4=n_skills
  until reg_done "$3" "$4"; do
    flock /tmp/docqa_registration.lock bash -c "
      FREE=\$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
      [ \"\$FREE\" -lt 28000 ] && { echo \"[\$(date)] $3: \${FREE}MiB — release\"; exit 9; }
      echo \"[\$(date)] $3: \${FREE}MiB — REGISTER $1 seed $2\"
      $PY scripts/register_benchmarks.py --ckpt outputs/uni_diverse_full/interface_best.pt \
          --seed $2 --out $3 --only $1 --no_eval
    "
    reg_done "$3" "$4" && break
    echo "[$(date)] $3 incomplete — retry 5m"; sleep 300
  done
}

# ---- hotpotqa: 3 seeds --------------------------------------------------------
for S in 0 1 2; do
  register_locked hotpotqa $S outputs/registered_hotpot_s$S 1
  C="kv_t3,wrong_t3"; [ "$S" = "0" ] && C="base,text,kv_t3,wrong_t3"
  $PY scripts/eval_matched_all.py --tasks hotpotqa --conds $C \
      --t3 outputs/registered_hotpot_s$S/interface_registered.pt --t3_all \
      --n 300 --sample_seed 0 --out outputs/qualified_hotpot_s$S
done

# ---- theoremqa: full-width evals on the math-queue adapters -------------------
# (registration itself happens in run_rest.sh -> outputs/registered_math_s{0,1,2})
for S in 0 1 2; do
  until reg_done outputs/registered_math_s$S 2; do
    echo "[$(date)] waiting for registered_math_s$S (run_rest.sh)"; sleep 600
  done
  C="kv_t3,wrong_t3"; [ "$S" = "0" ] && C="base,text,kv_t3,wrong_t3"
  $PY scripts/eval_matched_all.py --tasks theoremqa --conds $C \
      --t3 outputs/registered_math_s$S/interface_registered.pt --t3_all \
      --n 150 --sample_seed 0 --out outputs/qualified_thm_s$S
done

echo "=== QUALIFIED-TASK PROGRAMME COMPLETE $(date) ==="
