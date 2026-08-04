#!/usr/bin/env bash
# Assembles the gpt-oss-20B kv_t3 table from gpt-oss output dirs only.
# Example: bash scripts/gptoss_table.sh [--md GPTOSS_TABLE.md]
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY}
DIRS=""
for d in outputs/gptoss_matched_s0 outputs/gptoss_matched_s1 outputs/gptoss_matched_s2 \
         outputs/gptoss_bt_base outputs/gptoss_bt_text; do
  [ -d "$d" ] && DIRS="${DIRS:+$DIRS,}$d"
done
[ -z "$DIRS" ] && { echo "no gpt-oss output dirs yet"; exit 1; }
echo "### gpt-oss-20B — KV-Skill kv_t3 table"
echo "dirs: $DIRS"
$PY scripts/build_table.py --dirs "$DIRS" --extra_glob "" --baseline_dirs "" "$@"
