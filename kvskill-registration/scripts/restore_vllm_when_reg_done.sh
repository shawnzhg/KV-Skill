#!/usr/bin/env bash
# Restores the vLLM scheduler's crontab once two in-flight registrations finish.
# Example: bash scripts/restore_vllm_when_reg_done.sh
D=${KVSKILL_REGISTRATION_ROOT}
BK=$D/outputs/crontab.backup.20260728_131526
LOG=$D/outputs/vllm_restore.log

echo "[$(date)] watcher: waiting for longhealth_kv + quality_kv_s0 registrations" >> "$LOG"
while true; do
  A=0; B=0
  [ -f "$D/outputs/longhealth_kv/interface_registered.pt" ] && A=1
  [ -f "$D/outputs/quality_kv_s0/interface_registered.pt" ] && B=1
  if ! pgrep -f "longhealth_kv\.py" >/dev/null 2>&1; then A=1; B=1; fi
  if [ "$A" = "1" ] && [ "$B" = "1" ]; then
    if crontab "$BK"; then
      echo "[$(date)] RESTORED vLLM scheduler crontab (registrations complete)" >> "$LOG"
      crontab -l >> "$LOG" 2>&1
      echo "[$(date)] vLLM starts on the next 5-min tick if inside 08:00-22:00" >> "$LOG"
    else
      echo "[$(date)] ERROR: crontab restore failed" >> "$LOG"
    fi
    exit 0
  fi
  sleep 120
done
