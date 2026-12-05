#!/bin/bash
# Exit (one notification) on the first noteworthy event in the adapter study (Qwen3.8-Max teacher + driver); print it.
cd /workspace/qwen4-35b-3a-looped || exit 2
TL=/dev/shm/logs/adapter_study/teacher.log; DL=/dev/shm/logs/adapter_study/driver.log
MV=/dev/shm/logs/adapter_study/stock_sweeps_move.log
t0=$(wc -l < "$TL" 2>/dev/null || echo 0); d0=$(wc -l < "$DL" 2>/dev/null || echo 0); m0=$(wc -l < "$MV" 2>/dev/null || echo 0)
. scripts/openrouter_env.sh
bal() { curl -sS --max-time 20 https://openrouter.ai/api/v1/credits -H "Authorization: Bearer ${OPENROUTER_API_KEY}" 2>/dev/null | /opt/vllm/bin/python -c 'import sys,json; d=json.load(sys.stdin)["data"]; print("%.2f" % (d["total_credits"]-d["total_usage"]))' 2>/dev/null; }
prev=$(bal); n=0
echo "watch armed $(date -u +%FT%TZ): teacher line $t0, driver line $d0, move-log line $m0, balance \$${prev:-?}"
while true; do
  sleep 60; n=$((n+1))
  ev=$(tail -n +$((t0+1)) "$TL" 2>/dev/null | grep -E 'pausing|resuming|< reserve|credits available|Traceback|Error|failed=[1-9]|finished|DONE' | tail -n 3)
  [ -n "$ev" ] && { echo "TEACHER EVENT $(date -u +%T):"; echo "$ev"; exit 0; }
  ev=$(tail -n +$((d0+1)) "$DL" 2>/dev/null | grep -v 'waiting: teacher_complete' | tail -n 5)
  [ -n "$ev" ] && { echo "DRIVER EVENT $(date -u +%T):"; echo "$ev"; exit 0; }
  ev=$(tail -n +$((m0+1)) "$MV" 2>/dev/null | tail -n 12)
  [ -n "$ev" ] && { echo "STOCK SWEEPS FINISHED / MOVED $(date -u +%T):"; echo "$ev"; exit 0; }
  pgrep -f '[d]istill_teacher_traces.py' >/dev/null || { echo "TEACHER PROCESS GONE $(date -u +%T)"; tail -n 5 "$TL"; exit 0; }
  pgrep -f '[r]un_adapter_study.sh' >/dev/null || { echo "DRIVER PROCESS GONE $(date -u +%T)"; tail -n 5 "$DL"; exit 0; }
  if (( n % 10 == 0 )); then
    cur=$(bal)
    if [ -n "$cur" ] && [ -n "$prev" ]; then
      if /opt/vllm/bin/python -c "import sys; sys.exit(0 if ($cur-$prev)>=25 else 1)"; then echo "CREDITS TOPPED UP $(date -u +%T): \$$prev -> \$$cur"; exit 0; fi
      if /opt/vllm/bin/python -c "import sys; sys.exit(0 if $cur < 40 else 1)"; then echo "CREDITS LOW $(date -u +%T): \$$cur"; exit 0; fi
      prev=$cur
    fi
  fi
  if (( n % 30 == 0 )); then echo "[$(date -u +%T)] teacher: $(grep -E 'batch [0-9]+/' "$TL" 2>/dev/null | tail -n 1 | cut -c1-200) | balance \$${cur:-$prev}"; fi
done
