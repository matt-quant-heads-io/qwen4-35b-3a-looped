#!/bin/bash
# Exit (one notification) on the first noteworthy event in the Kimi study; print what happened.
cd /workspace/qwen4-35b-3a-looped || exit 2
TL=/dev/shm/logs/kimi_teacher.log; DL=/dev/shm/logs/kimi_study/driver.log
SA=/dev/shm/logs/kimi_study/sweep_stock_A.log; SB=/dev/shm/logs/kimi_study/sweep_stock_B.log
t0=$(wc -l < "$TL"); d0=$(wc -l < "$DL"); a0=$(wc -l < "$SA"); b0=$(wc -l < "$SB")
. scripts/openrouter_env.sh
bal() { curl -sS --max-time 20 https://openrouter.ai/api/v1/credits -H "Authorization: Bearer ${OPENROUTER_API_KEY}" 2>/dev/null | /opt/vllm/bin/python -c 'import sys,json; d=json.load(sys.stdin)["data"]; print("%.2f" % (d["total_credits"]-d["total_usage"]))' 2>/dev/null; }
prev=$(bal); n=0
echo "watch armed $(date -u +%FT%TZ): teacher line $t0, driver line $d0, balance \$${prev:-?}"
while true; do
  sleep 60; n=$((n+1))
  ev=$(tail -n +$((t0+1)) "$TL" | grep -E 'pausing|resuming|< reserve|credits available|Traceback|Error|failed=[1-9]|finished|manifest' | tail -n 3)
  [ -n "$ev" ] && { echo "TEACHER EVENT $(date -u +%T):"; echo "$ev"; exit 0; }
  ev=$(tail -n +$((d0+1)) "$DL" | grep -v 'waiting: teacher_complete' | tail -n 5)
  [ -n "$ev" ] && { echo "DRIVER EVENT $(date -u +%T):"; echo "$ev"; exit 0; }
  ev=$(tail -n +$((a0+1)) "$SA" | grep -iE 'done|fail|error|exit|abort' | tail -n 3)
  [ -n "$ev" ] && { echo "SWEEP A EVENT $(date -u +%T):"; echo "$ev"; exit 0; }
  ev=$(tail -n +$((b0+1)) "$SB" | grep -iE 'done|fail|error|exit|abort' | tail -n 3)
  [ -n "$ev" ] && { echo "SWEEP B EVENT $(date -u +%T):"; echo "$ev"; exit 0; }
  pgrep -f '[d]istill_kimi_traces.py' >/dev/null || { echo "TEACHER PROCESS GONE $(date -u +%T)"; tail -n 5 "$TL"; exit 0; }
  pgrep -f '[r]un_kimi_study.sh' >/dev/null || { echo "DRIVER PROCESS GONE $(date -u +%T)"; tail -n 5 "$DL"; exit 0; }
  if (( n % 5 == 0 )); then
    cur=$(bal)
    if [ -n "$cur" ] && [ -n "$prev" ]; then
      if /opt/vllm/bin/python -c "import sys; sys.exit(0 if ($cur-$prev)>=25 else 1)"; then echo "CREDITS TOPPED UP $(date -u +%T): \$$prev -> \$$cur"; exit 0; fi
      prev=$cur
    fi
  fi
done
