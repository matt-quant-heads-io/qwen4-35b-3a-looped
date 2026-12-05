#!/bin/bash
# Wait for both arm trainers (loop_t2, loop_t3) to exit, then report each run's selected checkpoint and val block.
# Background job: notifies on exit. Prints a progress line every 10 minutes and any error as soon as it appears.
set -uo pipefail
R=/dev/shm/runs/adapter_study; L=/dev/shm/logs/adapter_study
ts() { date -u +%FT%TZ; }
n=0
while pgrep -f 'train_fp8_sft.py.*adapter_study/loop_t' >/dev/null; do
  sleep 60; n=$((n+1))
  for T in 2 3; do
    f=$L/train_loop_t$T.log; [[ -f "$f" ]] || continue
    if grep -q -E '^Traceback|CUDA out of memory|BUDGET GUARD ABORT|PREFLIGHT ABORT' "$f" && ! grep -q -E 'ckpt_final' "$f"; then
      echo "[$(ts)] ERROR in arm T=$T:"; grep -E '^Traceback|Error|ABORT' "$f" | tail -n 3 | cut -c1-220
    fi
  done
  if (( n % 10 == 0 )); then
    for T in 2 3; do f=$L/train_loop_t$T.log; [[ -f "$f" ]] && echo "[$(date -u +%T)] T=$T: $(grep -E '"step": [0-9]+' "$f" | tail -n 1 | cut -c1-200)"; done
  fi
done
echo "[$(ts)] both trainers exited after ${n} min"
rc=0
for T in 2 3; do
  d=$R/loop_t$T; echo "== arm T=$T ($d) =="
  ls "$d" 2>/dev/null | tr '\n' ' '; echo
  [[ -f "$d/ckpt_best_alesha_v3.safetensors" && -f "$d/ckpt_best_alesha_v3.json" ]] || { echo "  ckpt_best missing"; rc=1; }
  /opt/vllm/bin/python -I -c 'import json,sys; j=json.load(open(sys.argv[1])); print("  ckpt_best step", j.get("step"), "val", json.dumps({k: round(v,5) for k,v in (j.get("val") or {}).items()}))' "$d/ckpt_best_alesha_v3.json" 2>/dev/null
  grep -E '\[val step|"step": (40|60|80|120|160|200|240),.*nll_t' "$L/train_loop_t$T.log" 2>/dev/null | cut -c1-240 | tail -n 8
  grep -c -E '^Traceback' "$L/train_loop_t$T.log" 2>/dev/null | sed 's/^/  tracebacks: /'
done
echo "[$(ts)] TRAINING FINISHED rc=$rc"; exit $rc
