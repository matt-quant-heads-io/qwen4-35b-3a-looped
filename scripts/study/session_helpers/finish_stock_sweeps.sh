#!/bin/bash
# Wait for the two stock-arm sweeps started under the old study paths (bench/run_arm_sweep.sh pids below) to
# exit, then move their output from /dev/shm/bench/kimi_study to the study's new bench root and copy the sweep
# logs next to the new driver log. The stock generation runs involve no LLM grader, so they are kept.
set -uo pipefail
A=350137   # --gpu 6 --steps gpqa,ref
B=350135   # --gpu 7 --steps hb,ab
OLD=/dev/shm/bench/kimi_study; NEW=/dev/shm/bench/adapter_study
OLDL=/dev/shm/logs/kimi_study; NEWL=/dev/shm/logs/adapter_study
mkdir -p "$NEWL"; LOG="$NEWL/stock_sweeps_move.log"
ts() { date -u +%FT%TZ; }
echo "[$(ts)] waiting for sweep pids $A $B" | tee -a "$LOG"
while kill -0 "$A" 2>/dev/null || kill -0 "$B" 2>/dev/null; do sleep 60; done
echo "[$(ts)] both sweeps exited" | tee -a "$LOG"
for f in "$OLDL"/sweep_stock_A.log "$OLDL"/sweep_stock_B.log; do echo "--- tail $f" | tee -a "$LOG"; tail -n 3 "$f" | cut -c1-200 | tee -a "$LOG"; done
mkdir -p "$NEW"
for d in stock healthbench; do
  if [[ -e "$NEW/$d" ]]; then echo "[$(ts)] $NEW/$d exists; NOT moving $OLD/$d" | tee -a "$LOG"; continue; fi
  [[ -d "$OLD/$d" ]] || { echo "[$(ts)] $OLD/$d missing" | tee -a "$LOG"; continue; }
  mv "$OLD/$d" "$NEW/$d" && echo "[$(ts)] moved $OLD/$d -> $NEW/$d" | tee -a "$LOG"
done
cp -p "$OLDL"/sweep_stock_*.log "$OLDL"/bench_*.log "$NEWL"/ 2>/dev/null && echo "[$(ts)] copied sweep + bench logs to $NEWL" | tee -a "$LOG"
echo "[$(ts)] summaries now under $NEW:" | tee -a "$LOG"
find "$NEW" -maxdepth 4 -name '*.summary.json' -o -maxdepth 4 -name '*.responses.jsonl' | sort | tee -a "$LOG"
