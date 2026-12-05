#!/bin/bash
# Wait for the loop-arm generation sweeps (two per arm, launched by bench_loop_arms.sh), then run the LLM-graded steps
# with the OpenRouter key on stdin (never in env or argv): llmgrade per arm (GPQA / MMLU-Pro / AIME answer extraction)
# and hbgrade once (grades every arm's HealthBench responses in the shared dir). Both skip work that is already graded.
# Background job: notifies on exit. Runs from the MAIN checkout.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study
R=/dev/shm/runs/adapter_study
ts() { date -u +%FT%TZ; }
n=0
while pgrep -f 'run_arm_sweep.sh --arm loop_t' >/dev/null; do
  sleep 60; n=$((n+1))
  if (( n % 15 == 0 )); then
    for f in "$LOGS"/sweep_loop_t*_*.log; do echo "[$(date -u +%T)] $(basename "$f"): $(grep -E '^\[sweep' "$f" | tail -n 1 | cut -c1-160)"; done
  fi
done
echo "[$(ts)] generation sweeps exited after ${n} min"
rc=0
for T in 2 3; do for part in gpqa_ref hb_ab; do
  f=$LOGS/sweep_loop_t${T}_$part.log
  grep -q 'sweep finished' "$f" 2>/dev/null || { echo "$(basename "$f") did not finish cleanly:"; tail -n 3 "$f" 2>/dev/null | cut -c1-200; rc=1; }
done; done
(( rc == 0 )) || { echo "[$(ts)] FINISH ABORTED"; exit 1; }
exec 9>"$LOGS/.grading.lock"   # shared with finish_one_arm.sh: graders run one at a time
flock -n 9 || { echo "[$(ts)] another grader holds $LOGS/.grading.lock; waiting"; flock 9; }
for arm in "stock|stock|1|none" "loop_t2|looped|2|$R/loop_t2/ckpt_best_alesha_v3.safetensors" "loop_t3|looped|3|$R/loop_t3/ckpt_best_alesha_v3.safetensors"; do
  echo "[$(ts)] llmgrade ${arm%%|*}"
  bench/run_arm_sweep.sh --arm "$arm" --gpu 0 --steps llmgrade 2>&1 | tail -n 3 | cut -c1-200 || rc=1
done
echo "[$(ts)] hbgrade (every responses file without a summary)"
bench/run_arm_sweep.sh --arm "stock|stock|1|none" --gpu 0 --steps hbgrade 2>&1 | tail -n 3 | cut -c1-200 || rc=1
echo "[$(ts)] BENCH FINISHED rc=$rc"; ls "$BENCH"/*/ 2>/dev/null | head -n 40; exit $rc
