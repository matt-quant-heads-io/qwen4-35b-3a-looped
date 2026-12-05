#!/bin/bash
# Finish ONE loop arm's benchmarks as soon as its two generation sweeps (bench_one_arm.sh) exit: the LLM-graded steps for
# that arm with the OpenRouter key on stdin (never in env or argv) -- llmgrade (GPQA / MMLU-Pro / AIME answer extraction
# for this arm) and hbgrade (grades every HealthBench responses file that has no summary yet; the generate step writes an
# arm's responses file only once all of its responses are complete, but not atomically, so hbgrade waits until no
# HealthBench generation is running). Both steps skip work that is already graded, so running finish_bench.sh afterwards
# is a no-op for this arm. Only one instance runs at a time (two hbgrade steps would grade the same file twice).
# Background job: notifies on exit. Runs from the MAIN checkout.
#   Usage: scripts/study/finish_one_arm.sh 2
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study
R=/dev/shm/runs/adapter_study
T=${1:?usage: $0 <2|3>}
[[ "$T" == 2 || "$T" == 3 ]] || { echo "T must be 2 or 3"; exit 2; }
ts() { date -u +%FT%TZ; }
others=$(pgrep -f '^[^ ]*bash [^ ]*finish_one_arm\.sh [23]$' | grep -vx "$$" || true)   # real script processes only, not a wrapper shell quoting the name
[[ -z "$others" ]] || { echo "another finish_one_arm.sh is running (pid $others); one at a time"; exit 3; }
CK=$R/loop_t$T/ckpt_best_alesha_v3.safetensors
for part in gpqa_ref hb_ab; do
  [[ -f "$LOGS/sweep_loop_t${T}_$part.log" ]] || { echo "sweep_loop_t${T}_$part.log missing (run bench_one_arm.sh $T first)"; exit 3; }
done
n=0
while pgrep -f "run_arm_sweep.sh --arm loop_t$T" >/dev/null; do
  sleep 60; n=$((n+1))
  if (( n % 15 == 0 )); then
    for part in gpqa_ref hb_ab; do
      f=$LOGS/sweep_loop_t${T}_$part.log
      echo "[$(date -u +%T)] $(basename "$f"): $(grep -E '^\[sweep' "$f" | tail -n 1 | cut -c1-160)"
    done
  fi
done
echo "[$(ts)] loop_t$T generation sweeps exited after ${n} min"
rc=0
for part in gpqa_ref hb_ab; do
  f=$LOGS/sweep_loop_t${T}_$part.log
  grep -q 'sweep finished' "$f" 2>/dev/null || { echo "$(basename "$f") did not finish cleanly:"; tail -n 3 "$f" 2>/dev/null | cut -c1-200; rc=1; }
done
(( rc == 0 )) || { echo "[$(ts)] FINISH ABORTED for loop_t$T"; exit 1; }
echo "[$(ts)] llmgrade loop_t$T"
bench/run_arm_sweep.sh --arm "loop_t$T|looped|$T|$CK" --gpu 0 --steps llmgrade 2>&1 | tail -n 3 | cut -c1-200 || rc=1
while pgrep -f 'healthbench_pro.py generate' >/dev/null; do
  echo "[$(ts)] a HealthBench generation is still running; hbgrade waits for it"; sleep 300
done
echo "[$(ts)] hbgrade (every responses file without a summary)"
bench/run_arm_sweep.sh --arm "stock|stock|1|none" --gpu 0 --steps hbgrade 2>&1 | tail -n 3 | cut -c1-200 || rc=1
echo "[$(ts)] ARM BENCH FINISHED loop_t$T rc=$rc"; ls "$BENCH/loop_t$T"/ "$BENCH/healthbench"/ 2>/dev/null | head -n 40; exit $rc
