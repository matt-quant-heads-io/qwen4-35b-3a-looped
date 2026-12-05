#!/bin/bash
# Scratchpad helper (not in git). As soon as a loop arm's gpqa+ref generation sweep has finished (its sweep log says
# "sweep finished"), run that arm's llmgrade step (GPQA / MMLU-Pro-500 / AIME final-answer extraction by the pinned grader,
# key on stdin) under the shared grading lock, so the extraction numbers do not wait for the arm's superseded dummy-key
# AutomationBench run; finish_one_arm.sh / finish_bench.sh skip what is graded already. Runs from the MAIN checkout.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study
R=/dev/shm/runs/adapter_study
ts() { date -u +%FT%TZ; }
rc=0
for T in 2 3; do
  f=$LOGS/sweep_loop_t${T}_gpqa_ref.log
  n=0
  until grep -qE 'sweep finished|ERROR' "$f" 2>/dev/null; do
    sleep 60; n=$((n+1))
    (( n % 30 == 0 )) && echo "[$(ts)] loop_t$T gpqa_ref still running ($n min): $(tail -n 1 "$LOGS/bench_ref_loop_t$T.log" 2>/dev/null | tr '\r' '\n' | tail -n 1 | cut -c1-120)"
    (( n > 720 )) && { echo "[$(ts)] gave up waiting for loop_t$T gpqa_ref after 12 h"; rc=1; break; }
  done
  if ! grep -q 'sweep finished' "$f" 2>/dev/null; then echo "[$(ts)] loop_t$T gpqa_ref did not finish cleanly; llmgrade skipped: $(grep ERROR "$f" | tail -n 1 | cut -c1-160)"; rc=1; continue; fi
  exec 9>"$LOGS/.grading.lock"
  flock -n 9 || { echo "[$(ts)] another grader holds $LOGS/.grading.lock; waiting"; flock 9; }
  echo "[$(ts)] grading lock acquired; llmgrade loop_t$T"
  bench/run_arm_sweep.sh --arm "loop_t$T|looped|$T|$R/loop_t$T/ckpt_best_alesha_v3.safetensors" --gpu 2 --steps llmgrade; r=$?
  echo "[$(ts)] llmgrade loop_t$T rc=$r"; (( r == 0 )) || rc=1
  flock -u 9
done
echo "[$(ts)] LOOP-ARM LLMGRADE DONE rc=$rc"
ls "$BENCH"/loop_t2/gpqa_diamond/ "$BENCH"/loop_t2/ref_suites/ "$BENCH"/loop_t3/gpqa_diamond/ "$BENCH"/loop_t3/ref_suites/ 2>/dev/null | grep llm_summary
exit $rc
