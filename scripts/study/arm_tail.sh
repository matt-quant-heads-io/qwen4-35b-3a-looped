#!/bin/bash
# Everything that follows ONE loop arm's training, started while the trainer is still running: wait for it to exit,
# `run_adapter_study.sh gate <T>` (stop unless PASS), parity on PGPU (scripts/study/parity.sh, in the background), the two
# generation sweeps on GPUS with PORT (bench_one_arm.sh), then finish_one_arm.sh for the LLM-graded steps once no other
# finish_one_arm.sh is running (two hbgrade steps must never overlap). Each piece keeps its own refusals (parity.sh: busy
# GPU; bench_one_arm.sh: a sweep already running). Background job: notifies on exit. Runs from the MAIN checkout.
#   Usage: PGPU=2 GPUS=6,7 PORT=8003 scripts/study/arm_tail.sh 3
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study
R=/dev/shm/runs/adapter_study
T=${1:?usage: PGPU=<gpu> GPUS=a,b PORT=p $0 <2|3>}; PGPU=${PGPU:?set PGPU=<gpu for parity>}
: "${GPUS:?set GPUS=a,b}" "${PORT:?set PORT=<port for the ab step>}"
[[ "$T" == 2 || "$T" == 3 ]] || { echo "T must be 2 or 3"; exit 2; }
ts() { date -u +%FT%TZ; }
mkdir -p "$LOGS"
n=0
while pgrep -f "train_fp8_sft.py.*--out-dir $R/loop_t$T( |$)" >/dev/null || [[ ! -f $R/loop_t$T/ckpt_final_alesha_v3.json ]]; do
  sleep 60; n=$((n+1))
  (( n % 30 == 0 )) && echo "[$(ts)] waiting for the loop_t$T trainer ($(grep -o '"step": [0-9]*' "$R/loop_t$T/metrics.jsonl" 2>/dev/null | tail -n 1))"
done
echo "[$(ts)] loop_t$T trainer finished (waited ${n} min)"
sleep 15
bash scripts/run_adapter_study.sh gate "$T" > "$LOGS/gate_loop_t$T.log" 2>&1; cut -c1-300 "$LOGS/gate_loop_t$T.log"
grep -q "loop_t$T: PASS" "$LOGS/gate_loop_t$T.log" || { echo "[$(ts)] gate for loop_t$T did not PASS; nothing launched"; exit 1; }
GPU=$PGPU ADAPTER=loop_t$T scripts/study/parity.sh > "$LOGS/parity_loop_t$T.log" 2>&1 &
ppid=$!
echo "[$(ts)] parity for loop_t$T launched on GPU $PGPU (pid $ppid; log $LOGS/parity_loop_t$T.log)"
GPUS=$GPUS PORT=$PORT scripts/study/bench_one_arm.sh "$T" || { echo "[$(ts)] bench_one_arm.sh $T failed"; wait "$ppid"; exit 1; }
sleep 120
while pgrep -f '^[^ ]*bash [^ ]*finish_one_arm\.sh [23]$' >/dev/null; do sleep 60; done
echo "[$(ts)] starting finish_one_arm.sh $T (log $LOGS/finish_loop_t$T.log)"
scripts/study/finish_one_arm.sh "$T" > "$LOGS/finish_loop_t$T.log" 2>&1; rc=$?
tail -n 4 "$LOGS/finish_loop_t$T.log" | cut -c1-200
wait "$ppid"; prc=$?
tail -n 1 "$LOGS/parity_loop_t$T.log" | cut -c1-200
echo "[$(ts)] ARM TAIL DONE loop_t$T: finish rc=$rc, parity rc=$prc"; exit $(( rc || prc ))
