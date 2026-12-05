#!/bin/bash
# Benchmark the two loop arms with the SAME sweep harness, settings and bench root as the stock arm
# (bench/run_arm_sweep.sh: one engine = one topology; identical prompts, seeds, caps, VLLM_LOOPED_CD_OMEGA=0.0),
# split over two GPUs per arm exactly as the stock arm was: gpqa,ref on the first GPU and hb,ab on the second.
# The LLM-graded steps are run afterwards by finish_bench.sh. Runs from the MAIN checkout.
#   Usage: GPUS_T2=0,2 GPUS_T3=1,3 scripts/study/bench_loop_arms.sh
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study
R=/dev/shm/runs/adapter_study
GPUS_T2=${GPUS_T2:?set GPUS_T2=a,b}; GPUS_T3=${GPUS_T3:?set GPUS_T3=a,b}; PORT_T2=${PORT_T2:-8002}; PORT_T3=${PORT_T3:-8003}
ts() { date -u +%FT%TZ; }
for T in 2 3; do
  CK=$R/loop_t$T/ckpt_best_alesha_v3.safetensors
  [[ -f "$CK" && -f "${CK%.safetensors}.json" ]] || { echo "ckpt_best for T=$T missing ($CK)"; exit 3; }
done
[[ -d "$BENCH/stock" ]] || { echo "stock results are not under $BENCH/stock yet (finish_stock_sweeps.sh moves them)"; exit 3; }
pgrep -f 'run_arm_sweep.sh --arm loop_t' >/dev/null && { echo "a loop-arm sweep is already running"; exit 3; }
mkdir -p "$LOGS"
for T in 2 3; do
  g=GPUS_T$T; p=PORT_T$T; pair=${!g}; g1=${pair%%,*}; g2=${pair##*,}; port=${!p}
  CK=$R/loop_t$T/ckpt_best_alesha_v3.safetensors
  setsid nohup bench/run_arm_sweep.sh --arm "loop_t$T|looped|$T|$CK" --gpu "$g1" --port "$port" --steps gpqa,ref \
    > "$LOGS/sweep_loop_t${T}_gpqa_ref.log" 2>&1 < /dev/null &
  echo "[$(ts)] loop_t$T gpqa,ref sweep launched on GPU $g1 (pid $!); log $LOGS/sweep_loop_t${T}_gpqa_ref.log"
  sleep 3
  setsid nohup bench/run_arm_sweep.sh --arm "loop_t$T|looped|$T|$CK" --gpu "$g2" --port "$port" --steps hb,ab \
    > "$LOGS/sweep_loop_t${T}_hb_ab.log" 2>&1 < /dev/null &
  echo "[$(ts)] loop_t$T hb,ab sweep launched on GPU $g2, port $port (pid $!); log $LOGS/sweep_loop_t${T}_hb_ab.log"
  sleep 3
done
