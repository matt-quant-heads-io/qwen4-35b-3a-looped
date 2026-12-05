#!/bin/bash
# Benchmark ONE loop arm with the same sweep harness, settings and bench root as the stock arm (bench/run_arm_sweep.sh:
# one engine = one topology; identical prompts, seeds, caps, VLLM_LOOPED_CD_OMEGA=0.0), split over two GPUs exactly as
# bench_loop_arms.sh does for both arms: gpqa,ref on the first GPU and hb,ab on the second (the port serves the ab step).
# Lets an arm that finished training early start its sweeps before the other arm is done. The LLM-graded steps are run
# afterwards by finish_bench.sh, which waits for every loop-arm sweep. Runs from the MAIN checkout.
#   Usage: GPUS=4,5 PORT=8002 scripts/study/bench_one_arm.sh 2
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study
R=/dev/shm/runs/adapter_study
T=${1:?usage: GPUS=a,b PORT=p $0 <2|3>}; GPUS=${GPUS:?set GPUS=a,b}; PORT=${PORT:?set PORT=<port for the ab step>}
[[ "$T" == 2 || "$T" == 3 ]] || { echo "T must be 2 or 3"; exit 2; }
ts() { date -u +%FT%TZ; }
CK=$R/loop_t$T/ckpt_best_alesha_v3.safetensors
[[ -f "$CK" && -f "${CK%.safetensors}.json" ]] || { echo "ckpt_best for T=$T missing ($CK)"; exit 3; }
[[ -d "$BENCH/stock" ]] || { echo "stock results are not under $BENCH/stock yet"; exit 3; }
pgrep -f "run_arm_sweep.sh --arm loop_t$T" >/dev/null && { echo "a loop_t$T sweep is already running"; exit 3; }
g1=${GPUS%%,*}; g2=${GPUS##*,}
[[ "$g1" != "$g2" ]] || { echo "GPUS needs two different GPUs"; exit 2; }
mkdir -p "$LOGS"
setsid nohup bench/run_arm_sweep.sh --arm "loop_t$T|looped|$T|$CK" --gpu "$g1" --port "$PORT" --steps gpqa,ref \
  > "$LOGS/sweep_loop_t${T}_gpqa_ref.log" 2>&1 < /dev/null &
echo "[$(ts)] loop_t$T gpqa,ref sweep launched on GPU $g1 (pid $!); log $LOGS/sweep_loop_t${T}_gpqa_ref.log"
sleep 3
setsid nohup bench/run_arm_sweep.sh --arm "loop_t$T|looped|$T|$CK" --gpu "$g2" --port "$PORT" --steps hb,ab \
  > "$LOGS/sweep_loop_t${T}_hb_ab.log" 2>&1 < /dev/null &
echo "[$(ts)] loop_t$T hb,ab sweep launched on GPU $g2, port $PORT (pid $!); log $LOGS/sweep_loop_t${T}_hb_ab.log"
