#!/bin/bash
# Scratchpad helper. Runs the FP8 serving pass (scripts/study/fp8_arm.sh; author's order of 2026-12-05 ~21:40 UTC: "Can you run
# everything in fp8 to compare the results" / "You don't have to train it can you just load the trained ones with fp8?") on GPUs
# as they free up, without stopping any running job:
#   1. GPU 7, after pid 669981 (the glm_t2 gpqa,hb,ref sweep): the smoke = FP8 parity of loop_t2 (the stock and the looped
#      engine on the FP8 checkpoint; NLL against the trainer's BF16 probe). If it fails nothing else is queued.
#   2. a queue of jobs, each started on the next free GPU (memory < 1 GB and not held by a job of this chain), one job per GPU:
#      the gpqa,hb,ref sweeps of the 8 arms (each followed by its grading, which releases the GPU first), the remaining
#      parities (loop_t3, glm_t2, ref), the decode-profile rows, then AutomationBench for the 8 arms (abl_nople last: its
#      BF16 result is ~0, see the protocol).
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
L=$LOGS; REL=$LOGS/.fp8_chain_release; mkdir -p "$REL"
GLM_REF_PID=${GLM_REF_PID:-669981}
ts() { date -u +%FT%TZ; }
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
alive() { kill -0 "$1" 2>/dev/null; }
echo "[$(ts)] waiting for GPU 7 (pid $GLM_REF_PID: glm_t2 gpqa,hb,ref sweep) to finish"
while alive "$GLM_REF_PID" || (( $(mem 7) >= 1000 )); do sleep 60; done
sleep 20; (( $(mem 7) < 1000 )) || { echo "[$(ts)] GPU 7 busy again (another job took it); stopping"; exit 3; }
echo "[$(ts)] GPU 7 free -> FP8 smoke: parity loop_t2 on the FP8 checkpoint"
GPU=7 scripts/study/fp8_arm.sh parity loop_t2 || { echo "[$(ts)] FP8 SMOKE FAILED; nothing queued (see $L/parity_fp8_loop_t2.log)"; exit 4; }
/opt/vllm/bin/python -I -c 'import json,sys; print("[smoke] parity summary:", json.dumps(json.load(open(sys.argv[1])))[:1500])' /dev/shm/bench/parity/summary_loop_t2_fp8.json
echo "[$(ts)] smoke passed -> job queue"
JOBS=(
  "sweep stock 8016" "sweep loop_t2 8017" "sweep loop_t3 8018" "sweep glm_t2 8019" "sweep loopcd_t2 8020" "sweep loopcd_t3 8021" "sweep nople 8022" "sweep qsa8k 8023"
  "parity loop_t3 -" "parity glm_t2 -" "parity ref -" "profile - -"
  "ab stock 8016" "ab loop_t2 8017" "ab loop_t3 8018" "ab glm_t2 8019" "ab loopcd_t2 8020" "ab loopcd_t3 8021" "ab qsa8k 8023" "ab nople 8022"
)
declare -A HOLD=()   # gpu -> pid of the chain job holding it
free_gpu() {
  local g
  for g in 0 1 2 3 4 5 6 7; do
    if [[ -n "${HOLD[$g]:-}" ]]; then
      if [[ -f "$REL/gpu_$g" ]]; then rm -f "$REL/gpu_$g"; unset "HOLD[$g]"      # the job released the GPU (its grading needs none)
      elif alive "${HOLD[$g]}"; then continue
      else unset "HOLD[$g]"; fi
    fi
    (( $(mem "$g") < 1000 )) && { echo "$g"; return 0; }
  done
  return 1
}
run_job() {   # $1 gpu, $2 kind, $3 arm, $4 port
  local g=$1 kind=$2 arm=$3 port=$4 log
  rm -f "$REL/gpu_$g"
  case "$kind" in
    sweep) log=$L/queue_fp8_${arm}_sweep.log
      ( GPU=$g PORT=$port STEPS=gpqa,hb,ref scripts/study/fp8_arm.sh sweep "$arm"; rc=$?; touch "$REL/gpu_$g"; echo "[$(date -u +%FT%TZ)] sweep exit $rc; GPU $g released; finish $arm"
        scripts/study/fp8_arm.sh finish "$arm"; echo "[$(date -u +%FT%TZ)] queue job sweep+finish $arm exit $? (finish log $L/finish_${arm}_fp8.log)" ) > "$log" 2>&1 & ;;
    ab) log=$L/queue_fp8_${arm}_ab.log
      ( GPU=$g PORT=$port STEPS=ab scripts/study/fp8_arm.sh sweep "$arm"; echo "[$(date -u +%FT%TZ)] queue job ab $arm exit $?" ) > "$log" 2>&1 & ;;
    parity) log=$L/queue_fp8_parity_${arm}.log
      ( GPU=$g scripts/study/fp8_arm.sh parity "$arm"; echo "[$(date -u +%FT%TZ)] queue job parity $arm exit $?" ) > "$log" 2>&1 & ;;
    profile) log=$L/queue_fp8_profile.log
      ( GPU=$g scripts/study/fp8_arm.sh profile; echo "[$(date -u +%FT%TZ)] queue job profile exit $?" ) > "$log" 2>&1 & ;;
  esac
  HOLD[$g]=$!
  echo "[$(ts)] GPU $g: $kind $arm${port:+ port $port} (pid $!; log $log)"
}
next=0
while (( next < ${#JOBS[@]} )); do
  if g=$(free_gpu); then
    read -r kind arm port <<< "${JOBS[$next]}"; [[ "$port" == - ]] && port=""
    run_job "$g" "$kind" "$arm" "$port"; next=$((next + 1)); sleep 30
  else
    sleep 120
  fi
done
echo "[$(ts)] every job started; waiting for the last ones"
while :; do busy=0; for g in "${!HOLD[@]}"; do alive "${HOLD[$g]}" && busy=1; done; (( busy )) || break; sleep 300; done
echo "[$(ts)] FP8 CHAIN DONE"
