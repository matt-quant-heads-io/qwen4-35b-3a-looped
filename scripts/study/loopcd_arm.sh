#!/bin/bash
# LoopCD-Hidden arm of the adapter study (author's instruction of 2026-12-05 12:56 UTC: "test adding in one loopCD like
# the pasted reference had to see what diff that makes on the results"): the trained loop_t<T> adapter served at its
# own depth with inference-time LoopCD-Hidden at the reference's setting for that depth (third_party/loopedqwen/docs/
# SCORECARD_QWEN4_35B.md §2 and scripts/vllm_eval_v4_six_arm.py: T=2 omega 0.20, T=3 omega 0.15, reference pass
# "first", the plugin's RMS matching on, omega for thinking generation only). Everything else -- adapter, prompts, seeds,
# caps, sampling, graders -- is the main arms' protocol (bench/run_arm_sweep.sh), so the arm isolates the LoopCD effect
# at a fixed depth and adapter. Arm tag loopcd_t<T> (not loop_t<T>_cd: the study's finishers match `--arm loop_t<T>`).
#   loopcd_arm.sh sweep <T> GPU=<g> PORT=<p> [STEPS=gpqa,hb,ref,ab]   # generation + AutomationBench on one GPU
#                            [WAIT_PID=<pid>]                           # queue behind a job still using that GPU: run_arm_sweep.sh
#                                                                      # waits for the pid, then for two idle readings of the GPU
#   loopcd_arm.sh finish <T>                                           # grading: pinned grader (llmgrade + hbgrade) under
#                                                                      # the shared lock, then the second grader (hb + extract)
# Runs from the MAIN checkout. Output: $BENCH/loopcd_t<T>/..., $BENCH/healthbench/healthbench_pro_loopcd_t<T>.*; logs
# $LOGS/sweep_loopcd_t<T>_<steps>.log and $LOGS/finish_loopcd_t<T>.log.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=${BENCH:-/dev/shm/bench/adapter_study} LOGS=${LOGS:-/dev/shm/logs/adapter_study}
R=/dev/shm/runs/adapter_study
WHAT=${1:?sweep|finish}; T=${2:?T=2 or T=3}
[[ "$T" == 2 || "$T" == 3 ]] || { echo "T must be 2 or 3"; exit 3; }
case "$T" in 2) OMEGA=0.20 ;; 3) OMEGA=0.15 ;; esac   # the reference's per-depth LoopCD weights (SCORECARD_QWEN4_35B.md §2)
CK=$R/loop_t$T/ckpt_best_alesha_v3.safetensors
[[ -f "$CK" ]] || { echo "adapter missing: $CK"; exit 3; }
TAG=loopcd_t$T
ARM="$TAG|looped|$T|$CK|cd_omega=$OMEGA,cd_ref=first"
ts() { date -u +%FT%TZ; }
mkdir -p "$LOGS"
case "$WHAT" in
  sweep)
    GPU=${GPU:?set GPU=<index>}; PORT=${PORT:?set PORT=<port>}; STEPS=${STEPS:-gpqa,hb,ref,ab}; WAIT_PID=${WAIT_PID:-}
    WAIT=()
    if [[ -n "$WAIT_PID" ]]; then
      [[ "$WAIT_PID" =~ ^[0-9]+$ ]] && kill -0 "$WAIT_PID" 2>/dev/null || { echo "WAIT_PID must be a running pid: '$WAIT_PID'"; exit 3; }
      WAIT=(--wait-pid "$WAIT_PID")
    else
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
      (( used < 1000 )) || { echo "GPU $GPU busy (${used} MiB); queue behind its job with WAIT_PID=<pid>"; exit 3; }
    fi
    LOG=$LOGS/sweep_${TAG}_${STEPS//,/_}.log
    echo "[$(ts)] $TAG sweep (steps $STEPS) on GPU $GPU port $PORT${WAIT_PID:+ after pid $WAIT_PID}; arm '$ARM'; log $LOG"
    bench/run_arm_sweep.sh --arm "$ARM" --gpu "$GPU" --port "$PORT" --steps "$STEPS" "${WAIT[@]}" > "$LOG" 2>&1
    rc=$?; echo "[$(ts)] $TAG sweep exit $rc"; tail -n 3 "$LOG" | cut -c1-200; exit $rc ;;
  finish)
    LOG=$LOGS/finish_$TAG.log
    {
      echo "[$(ts)] finish $TAG (arm '$ARM')"
      for part in gpqa_diamond/gpqa_diamond_$TAG.summary.json ref_suites/aime_2025_official_$TAG.summary.json automationbench/automationbench_$TAG.summary.json; do
        [[ -f "$BENCH/$TAG/$part" ]] || echo "WARNING: $BENCH/$TAG/$part missing"
      done
      [[ -f "$BENCH/healthbench/healthbench_pro_$TAG.responses.jsonl" ]] || echo "WARNING: HealthBench responses of $TAG missing"
      exec 9>"$LOGS/.grading.lock"
      flock -n 9 || { echo "[$(ts)] another grader holds $LOGS/.grading.lock; waiting"; flock 9; }
      echo "[$(ts)] grading lock acquired"
      rc=0
      echo "[$(ts)] llmgrade $TAG (pinned grader)"
      bench/run_arm_sweep.sh --arm "$ARM" --gpu 0 --steps llmgrade 2>&1 | tail -n 3 | cut -c1-200 || rc=1
      while pgrep -f 'healthbench_pro.py generate' >/dev/null; do echo "[$(ts)] a HealthBench generation is still running; hbgrade waits"; sleep 300; done
      echo "[$(ts)] hbgrade (every responses file without a summary; pinned grader)"
      bench/run_arm_sweep.sh --arm "stock|stock|1|none" --gpu 0 --steps hbgrade 2>&1 | tail -n 3 | cut -c1-200 || rc=1
      exec 9>&-
      echo "[$(ts)] second grader (hb + extract) for $TAG"
      scripts/study/grade_second_judge.sh all "$TAG" 2>&1 | tail -n 5 | cut -c1-200 || rc=1
      echo "[$(ts)] LOOPCD ARM FINISHED $TAG rc=$rc"
      exit $rc
    } > "$LOG" 2>&1 ;;
  *) echo "usage: $0 sweep|finish <T>"; exit 2 ;;
esac
