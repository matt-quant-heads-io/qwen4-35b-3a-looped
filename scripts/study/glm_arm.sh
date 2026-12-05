#!/bin/bash
# GLM-5.4-style arm (glm_t2) of the adapter study -- the step after training (scripts/study/train_glm_arm.sh) and after the
# parity probe and the gpqa,hb,ref sweep that the GPU-7 chain launches: grade the arm exactly as loopcd_arm.sh finish grades
# the LoopCD arms -- pinned grader llmgrade (GPQA / MMLU-Pro / AIME final-answer extraction) and hbgrade (every HealthBench
# responses file without a summary) under the shared grading lock, then the second grader
# (scripts/study/grade_second_judge.sh all glm_t2). Runs from the MAIN checkout.
#   glm_arm.sh finish [WAIT_PID=<pid of the arm's gpqa,hb,ref sweep>]   # log $LOGS/finish_glm_t2.log; prints GLM ARM FINISHED glm_t2 rc=<n>
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=${BENCH:-/dev/shm/bench/adapter_study} LOGS=${LOGS:-/dev/shm/logs/adapter_study}
R=/dev/shm/runs/adapter_study
TAG=glm_t2; ARM="$TAG|looped|2|$R/$TAG/ckpt_best_alesha_v3.safetensors"
WHAT=${1:?finish}
ts() { date -u +%FT%TZ; }
mkdir -p "$LOGS"
case "$WHAT" in
  finish)
    WAIT_PID=${WAIT_PID:-}
    LOG=$LOGS/finish_$TAG.log
    {
      echo "[$(ts)] finish $TAG (arm '$ARM')"
      [[ -f "$R/$TAG/GLM_T2_READY" ]] || { echo "GLM_T2_READY missing: the arm is not trained and secured yet"; exit 3; }
      if [[ -n "$WAIT_PID" ]]; then
        [[ "$WAIT_PID" =~ ^[0-9]+$ ]] || { echo "WAIT_PID must be a pid: '$WAIT_PID'"; exit 3; }
        echo "[$(ts)] waiting for pid $WAIT_PID (the arm's gpqa,hb,ref sweep) to exit"
        while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 120; done
        echo "[$(ts)] pid $WAIT_PID has exited"
      fi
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
      echo "[$(ts)] GLM ARM FINISHED $TAG rc=$rc"
      exit $rc
    } > "$LOG" 2>&1 ;;
  *) echo "usage: $0 finish"; exit 2 ;;
esac
