#!/bin/bash
# FP8 serving pass of the adapter study (author's instruction of 2026-12-05 ~21:40 UTC: "Can you run everything in fp8 to compare
# the results" / "You don't have to train it can you just load the trained ones with fp8?"): every arm of the study is served
# again from the official FP8 checkpoint (Qwen/Qwen4-35B-A3B-FP8: FP8 block-quantized weights, dynamic FP8 activations; the
# embeddings, lm_head and the Hyper-Connection mixers stay unquantized) with the SAME adapters, prompts, seeds, caps, sampling
# and graders -- nothing is retrained. Arm option `base=fp8` (bench/common.py BASES / bench/automationbench.sh); tags <arm>_fp8.
# The adapters were trained against the BF16 base's activations, so serving them on FP8 is a train/serve mismatch that the
# parity probe quantifies (vLLM-FP8 NLL against the trainer's BF16 NLL, beside the BF16 vLLM figure).
#   fp8_arm.sh parity  <ref|loop_t2|loop_t3|glm_t2> GPU=<g>    # BASE=fp8 scripts/study/parity.sh: the smoke of the pass (stock + looped engine)
#   fp8_arm.sh sweep   <arm> GPU=<g> PORT=<p> [STEPS=gpqa,hb,ref,ab] [WAIT_PID=<pid>]
#   fp8_arm.sh finish  <arm>                                   # grading: pinned grader (llmgrade + hbgrade) under the lock, then the second grader
#   fp8_arm.sh profile GPU=<g> [ARMS="stock loop_t2 ..."]      # bench/decode_profile.py rows on the FP8 base (default: every row)
#   <arm> in: stock loop_t2 loop_t3 glm_t2 loopcd_t2 loopcd_t3 nople qsa8k   (the study's arms; nople/qsa8k = the Rapid-MLX ablations)
# Runs from the MAIN checkout. Output: $BENCH/<arm>_fp8/..., $BENCH/healthbench/healthbench_pro_<arm>_fp8.*, $BENCH/decode_profile/
# decode_profile_<arm>_fp8.json, /dev/shm/bench/parity/*_<adapter>_fp8.json; logs $LOGS/sweep_<arm>_fp8_<steps>.log, $LOGS/finish_<arm>_fp8.log,
# $LOGS/profile_<arm>_fp8.log, $LOGS/parity_fp8_<adapter>.log.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=${BENCH:-/dev/shm/bench/adapter_study} LOGS=${LOGS:-/dev/shm/logs/adapter_study} HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
PY=/opt/vllm/bin/python
R=/dev/shm/runs/adapter_study
WHAT=${1:?parity|sweep|finish|profile}
ts() { date -u +%FT%TZ; }
mkdir -p "$LOGS"
arm_of() {   # arm spec of a study arm served from the FP8 base (the BF16 arms' specs + base=fp8; bench/run_arm_sweep.sh grammar)
  case "$1" in
    stock|stock_fp8) echo "stock_fp8|stock|1|none|base=fp8" ;;
    loop_t2|loop_t3|glm_t2) echo "${1}_fp8|looped|${1: -1}|$R/$1/ckpt_best_alesha_v3.safetensors|base=fp8" ;;
    loop_t2_fp8|loop_t3_fp8|glm_t2_fp8) arm_of "${1%_fp8}" ;;
    loopcd_t2|loopcd_t2_fp8) echo "loopcd_t2_fp8|looped|2|$R/loop_t2/ckpt_best_alesha_v3.safetensors|cd_omega=0.20,cd_ref=first,base=fp8" ;;
    loopcd_t3|loopcd_t3_fp8) echo "loopcd_t3_fp8|looped|3|$R/loop_t3/ckpt_best_alesha_v3.safetensors|cd_omega=0.15,cd_ref=first,base=fp8" ;;
    nople|abl_nople|abl_nople_fp8) echo "abl_nople_fp8|stock|1|none|ple=off,base=fp8" ;;
    qsa8k|abl_qsa8k|abl_qsa8k_fp8) echo "abl_qsa8k_fp8|stock|1|none|qsa_budget=8192,base=fp8" ;;
    stock_mtp1|stock_mtp1_fp8) echo "stock_fp8|stock|1|none|base=fp8" ;;
    *) return 1 ;;
  esac
}
gpu_free() { local used; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '); (( used < 1000 )); }
case "$WHAT" in
  parity)
    A=${2:?ref|loop_t2|loop_t3|glm_t2}; GPU=${GPU:?set GPU=<index>}
    [[ "$A" =~ ^(ref|loop_t2|loop_t3|glm_t2)$ ]] || { echo "parity adapter must be ref|loop_t2|loop_t3|glm_t2"; exit 2; }
    gpu_free "$GPU" || { echo "GPU $GPU busy"; exit 3; }
    LOG=$LOGS/parity_fp8_$A.log
    echo "[$(ts)] FP8 parity for $A on GPU $GPU; log $LOG"
    GPU=$GPU ADAPTER=$A BASE=fp8 scripts/study/parity.sh > "$LOG" 2>&1
    rc=$?; grep -E 'parity|PARITY|\[bench\] base|Error|error' "$LOG" | cut -c1-240 | tail -n 12
    echo "[$(ts)] FP8 parity $A exit $rc"; exit $rc ;;
  sweep)
    X=${2:?arm}; ARM=$(arm_of "$X") || { echo "unknown arm '$X'"; exit 2; }; TAG=${ARM%%|*}
    GPU=${GPU:?set GPU=<index>}; PORT=${PORT:?set PORT=<port>}; STEPS=${STEPS:-gpqa,hb,ref,ab}; WAIT_PID=${WAIT_PID:-}
    WAIT=()
    if [[ -n "$WAIT_PID" ]]; then
      [[ "$WAIT_PID" =~ ^[0-9]+$ ]] && kill -0 "$WAIT_PID" 2>/dev/null || { echo "WAIT_PID must be a running pid: '$WAIT_PID'"; exit 3; }
      WAIT=(--wait-pid "$WAIT_PID")
    else
      gpu_free "$GPU" || { echo "GPU $GPU busy; queue behind its job with WAIT_PID=<pid>"; exit 3; }
    fi
    LOG=$LOGS/sweep_${TAG}_${STEPS//,/_}.log
    echo "[$(ts)] $TAG sweep (steps $STEPS) on GPU $GPU port $PORT${WAIT_PID:+ after pid $WAIT_PID}; arm '$ARM'; log $LOG"
    bench/run_arm_sweep.sh --arm "$ARM" --gpu "$GPU" --port "$PORT" --steps "$STEPS" "${WAIT[@]}" > "$LOG" 2>&1
    rc=$?; echo "[$(ts)] $TAG sweep exit $rc"; tail -n 3 "$LOG" | cut -c1-200; exit $rc ;;
  finish)
    X=${2:?arm}; ARM=$(arm_of "$X") || { echo "unknown arm '$X'"; exit 2; }; TAG=${ARM%%|*}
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
      echo "[$(ts)] FP8 ARM FINISHED $TAG rc=$rc"
      exit $rc
    } > "$LOG" 2>&1 ;;
  profile)
    GPU=${GPU:?set GPU=<index>}
    gpu_free "$GPU" || { echo "GPU $GPU busy"; exit 3; }
    ROWS=${ARMS:-"stock nople qsa8k loop_t2 loop_t3 glm_t2 stock_mtp1"}
    OUT=$BENCH/decode_profile; mkdir -p "$OUT"
    rc=0
    for row in $ROWS; do
      ARM=$(arm_of "$row") || { echo "unknown profile row '$row'"; rc=1; continue; }
      TAGF=${ARM%%|*}; [[ "$row" == stock_mtp1* ]] && TAGF=stock_mtp1_fp8     # decode_profile.py names its JSON after the arm tag
      if [[ -f "$OUT/decode_profile_$TAGF.json" ]]; then echo "[$(ts)] $row: profile exists ($OUT/decode_profile_$TAGF.json), skipping"; continue; fi
      EXTRA=(); [[ "$row" == stock_mtp1* ]] && EXTRA=(--mtp 1 --tag stock_mtp1_fp8)
      LOG=$LOGS/profile_$TAGF.log
      echo "[$(ts)] decode profile $TAGF (arm '$ARM') on GPU $GPU; log $LOG"
      CUDA_VISIBLE_DEVICES=$GPU $PY -u bench/decode_profile.py --arm "$ARM" --out "$OUT" "${EXTRA[@]}" > "$LOG" 2>&1
      r=$?; grep -E '^\[profile\]|\[bench\] base' "$LOG" | cut -c1-300 | tail -n 6
      if (( r != 0 )); then echo "[$(ts)] $TAGF: decode profile FAILED (rc $r), see $LOG"; [[ "$row" == stock_mtp1* ]] || rc=1; fi
    done
    echo "[$(ts)] FP8 profile rows done (rc $rc)"; exit $rc ;;
  *) echo "usage: $0 parity <ref|loop_t2|loop_t3|glm_t2>|sweep <arm>|finish <arm>|profile"; exit 2 ;;
esac
