#!/bin/bash
# Rapid-MLX ablation of the adapter study (author's instruction of 2026-12-05: "implement this ... as a separate ablation",
# pointing at x.com/rapidmlx/status/2128922602962104701, which attributes Qwen4-35B-A3B's local slowness to its 4-lane
# Hyper-Connections, its PLE n-gram table and its QSA sparse attention). What can be ablated at inference without
# retraining is knocked out and scored with the study's full protocol; what cannot (the Hyper-Connections) is profiled:
#   abl_nople     stock model, PLE n-gram contribution knocked out (arm option ple=off: the layer runs, its output is dropped)
#   abl_qsa8k     stock model, QSA indexer budget 2048 -> 8192 tokens (qsa_budget=8192: the largest this vLLM build's top-k kernels
#                 support, k = 2048 blocks; dense attention up to 8192 tokens, 4x the sparse budget beyond; the indexer still runs)
# plus bench/decode_profile.py: batch-1 decode ms/token, memory and a kernel-time breakdown by component for stock, both
# ablations, the loop arms (T=2/3, the GLM-style arm when trained) and stock with its MTP head as a draft (speed only).
# Everything else -- prompts, seeds, caps, sampling, graders -- is the main arms' protocol (bench/run_arm_sweep.sh).
#   ablation_arm.sh smoke    GPU=<g>                        # bench/ablation_smoke.py: engines build, switches verified, equivalence
#   ablation_arm.sh profile  GPU=<g> [ARMS="stock nople ..."] # one bench/decode_profile.py run per row (default: every row available)
#   ablation_arm.sh sweep <nople|qsa8k> GPU=<g> PORT=<p> [STEPS=gpqa,hb,ref,ab] [WAIT_PID=<pid>]
#   ablation_arm.sh finish <nople|qsa8k>                     # grading: pinned grader (llmgrade + hbgrade) under the lock, then the second grader
# Runs from the MAIN checkout. Output: $BENCH/abl_<x>/..., $BENCH/healthbench/healthbench_pro_abl_<x>.*, $BENCH/decode_profile/,
# $BENCH/_smoke_ablation/; logs $LOGS/smoke_ablation.log, $LOGS/profile_<row>.log, $LOGS/sweep_abl_<x>_<steps>.log, $LOGS/finish_abl_<x>.log.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=${BENCH:-/dev/shm/bench/adapter_study} LOGS=${LOGS:-/dev/shm/logs/adapter_study} HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
PY=/opt/vllm/bin/python
R=/dev/shm/runs/adapter_study
WHAT=${1:?smoke|profile|sweep|finish}
ts() { date -u +%FT%TZ; }
mkdir -p "$LOGS"
arm_of() {   # arm spec of an ablation / profile row
  case "$1" in
    stock) echo "stock|stock|1|none" ;;
    nople|abl_nople) echo "abl_nople|stock|1|none|ple=off" ;;
    qsa8k|abl_qsa8k) echo "abl_qsa8k|stock|1|none|qsa_budget=8192" ;;
    loop_t2|loop_t3|glm_t2) echo "$1|looped|${1: -1}|$R/$1/ckpt_best_alesha_v3.safetensors" ;;
    stock_mtp1) echo "stock|stock|1|none" ;;
    *) return 1 ;;
  esac
}
gpu_free() { local used; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '); (( used < 1000 )); }
case "$WHAT" in
  smoke)
    GPU=${GPU:?set GPU=<index>}
    gpu_free "$GPU" || { echo "GPU $GPU busy"; exit 3; }
    LOG=$LOGS/smoke_ablation.log
    echo "[$(ts)] ablation smoke on GPU $GPU; log $LOG"
    CUDA_VISIBLE_DEVICES=$GPU $PY -u bench/ablation_smoke.py --out "$BENCH/_smoke_ablation" > "$LOG" 2>&1
    rc=$?; grep -E '^\[smoke\]|^SMOKE|qwen4_ablation\]|\[bench\] ablation' "$LOG" | cut -c1-300 | tail -n 20
    echo "[$(ts)] smoke exit $rc"; exit $rc ;;
  profile)
    GPU=${GPU:?set GPU=<index>}
    gpu_free "$GPU" || { echo "GPU $GPU busy"; exit 3; }
    ROWS=${ARMS:-"stock nople qsa8k loop_t2 loop_t3 glm_t2 stock_mtp1"}
    OUT=$BENCH/decode_profile; mkdir -p "$OUT"
    rc=0
    for row in $ROWS; do
      ARM=$(arm_of "$row") || { echo "unknown profile row '$row'"; rc=1; continue; }
      if [[ "$row" == glm_t2 && ! -f "$R/glm_t2/GLM_T2_READY" ]]; then echo "[$(ts)] glm_t2 not trained yet; skipping its profile row"; continue; fi
      TAGF=${ARM%%|*}; [[ "$row" == stock_mtp1 ]] && TAGF=stock_mtp1     # decode_profile.py names its JSON after the arm tag (abl_nople, not nople)
      if [[ -f "$OUT/decode_profile_$TAGF.json" ]]; then echo "[$(ts)] $row: profile exists ($OUT/decode_profile_$TAGF.json), skipping"; continue; fi
      EXTRA=(); [[ "$row" == stock_mtp1 ]] && EXTRA=(--mtp 1 --tag stock_mtp1)
      LOG=$LOGS/profile_$row.log
      echo "[$(ts)] decode profile $row (arm '$ARM') on GPU $GPU; log $LOG"
      CUDA_VISIBLE_DEVICES=$GPU $PY -u bench/decode_profile.py --arm "$ARM" --out "$OUT" "${EXTRA[@]}" > "$LOG" 2>&1
      r=$?; grep -E '^\[profile\]' "$LOG" | cut -c1-300 | tail -n 6
      if (( r != 0 )); then echo "[$(ts)] $row: decode profile FAILED (rc $r), see $LOG"; [[ "$row" == stock_mtp1 ]] || rc=1; fi
    done
    echo "[$(ts)] profile rows done (rc $rc)"; exit $rc ;;
  sweep)
    X=${2:?nople|qsa8k}; ARM=$(arm_of "$X") || { echo "unknown ablation '$X'"; exit 2; }; TAG=${ARM%%|*}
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
    X=${2:?nople|qsa8k}; ARM=$(arm_of "$X") || { echo "unknown ablation '$X'"; exit 2; }; TAG=${ARM%%|*}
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
      echo "[$(ts)] ABLATION ARM FINISHED $TAG rc=$rc"
      exit $rc
    } > "$LOG" 2>&1 ;;
  *) echo "usage: $0 smoke|profile|sweep <nople|qsa8k>|finish <nople|qsa8k>"; exit 2 ;;
esac
