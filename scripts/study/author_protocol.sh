#!/bin/bash
# Reproduction of the released model card's evaluation protocol on this instance (bench/author_protocol.py; the author's
# order of 2026-12-06 after "how are we getting different numbers than this"): the stock model and the released adapter
# sliderforthewin/Looped-Qwen4-35B-A3B (ckpt_best_alesha_v3.safetensors) served from the official FP8 checkpoint with an
# FP8 KV cache (arm options base=fp8,kv=fp8), scored with the author's own harness code (suites, prompts, sampling,
# 28,672-token cap, stop-only grading).  Arms (the scorecard's six columns plus one control):
#   stock        ap_stock         Stock T=1                       t3        ap_t3        Looped T=3 (released adapter)
#   d1           ap_d1            d=1 control (adapter, 1 pass)   t3_cd015  ap_t3_cd015  T=3 + LoopCD omega 0.15, ref first
#   t2           ap_t2            Looped T=2                      t2_cd020  ap_t2_cd020  T=2 + LoopCD omega 0.20, ref first
#   stock_kvbf16 ap_stock_kvbf16  control: the same protocol with the KV cache in BF16 (isolates the KV-cache dtype)
#   author_protocol.sh prepare                    # datasets (network), suite sizes, the released adapter's sha256 (no GPU)
#   author_protocol.sh smoke GPU=<g>              # one engine (FP8 + FP8 KV cache + released adapter at T=3), two greedy prompts
#   author_protocol.sh run GPU=<g> [ARMS="stock t3 ..."] [SKIP_SMOKE=1]   # smoke, then every arm in turn (one engine each)
#   author_protocol.sh rescore                     # re-score this study's BF16 and FP8 outputs under the card's rule (published headline table)
#   author_protocol.sh report
# Runs from the MAIN checkout under the grader sandbox (generated code is executed by the graders).  Output:
# $BENCH/author_protocol/<tag>/..., logs $LOGS/author_protocol_<mode|tag>.log.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=${BENCH:-/dev/shm/bench/adapter_study} LOGS=${LOGS:-/dev/shm/logs/adapter_study} HF_HOME=/dev/shm/hf
PY=/opt/vllm/bin/python
REF=/dev/shm/hf/ref_adapter/ckpt_best_alesha_v3.safetensors
OUT=$BENCH/author_protocol; CACHE=$OUT/_cache
SERVE="base=fp8,kv=fp8"
WHAT=${1:?prepare|smoke|run|report|arms}
ts() { date -u +%FT%TZ; }
mkdir -p "$LOGS"
arm_of() {
  case "$1" in
    stock)        echo "ap_stock|stock|1|none|$SERVE" ;;
    d1)           echo "ap_d1|control|1|$REF|$SERVE" ;;
    t2)           echo "ap_t2|looped|2|$REF|$SERVE" ;;
    t2_cd020)     echo "ap_t2_cd020|looped|2|$REF|cd_omega=0.20,cd_ref=first,$SERVE" ;;
    t3)           echo "ap_t3|looped|3|$REF|$SERVE" ;;
    t3_cd015)     echo "ap_t3_cd015|looped|3|$REF|cd_omega=0.15,cd_ref=first,$SERVE" ;;
    stock_kvbf16) echo "ap_stock_kvbf16|stock|1|none|base=fp8" ;;
    *) return 1 ;;
  esac
}
DEFAULT_ARMS="stock t3 stock_kvbf16 t3_cd015 t2 t2_cd020 d1"
gpu_free() { local used; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '); (( used < 1000 )); }
grader_prep() {   # the suites run as the unprivileged grader: it owns the output tree and must read the adapter and the datasets
  mkdir -p "$OUT" "$CACHE"; chown -R grader:grader "$OUT"
  runuser -u grader -- test -r "$REF" || chmod a+r "$REF"
  runuser -u grader -- test -r "$REF" || { echo "$REF is not readable by the grader"; exit 3; }
}
case "$WHAT" in
  arms) for a in $DEFAULT_ARMS; do arm_of "$a"; done ;;
  prepare)
    LOG=$LOGS/author_protocol_prepare.log
    mkdir -p "$OUT" "$CACHE"
    echo "[$(ts)] prepare (datasets, suite sizes, released adapter sha256); log $LOG"
    HF_HUB_OFFLINE=0 $PY -u bench/author_protocol.py --prepare --out "$OUT" --cache-dir "$CACHE" --ref "$REF" > "$LOG" 2>&1; rc=$?
    grep -E '^\[prepare\]' "$LOG" | cut -c1-300; grader_prep
    echo "[$(ts)] prepare exit $rc"; exit $rc ;;
  smoke)
    GPU=${GPU:?set GPU=<index>}; gpu_free "$GPU" || { echo "GPU $GPU busy"; exit 3; }; grader_prep
    LOG=$LOGS/author_protocol_smoke.log
    echo "[$(ts)] smoke: $(arm_of t3) on GPU $GPU; log $LOG"
    CUDA_VISIBLE_DEVICES=$GPU scripts/as_grader.sh $PY -u bench/author_protocol.py --arm "$(arm_of t3)" --out "$OUT" --cache-dir "$CACHE" --smoke > "$LOG" 2>&1; rc=$?
    grep -E '^\[bench\] (base|kv cache|engine ready)|^\[ap\]|SMOKE' "$LOG" | cut -c1-300 | tail -n 12
    echo "[$(ts)] smoke exit $rc"; exit $rc ;;
  run)
    GPU=${GPU:?set GPU=<index>}; ARMS=${ARMS:-$DEFAULT_ARMS}; grader_prep
    if [[ "${SKIP_SMOKE:-0}" != 1 && ! -f "$OUT/ap_t3/smoke_ap_t3.json" ]]; then
      GPU=$GPU "$0" smoke || { echo "[$(ts)] SMOKE FAILED; no arm run"; exit 4; }
    fi
    rc=0
    for a in $ARMS; do
      ARM=$(arm_of "$a") || { echo "unknown arm '$a'"; rc=1; continue; }; TAG=${ARM%%|*}
      LOG=$LOGS/author_protocol_$TAG.log
      echo "[$(ts)] arm $TAG ('$ARM') on GPU $GPU; log $LOG"
      CUDA_VISIBLE_DEVICES=$GPU scripts/as_grader.sh $PY -u bench/author_protocol.py --arm "$ARM" --out "$OUT" --cache-dir "$CACHE" >> "$LOG" 2>&1; r=$?
      grep -E '^\[ap\] ap_[a-z0-9_]+ [a-z0-9_]+:' "$LOG" | cut -c1-200 | tail -n 8
      if (( r != 0 )); then echo "[$(ts)] arm $TAG FAILED (rc $r), see $LOG"; rc=1; else echo "[$(ts)] arm $TAG done"; fi
    done
    echo "[$(ts)] AUTHOR PROTOCOL RUN DONE (rc $rc)"; "$0" rescore; "$0" report; exit $rc ;;
  report) $PY bench/author_protocol.py --report --out "$OUT" ;;
  rescore)   # this study's outputs under the card's rule and on its problem subsets: the BF16 arms, then the FP8 arms (feeds the published headline table)
    $PY scripts/study/rescore_author_cap.py --out "$OUT/rescore_bf16_arms.json" > "$LOGS/rescore_bf16_arms.log" 2>&1 || { echo "BF16 re-scoring failed (see $LOGS/rescore_bf16_arms.log)"; exit 5; }
    $PY scripts/study/rescore_author_cap.py --arms stock_fp8,loop_t2_fp8,loop_t3_fp8,loopcd_t2_fp8,loopcd_t3_fp8,glm_t2_fp8 --out "$OUT/rescore_fp8_arms.json" > "$LOGS/rescore_fp8_arms.log" 2>&1 || { echo "FP8 re-scoring failed (see $LOGS/rescore_fp8_arms.log)"; exit 5; }
    echo "[$(ts)] re-scoring written: $OUT/rescore_bf16_arms.json, $OUT/rescore_fp8_arms.json (arms with no reference-suite files yet are left out)" ;;
  *) echo "usage: $0 prepare|smoke|run|report|rescore|arms"; exit 2 ;;
esac
