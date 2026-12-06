#!/bin/bash
# Strict re-scoring of this study's reference-suite outputs (bench/strict_rule.py: a 32,768-token budget, the model's maximum output length, stop-only
# grading, the two fixed LiveCodeBench v6 subsets) -- the cells of the published headline table.  Read-only over the per-item
# records; the BF16 arms first, then the FP8 arms (an arm whose files do not exist yet is left out and its cells render as
# `pending` in results/RESULTS.md).  Runs from the MAIN checkout.
#   scripts/study/strict_rescore.sh      # writes $BENCH/strict_rescore/rescore_{bf16,fp8}_arms.json; logs $LOGS/rescore_{bf16,fp8}_arms.log
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export BENCH=${BENCH:-/dev/shm/bench/adapter_study} LOGS=${LOGS:-/dev/shm/logs/adapter_study}
PY=/opt/vllm/bin/python
OUT=$BENCH/strict_rescore
mkdir -p "$OUT" "$LOGS"
ts() { date -u +%FT%TZ; }
$PY scripts/study/rescore_strict.py --bench "$BENCH" --out "$OUT/rescore_bf16_arms.json" > "$LOGS/rescore_bf16_arms.log" 2>&1 \
  || { echo "BF16 re-scoring failed (see $LOGS/rescore_bf16_arms.log)"; exit 5; }
$PY scripts/study/rescore_strict.py --bench "$BENCH" --arms stock_fp8,loop_t2_fp8,loop_t3_fp8,loopcd_t2_fp8,loopcd_t3_fp8,glm_t2_fp8 \
  --out "$OUT/rescore_fp8_arms.json" > "$LOGS/rescore_fp8_arms.log" 2>&1 || { echo "FP8 re-scoring failed (see $LOGS/rescore_fp8_arms.log)"; exit 5; }
echo "[$(ts)] re-scoring written: $OUT/rescore_bf16_arms.json, $OUT/rescore_fp8_arms.json (arms with no reference-suite files yet are left out)"
