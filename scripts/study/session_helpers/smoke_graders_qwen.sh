#!/bin/bash
# Grader smokes on the retargeted code (installed in the main checkout): the HealthBench rubric grader (3 examples) and the final-answer
# extractor (8 rows each of GPQA, AIME 2024, MMLU-Pro) with the pinned Qwen3.8-Max grader, key on stdin exactly as
# bench/run_arm_sweep.sh pipes it. Inputs are copies of stock-arm rows; outputs stay in _smoke_* dirs.
set -uo pipefail
WT=/workspace/qwen4-35b-3a-looped   # the MAIN checkout: vendored data symlinks, plugin install and sandbox link live there; PY=/opt/vllm/bin/python
PY=/opt/vllm/bin/python
HB=/dev/shm/bench/_smoke_hb_qwen; GR=/dev/shm/bench/_smoke_grade_qwen; CACHE=/dev/shm/bench/stock/ref_suites/_cache
cd "$WT" || exit 2
log() { echo "[grader-smoke $(date -u +%T)] $*"; }
withkey() { ( . scripts/openrouter_env.sh && printf '%s\n' "$OPENROUTER_API_KEY" | env -u OPENROUTER_API_KEY "$@" ); }
rm -rf "$HB" "$GR"; mkdir -p "$HB" "$GR"
head -n 3 /dev/shm/bench/kimi_study/healthbench/healthbench_pro_stock.responses.jsonl > "$HB/healthbench_pro_stock.responses.jsonl"
cp /dev/shm/bench/kimi_study/stock/gpqa_diamond/gpqa_diamond_stock.jsonl "$GR/"
cp /dev/shm/bench/stock/ref_suites/aime_2024_official_stock.jsonl /dev/shm/bench/stock/ref_suites/mmlu_pro_500_stock.jsonl "$GR/"
rc=0
log "HealthBench grader: 3 examples -> $HB"
withkey "$PY" -u bench/healthbench_pro.py grade --grader llm --api-key-stdin --judge-workers 8 --out "$HB" 2>&1 | grep -v -E '^\[transformers\]' | tail -n 12 | cut -c1-240
r=${PIPESTATUS[0]}; (( r == 0 )) || { rc=1; log "HB grade FAILED rc=$r"; }
echo "== HB summary =="; "$PY" -I -c 'import json,sys; j=json.load(open(sys.argv[1])); print(json.dumps({k:j.get(k) for k in j if k not in ("per_theme","per_axis","by_theme","by_axis")}, indent=0)[:1500])' "$HB/healthbench_pro_stock.summary.json" 2>&1 | head -n 40
echo "== HB grader calls: parsed / model / provider / effort =="; "$PY" -I -c '
import json,sys,collections
C=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(len(C),"calls; verdict parsed:", sum(1 for c in C if c.get("criteria_met") is not None or c.get("verdict") is not None), "; keys:", sorted(C[0].keys())[:14])
L=[json.loads(l) for l in open(sys.argv[2]) if l.strip()]
print(len(L),"ledger rows", dict(collections.Counter((r.get("model"),r.get("provider"),r.get("provider_ok"),r.get("effort"),r.get("finish_reason")) for r in L)), "cost", round(sum(float(r.get("cost") or 0) for r in L),4))
' "$HB/healthbench_pro_stock.grader_calls.jsonl" "$HB/healthbench_llm_grader_ledger.jsonl" 2>&1 | head -n 6
for spec in "gpqa gpqa_diamond_stock.jsonl" "aime aime_2024_official_stock.jsonl" "mmlu_pro mmlu_pro_500_stock.jsonl"; do
  set -- $spec; kind=$1; rows="$GR/$2"
  extra=(); [[ "$kind" != gpqa ]] && extra=(--cache-dir "$CACHE")
  log "extractor: --kind $kind, 8 rows of $2"
  withkey "$PY" -u bench/llm_answer_grade.py --api-key-stdin --kind "$kind" --rows "$rows" --workers 8 --limit 8 "${extra[@]}" 2>&1 | grep -v -E '^\[transformers\]' | tail -n 6 | cut -c1-240
  r=${PIPESTATUS[0]}; (( r == 0 )) || { rc=1; log "extractor $kind FAILED rc=$r"; }
  stem="${rows%.jsonl}"
  echo "  summary: $(cut -c1-600 "$stem.llm_summary.json" 2>/dev/null | tr -d '\n')"
  "$PY" -I -c '
import json,sys
for l in open(sys.argv[1]):
    r=json.loads(l); print("   ", r.get("id", r.get("idx")), "gold", r.get("gold"), "| llm", r.get("llm_extracted"), "correct", r.get("llm_correct"), "| regex", r.get("prog_extracted", r.get("pred")), "correct", r.get("prog_correct"), "| agree", r.get("agree"), "| err", r.get("llm_error"))
' "$stem.llm_grades.jsonl" 2>&1 | head -n 10
done
log "grader smokes done rc=$rc"; exit $rc
