#!/bin/bash
# Extractor smoke for the --kind aime / mmlu_pro code paths on 8 rows each of the stock reference-suite rows just
# produced by bench/ref_suites.py (these rows store the completion in `raw`); gold and question come from the
# suite cache. Copies only; outputs stay in the smoke dir. Run from the MAIN checkout, key on stdin as the sweep does.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
PY=/opt/vllm/bin/python
SRC=/dev/shm/bench/kimi_study/stock/ref_suites; CACHE="$SRC/_cache"; GR=/dev/shm/bench/_smoke_grade_qwen/ref
log() { echo "[extractor-smoke $(date -u +%T)] $*"; }
withkey() { ( . scripts/openrouter_env.sh && printf '%s\n' "$OPENROUTER_API_KEY" | env -u OPENROUTER_API_KEY "$@" ); }
rm -rf "$GR"; mkdir -p "$GR"; rc=0
for spec in "aime aime_2024_official" "mmlu_pro mmlu_pro_500"; do
  set -- $spec; kind=$1; suite=$2
  cp "$SRC/${suite}_stock.jsonl" "$GR/"
  cap=$("$PY" -I -c 'import json,sys; j=json.load(open(sys.argv[1])); print(j.get("cap_tokens") or j.get("cap") or 65536); print(sorted(j.keys()), file=sys.stderr)' "$SRC/${suite}_stock.summary.json" 2>"$GR/${suite}.summary_keys.txt")
  log "--kind $kind --suite $suite: 8 rows, cap-tokens $cap (summary keys: $(cut -c1-200 "$GR/${suite}.summary_keys.txt"))"
  withkey "$PY" -u bench/llm_answer_grade.py --api-key-stdin --kind "$kind" --suite "$suite" --rows "$GR/${suite}_stock.jsonl" --cache-dir "$CACHE" --cap-tokens "$cap" --workers 8 --limit 8 2>&1 | grep -v -E '^\[transformers\]' | tail -n 6 | cut -c1-240
  r=${PIPESTATUS[0]}; (( r == 0 )) || { rc=1; log "extractor $kind FAILED rc=$r"; }
  echo "  summary: $(cut -c1-700 "$GR/${suite}_stock.llm_summary.json" 2>/dev/null | tr -d '\n')"
  "$PY" -I -c '
import json,sys
for l in open(sys.argv[1]):
    r=json.loads(l); print("   ", r.get("id", r.get("idx")), "gold", r.get("gold"), "| llm", r.get("llm_extracted"), "correct", r.get("llm_correct"), "| regex", r.get("prog_extracted", r.get("pred")), "correct", r.get("prog_correct"), "| agree", r.get("agree"), "| err", r.get("llm_error"))
' "$GR/${suite}_stock.llm_grades.jsonl" 2>&1 | head -n 10
done
log "extractor smokes done rc=$rc"; exit $rc
