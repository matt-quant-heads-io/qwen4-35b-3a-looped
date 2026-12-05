#!/bin/bash
# Teacher smoke on the retargeted code (installed in the main checkout): 5 prompts through scripts/distill_teacher_traces.py with the
# pinned Qwen3.8-Max teacher (same flags as the earlier 5-prompt smoke), then the driver's exact SFT-builder
# command on those rows into a smoke data dir. Nothing touches /dev/shm/data/teacher_traces or v3_teacher.
set -uo pipefail
WT=/workspace/qwen4-35b-3a-looped   # the MAIN checkout: vendored data symlinks, plugin install and sandbox link live there
OUT=/dev/shm/data/teacher_traces_smoke_qwen
DATA=/dev/shm/data/_smoke_v3_teacher
cd "$WT" || exit 2
source <(sed '/^case "\${1:-}" in/,$d' scripts/run_adapter_study.sh); ROOT="$WT"   # MODEL_HF, POOL_SRC, PY
set +e
log() { echo "[teacher-smoke $(date -u +%T)] $*"; }
rm -rf "$OUT" "$DATA"; mkdir -p "$OUT" && chown grader:grader "$OUT"
log "teacher: 5 prompts, k_think 3 / k_direct 2, workers 15, batch 5 -> $OUT"
t0=$SECONDS
( . scripts/openrouter_env.sh && printf '%s\n' "$OPENROUTER_API_KEY" | HF_HOME=/dev/shm/hf scripts/as_grader.sh "$PY" -u scripts/distill_teacher_traces.py \
    --api-key-stdin --out-dir "$OUT" --limit 5 --workers 15 --batch-size 5 ) 2>&1 | grep -v -E '^\[transformers\]' | cut -c1-240
rc=${PIPESTATUS[0]}; log "teacher rc=$rc in $(( SECONDS - t0 ))s"
echo "== manifest =="; "$PY" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print(json.dumps({k:m.get(k) for k in ("teacher","finished_utc","kept_this_run","rejected_this_run","api","rows_on_disk")}, indent=0))' "$OUT/manifest.json"
echo "== rows =="; "$PY" -I -c '
import json,sys,collections
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(len(rows),"rows", dict(collections.Counter(r["mode"] for r in rows)), "source_model", {r["source_model"] for r in rows})
for r in rows: t=r["teacher"]; print(" ", r["id"], r["mode"], r["domain"], "tokens", r["tokens"], "| provider", t.get("provider"), "provider_ok", t.get("provider_ok"), "effort", t.get("effort"), "finish", t.get("finish_reason"), "reasoning_tok", (t.get("usage") or {}).get("completion_tokens_details",{}).get("reasoning_tokens"), "cost", t.get("cost_usd"), "| sel", r["selection"]["k_sampled"], r["selection"]["k_verified"])
' "$OUT/traces.jsonl"
echo "== ledger: models/providers/provider_ok/finish =="; "$PY" -I -c '
import json,sys,collections
L=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(len(L),"calls", dict(collections.Counter((r["model"],r["provider"],r["provider_ok"],r["finish_reason"],r["effort"]) for r in L)), "cost", round(sum(float(r.get("cost") or 0) for r in L),4))
' "$OUT/ledger.jsonl"
echo "== rejects =="; wc -l < "$OUT/rejects.jsonl"
(( rc == 0 )) || { log "teacher smoke FAILED; not building SFT data"; exit 1; }
log "SFT builder (driver's command) -> $DATA"
mkdir -p "$DATA"
( "$PY" -u scripts/build_qwen4_sft_dataset.py --traces "$OUT/traces.jsonl" --model-dir "$MODEL_HF" --out-dir "$DATA" \
    --min-tokens 120 --max-tokens 6000 --exec-trace-frac 0.20 --max-prog-bug 250 --max-prog-opt 250 --workers 8 --seed 42 ) 2>&1 | tail -n 8 | cut -c1-220
rcb=${PIPESTATUS[0]}; log "builder rc=$rcb"
cp -f "$POOL_SRC" "$DATA/rlvr_pool.jsonl"; cp -f "$OUT/manifest.json" "$DATA/teacher_manifest.json"; chown -R grader:grader "$DATA"
echo "== builder manifest =="; "$PY" -I -c 'import json,sys; j=json.load(open(sys.argv[1])); print(json.dumps({k:j[k] for k in ("total_items","items_le_2048","items_4k_curated","think_items","direct_items","sources")}))' "$DATA/manifest.json"
echo "== teacher rows in the SFT files =="; grep -c 'teacher_distill' "$DATA/sft_train_2k.jsonl" "$DATA/sft_train_4k_curated.jsonl"; grep -o '"source": *"teacher_distill[^"]*"' "$DATA/sft_train_2k.jsonl" | sort | uniq -c
exit $(( rc || rcb ))
