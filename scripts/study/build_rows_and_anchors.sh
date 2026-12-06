#!/bin/bash
# Data step of the adapter study, the recipe recorded in the vendored code: self-distilled traces -> tokenized anchor rows
# (third_party/loopedqwen/scripts/build_qwen4_anchor_rows.py, defaults: 1,220 think + 380 direct rows, 48 val,
# 280 ret, max 8192 tokens, seed 42) -> boundary-12 anchor store (loopedqwen_next/scripts/produce_fp8_anchors.py:
# frozen prelude L0..11 incl. PLE run once per row, bf16 [L, 8192] entries, SHA-256 per entry). Both arms read the
# same store read-only. Runs from the MAIN checkout; GPU=<index> selects the anchor GPU. Usage: GPU=6 build_rows_and_anchors.sh
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
SNAP=/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920
D=/dev/shm/data/self_distill; A=/dev/shm/data/anchors_b12; L=/dev/shm/logs/adapter_study
PY=/dev/shm/venv/looptrain/bin/python
export PYTHONPATH=/workspace/qwen4-35b-3a-looped/third_party/loopedqwen_next/src
GPU=${GPU:?set GPU=<index>}
ts() { date -u +%FT%TZ; }
[[ -s "$D/sft_verified_qwen4_35b.jsonl" ]] || { echo "traces missing: $D/sft_verified_qwen4_35b.jsonl"; exit 3; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' '); (( used < 1000 )) || { echo "GPU $GPU busy (${used} MiB)"; exit 3; }
[[ -e "$A" ]] && { echo "anchor store $A already exists; refusing to overwrite"; exit 3; }
mkdir -p "$L"

echo "[$(ts)] rows: build_qwen4_anchor_rows.py (defaults) from $(wc -l < "$D/sft_verified_qwen4_35b.jsonl") traces"
"$PY" -u third_party/loopedqwen/scripts/build_qwen4_anchor_rows.py --model-path "$SNAP" --traces-jsonl "$D/sft_verified_qwen4_35b.jsonl" \
  --out-jsonl "$D/rows.jsonl" --max-think 1220 --max-direct 380 --n-val 48 --n-ret 280 --max-seq-len 8192 --seed 42 2>&1 | tee "$L/build_rows.log" | grep -v -E '^\[transformers\]' | tail -n 12 | cut -c1-200
[[ -s "$D/rows.jsonl" ]] || { echo "rows build failed"; exit 4; }
"$PY" - "$D/rows.jsonl" "$D/rows_summary.json" <<'PY'
import collections, hashlib, json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
by_bucket = collections.Counter(r["bucket"] for r in rows); by_eff = collections.Counter((r["bucket"], r["effort"]) for r in rows)
lens = [len(r["input_ids"]) for r in rows]; plens = [r["prompt_len"] for r in rows]
s = {"rows": len(rows), "by_bucket": dict(by_bucket), "by_bucket_effort": {f"{a}/{b}": c for (a, b), c in sorted(by_eff.items())},
     "tokens_total": sum(lens), "tokens_max": max(lens), "tokens_mean": round(sum(lens) / len(rows), 1),
     "supervised_tokens_total": sum(l - p for l, p in zip(lens, plens)),
     "anchor_bytes_estimate_bf16": sum(lens) * 8192 * 2, "rows_sha256": hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()}
json.dump(s, open(sys.argv[2], "w"), indent=1); print("rows summary:", json.dumps(s)[:600])
PY

echo "[$(ts)] anchors: produce_fp8_anchors.py --core-start 12 on GPU $GPU -> $A"
CUDA_VISIBLE_DEVICES=$GPU "$PY" -u third_party/loopedqwen_next/scripts/produce_fp8_anchors.py --model-path "$SNAP" --rows-jsonl "$D/rows.jsonl" \
  --anchor-store "$A" --core-start 12 --max-seq-len 8192 --think-start-id 248068 --think-end-id 248069 2>&1 | tee "$L/produce_anchors.log" | grep -v -E '^\[transformers\]' | tail -n 8 | cut -c1-200
echo "[$(ts)] anchor store: $(find "$A" -type f | wc -l) files, $(du -sh "$A" | cut -f1); free in /dev/shm: $(df -h /dev/shm | awk 'NR==2{print $4}')"
"$PY" - "$A" "$D/anchors_summary.json" <<'PY'
import json, sys, os
from looped_qwen_next.anchor_store import BoundaryAnchorStore
st = BoundaryAnchorStore(sys.argv[1]); ents = list(st.entries())
by = {}
for m in ents: by[m.bucket] = by.get(m.bucket, 0) + 1
tot = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(sys.argv[1]) for f in fs)
s = {"entries": len(ents), "by_bucket": by, "bytes": tot, "core_start": 12}
json.dump(s, open(sys.argv[2], "w"), indent=1); print("anchor summary:", s)
PY
echo "[$(ts)] DATA STEP DONE"
