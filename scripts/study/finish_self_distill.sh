#!/bin/bash
# Wait for every self-distillation shard to exit, then concatenate the shards in order into the SFT trace file the
# article's row builder expects, and append the counts to the manifest. Prints one report and exits (used as a
# background job that notifies on exit). Exit 1 if any shard failed or produced no file.
set -uo pipefail
OUT=/dev/shm/data/self_distill; L=/dev/shm/logs/adapter_study
ts() { date -u +%FT%TZ; }
n=0
while pgrep -f '[d]istill_qwen4_35b_traces.py' >/dev/null; do
  sleep 60; n=$((n+1))
  if (( n % 10 == 0 )); then
    for f in "$L"/self_distill_shard*.log; do echo "[$(date -u +%T)] $(basename "$f"): $(grep -E 'batch [0-9]+/[0-9]+' "$f" | tail -n 1 | cut -c1-150)"; done
  fi
  for f in "$L"/self_distill_shard*.log; do
    if grep -q -E '^Traceback|RuntimeError|CUDA out of memory|EngineDeadError' "$f" && ! grep -q 'DONE:' "$f"; then
      echo "[$(ts)] ERROR in $(basename "$f"):"; grep -E '^Traceback|Error' "$f" | tail -n 3 | cut -c1-200
    fi
  done
done
echo "[$(ts)] all shard processes exited after ${n} min"
rc=0
for f in "$L"/self_distill_shard*.log; do
  d=$(grep -E 'DONE:' "$f" | tail -n 1 | cut -c1-200); [[ -n "$d" ]] || { rc=1; d="NO DONE LINE: $(grep -E 'Error|Traceback' "$f" | tail -n 1 | cut -c1-160)"; }
  echo "  $(basename "$f"): $d"
done
N=$(/opt/vllm/bin/python -c 'import json; print(json.load(open("/dev/shm/data/self_distill/manifest.json"))["num_shards"])')
for ((i = 0; i < N; i++)); do [[ -s "$OUT/shard$i.jsonl" ]] || { echo "  missing/empty $OUT/shard$i.jsonl"; rc=1; }; done
(( rc == 0 )) || { echo "[$(ts)] FINISH ABORTED rc=$rc"; exit $rc; }
/opt/vllm/bin/python - "$OUT" "$N" <<'EOF'
import collections, hashlib, json, sys, time
out, n = sys.argv[1], int(sys.argv[2])
rows, seen, dup = [], set(), 0
for i in range(n):
    for line in open(f"{out}/shard{i}.jsonl"):
        r = json.loads(line); k = f"{r['id']}::{r['mode']}"
        if k in seen: dup += 1; continue
        seen.add(k); rows.append(r)
path = f"{out}/sft_verified_qwen4_35b.jsonl"
with open(path, "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
h = hashlib.sha256(open(path, "rb").read()).hexdigest()
by_mode = collections.Counter(r["mode"] for r in rows); by_dom = collections.Counter((r["mode"], r["domain"]) for r in rows)
toks = [int(r.get("tokens") or 0) for r in rows]
src = collections.Counter(r.get("source_model") for r in rows)
m = json.load(open(f"{out}/manifest.json"))
m.update({"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows_total": len(rows), "duplicates_dropped": dup,
          "rows_by_mode": dict(by_mode), "rows_by_mode_domain": {f"{a}/{b}": c for (a, b), c in sorted(by_dom.items())},
          "tokens_total": sum(toks), "tokens_max": max(toks) if toks else 0, "source_model": dict(src),
          "output": path, "output_sha256": h, "shard_rows": [sum(1 for _ in open(f"{out}/shard{i}.jsonl")) for i in range(n)]})
json.dump(m, open(f"{out}/manifest.json", "w"), indent=1)
print(f"rows {len(rows)} (dups dropped {dup}) | by mode {dict(by_mode)} | tokens total {sum(toks):,} max {max(toks) if toks else 0}")
print(f"by mode/domain: " + ", ".join(f"{a}/{b}={c}" for (a, b), c in sorted(by_dom.items())))
print(f"source_model: {dict(src)} | sha256 {h[:16]} | {path}")
EOF
echo "[$(ts)] SELF-DISTILL FINISHED"
