#!/bin/bash
# Restart the Kimi teacher with --workers 150 (user-approved), at a batch boundary: right after a
# "batch N/4632" line the batch's rows are flushed and the next batch's calls have barely started,
# so nothing is mid-write and at most a few seconds of in-flight calls are lost.  The relaunch is the
# identical command (same wrapper, cwd, log, flags) with only --workers changed 48 -> 150; the script
# resumes from traces.jsonl/rejects.jsonl by itself.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
LOG=/dev/shm/logs/kimi_teacher.log; OUT=/dev/shm/data/kimi_traces
PY_PID=339272; WRAP_PID=339262
ts() { date -u +%T; }
[[ "$(tr '\0' ' ' < /proc/$PY_PID/cmdline 2>/dev/null)" == *"distill_kimi_traces.py --api-key-stdin"*"--workers 48"* ]] || { echo "pid $PY_PID is not the 48-worker teacher"; exit 3; }
last=$(grep -c 'batch [0-9]*/4632' "$LOG")
echo "[$(ts)] waiting for the next batch line ($last so far; last: $(grep 'batch [0-9]*/4632' "$LOG" | tail -n 1 | cut -c1-70))"
while true; do
  n=$(grep -c 'batch [0-9]*/4632' "$LOG")
  (( n > last )) && break
  kill -0 "$PY_PID" 2>/dev/null || { echo "[$(ts)] teacher python $PY_PID exited before the restart"; tail -n 3 "$LOG"; exit 3; }
  sleep 1
done
echo "[$(ts)] boundary reached: $(grep 'batch [0-9]*/4632' "$LOG" | tail -n 1 | cut -c1-200)"
kill -TERM "$PY_PID"
for i in $(seq 1 30); do kill -0 "$PY_PID" 2>/dev/null || break; sleep 1; done
kill -0 "$PY_PID" 2>/dev/null && { echo "[$(ts)] python still alive after 30 s; sending KILL"; kill -KILL "$PY_PID"; sleep 2; }
for i in $(seq 1 10); do kill -0 "$WRAP_PID" 2>/dev/null || break; sleep 1; done
echo "[$(ts)] stopped: python alive=$(kill -0 $PY_PID 2>/dev/null && echo yes || echo no), wrapper alive=$(kill -0 $WRAP_PID 2>/dev/null && echo yes || echo no), distill processes left: $(pgrep -fc '[d]istill_kimi_traces.py')"
echo "[$(ts)] integrity of the teacher's files:"
/opt/vllm/bin/python -I - "$OUT" <<'EOF'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1]); bad = 0
for name in ("traces.jsonl", "candidates.jsonl", "rejects.jsonl", "ledger.jsonl"):
    p = d / name; n = 0
    if not p.exists():
        print(f"  {name}: missing"); continue
    with open(p, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                json.loads(line); n += 1
            except Exception as e:
                bad += 1; print(f"  {name}: line {i} does not parse: {e}")
    print(f"  {name}: {n} rows, all parse" if not bad else f"  {name}: {n} rows parse")
sys.exit(1 if bad else 0)
EOF
rc=$?; (( rc == 0 )) || { echo "[$(ts)] JSONL integrity check FAILED; NOT relaunching"; exit 4; }
before=$(wc -l < "$LOG")
( . scripts/openrouter_env.sh && setsid nohup bash -c 'printf "%s\n" "$OPENROUTER_API_KEY" | HF_HOME=/dev/shm/hf scripts/as_grader.sh /opt/vllm/bin/python -u scripts/distill_kimi_traces.py --api-key-stdin --out-dir /dev/shm/data/kimi_traces --workers 150 --batch-size 40 --reserve-credits 10 --effort max' >> "$LOG" 2>&1 < /dev/null & )
sleep 5
echo "[$(ts)] relaunched; distill processes: $(pgrep -fc '[d]istill_kimi_traces.py')"
for i in $(seq 1 150); do
  tail -n +$((before + 1)) "$LOG" | grep -q -E 'prompts to sample \(|Traceback|Error' && break
  sleep 2
done
echo "[$(ts)] new run's first lines:"; tail -n +$((before + 1)) "$LOG" | grep -E 'clean prompt pool|OpenRouter credits|catch-up|prompts to sample|Traceback|Error' | cut -c1-200
NEWPID=$(pgrep -f '^/opt/vllm/bin/python -u scripts/distill_kimi_traces.py' | tail -n 1)
echo "[$(ts)] new python pid ${NEWPID:-none}; user $(ps -o user= -p ${NEWPID:-1}); $(grep 'Max processes' /proc/${NEWPID:-1}/limits 2>/dev/null | tr -s ' ')"
echo "[$(ts)] argv: $(tr '\0' ' ' < /proc/${NEWPID:-1}/cmdline 2>/dev/null)"
