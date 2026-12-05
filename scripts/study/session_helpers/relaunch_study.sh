#!/bin/bash
# Launch the Qwen3.8-Max teacher (grader sandbox, key on stdin) and the study driver from the MAIN checkout.
# Refuses to start if a teacher or driver process is already alive. WORKERS / BATCH are the only knobs.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
WORKERS="${WORKERS:-150}"; BATCH="${BATCH:-40}"
L=/dev/shm/logs/adapter_study; mkdir -p "$L" /dev/shm/runs/adapter_study /dev/shm/data/teacher_traces
chown grader:grader /dev/shm/data/teacher_traces
ts() { date -u +%FT%TZ; }
pgrep -f '[d]istill_teacher_traces.py' >/dev/null && { echo "a teacher process is already running"; exit 3; }
pgrep -f '[r]un_adapter_study.sh' >/dev/null && { echo "a driver process is already running"; exit 3; }
[[ -f scripts/distill_teacher_traces.py && -x scripts/run_adapter_study.sh ]] || { echo "retargeted scripts missing in main"; exit 3; }
echo "[$(ts)] main HEAD $(git rev-parse --short HEAD); pinned: $(/opt/vllm/bin/python -c 'import sys; sys.path.insert(0,"scripts"); import openrouter_client as c; print(c.JUDGE_MODEL, "@", c.JUDGE_PROVIDER, "effort", c.JUDGE_EFFORT)')"
( . scripts/openrouter_env.sh && setsid nohup bash -c 'printf "%s\n" "$OPENROUTER_API_KEY" | HF_HOME=/dev/shm/hf scripts/as_grader.sh /opt/vllm/bin/python -u scripts/distill_teacher_traces.py --api-key-stdin --out-dir /dev/shm/data/teacher_traces --workers '"$WORKERS"' --batch-size '"$BATCH"' --reserve-credits 10 --effort max' >> "$L/teacher.log" 2>&1 < /dev/null & )
sleep 3
echo "[$(ts)] teacher launched (workers $WORKERS, batch $BATCH): $(pgrep -fc '[d]istill_teacher_traces.py') process(es); log $L/teacher.log"
setsid nohup scripts/run_adapter_study.sh all >> "$L/driver.log" 2>&1 < /dev/null &
sleep 3
echo "[$(ts)] driver launched: $(pgrep -fc '[r]un_adapter_study.sh') process(es); log $L/driver.log"
for i in $(seq 1 90); do grep -q -E 'prompts to sample|Traceback|Error' "$L/teacher.log" && break; sleep 2; done
echo "== teacher first lines =="; grep -E 'clean prompt pool|OpenRouter credits|catch-up|prompts to sample|Traceback|Error' "$L/teacher.log" | tail -n 6 | cut -c1-220
echo "== driver first lines =="; tail -n 5 "$L/driver.log" | cut -c1-220
P=$(pgrep -f '^/opt/vllm/bin/python -u scripts/distill_teacher_traces.py' | tail -n 1)
echo "== teacher python pid ${P:-none}: user $(ps -o user= -p ${P:-1}); $(grep 'Max processes' /proc/${P:-1}/limits 2>/dev/null | tr -s ' '); argv: $(tr '\0' ' ' < /proc/${P:-1}/cmdline 2>/dev/null)"
echo "== key not in the teacher's environment: $(tr '\0' '\n' < /proc/${P:-1}/environ 2>/dev/null | grep -c '^OPENROUTER_API_KEY=') occurrence(s)"
