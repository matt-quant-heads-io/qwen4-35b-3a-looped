#!/bin/bash
# Self-distillation of the stock Qwen4-35B-A3B (BF16 snapshot) into execution-verified SFT traces with the
# recorded recipe (third_party/loopedqwen/scripts/distill_qwen4_35b_traces.py: best-of-3 <think> rollouts at
# temperature 1.0 / top-p 0.95 / top-k 20, shortest verified rollout kept, 35 % of solved prompts also distilled
# in Direct mode, min 400 think chars, seed 42, prompt pool 1800/1100/1000/700 as in the recipe recorded in the
# vendored code (scripts/runpod_qwen4_35b_smart.py defaults), scrubbed against the eval cache).
# The deterministic clean pool is split across the idle GPUs as N shards; every shard runs inside the grader
# sandbox because verification executes model-generated code. Runs from the MAIN checkout. Idempotent guards:
# refuses to start when a distillation process is alive or a target GPU is busy.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
SNAP=/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920
OUT=/dev/shm/data/self_distill
L=/dev/shm/logs/adapter_study
SCRIPT=third_party/loopedqwen/scripts/distill_qwen4_35b_traces.py
GPUS=(${GPUS:-0 1 2 3 4 5 6}); N=${#GPUS[@]}
ts() { date -u +%FT%TZ; }

pgrep -f '[d]istill_qwen4_35b_traces.py' >/dev/null && { echo "a distillation process is already running"; exit 3; }
for g in "${GPUS[@]}"; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" | tr -d ' ')
  (( used < 1000 )) || { echo "GPU $g is busy (${used} MiB used)"; exit 3; }
done
[[ -f "$SNAP/config.json" && -f "$SNAP/encoding_qwen4.py" ]] || { echo "BF16 snapshot incomplete at $SNAP"; exit 3; }
[[ -f "$SCRIPT" && -x scripts/as_grader.sh ]] || { echo "scripts missing in main"; exit 3; }
[[ -f /dev/shm/data/v3_bugopt/rlvr_pool.jsonl && -d /dev/shm/data/eval_cache ]] || { echo "pool inputs missing"; exit 3; }
if [[ -d "$OUT" ]] && ls "$OUT"/shard*.jsonl >/dev/null 2>&1; then echo "$OUT already holds shard files; refusing to overwrite"; exit 3; fi
mkdir -p "$OUT" "$L"; chown grader:grader "$OUT"

COMMON=(--model "$SNAP" --code-pool /dev/shm/data/v3_bugopt/rlvr_pool.jsonl --eval-cache /dev/shm/data/eval_cache
        --n-code 1800 --n-bugfix 1100 --n-math 1000 --n-agent 700 --k-think 3 --direct-frac 0.35
        --max-think-tokens 8192 --max-direct-tokens 2048 --min-think-chars 400 --seed 42
        --temperature 1.0 --top-p 0.95 --top-k 20 --batch-size 128
        --gpu-memory-utilization 0.92 --max-num-seqs 512 --max-model-len 12288 --engram-disk-offload --num-shards "$N")

# Provenance manifest (written before the shards start; finish_self_distill.sh adds the counts).
/opt/vllm/bin/python - "$SNAP" "$SCRIPT" "$N" "${GPUS[*]}" "${COMMON[*]}" > "$OUT/manifest.json" <<'EOF'
import json, subprocess, sys, time
snap, script, n, gpus, common = sys.argv[1:6]
def sh(*a): return subprocess.run(a, capture_output=True, text=True).stdout.strip()
cfg = json.load(open(f"{snap}/config.json"))
json.dump({
  "stage": "self_distill", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
  "teacher": "stock Qwen4-35B-A3B (self-distillation, no external model)",
  "model_snapshot": snap, "model_snapshot_sha": snap.rsplit("/", 1)[-1],
  "model_dtype": cfg.get("dtype") or cfg.get("torch_dtype"), "architectures": cfg.get("architectures"),
  "script": script, "script_blob_sha": sh("git", "hash-object", script), "main_head": sh("git", "rev-parse", "HEAD"),
  "num_shards": int(n), "gpus": gpus.split(), "common_args": common.split(),
  "per_shard_args": "--shard-index i --out /dev/shm/data/self_distill/shard{i}.jsonl",
  "sandbox": "scripts/as_grader.sh (grader uid, LOOPED_SANDBOX_LIMITS=1, HF_HUB_OFFLINE=1)",
  "vllm": sh("/opt/vllm/bin/python", "-c", "import vllm; print(vllm.__version__)"),
  "torch": sh("/opt/vllm/bin/python", "-c", "import torch; print(torch.__version__)"),
  "pool_recipe": {"n_code": 1800, "n_bugfix": 1100, "n_math": 1000, "n_agent": 700, "scrub": "eval_cache", "source": "scripts/runpod_qwen4_35b_smart.py argparse defaults (the recipe recorded in the vendored code)"},
}, sys.stdout, indent=1)
EOF
echo "[$(ts)] manifest: $OUT/manifest.json (main HEAD $(git rev-parse --short HEAD), script blob $(git hash-object $SCRIPT | cut -c1-12))"

for ((i = 0; i < N; i++)); do
  g=${GPUS[$i]}
  CUDA_VISIBLE_DEVICES=$g HF_HOME=/dev/shm/hf setsid nohup scripts/as_grader.sh /opt/vllm/bin/python -u "$SCRIPT" \
    "${COMMON[@]}" --shard-index "$i" --out "$OUT/shard$i.jsonl" > "$L/self_distill_shard$i.log" 2>&1 < /dev/null &
  echo "[$(ts)] shard $i -> GPU $g, log $L/self_distill_shard$i.log"
  sleep 15   # stagger engine start-up
done
sleep 30
echo "[$(ts)] $(pgrep -fc '[d]istill_qwen4_35b_traces.py') distillation process(es) alive"
P=$(pgrep -f '^/opt/vllm/bin/python -u third_party/loopedqwen/scripts/distill_qwen4_35b_traces.py' | head -n 1)
echo "shard python pid ${P:-none}: user $(ps -o user= -p "${P:-1}"); $(grep 'Max processes' /proc/"${P:-1}"/limits 2>/dev/null | tr -s ' ')"
echo "HF_TOKEN / OPENROUTER_API_KEY in its environment: $(tr '\0' '\n' < /proc/"${P:-1}"/environ 2>/dev/null | grep -c -E '^(HF_TOKEN|OPENROUTER_API_KEY)=') occurrence(s)"
for ((i = 0; i < N; i++)); do echo "-- shard $i: $(grep -E 'Shard [0-9]+/|Traceback|Error' "$L/self_distill_shard$i.log" | head -n 2 | cut -c1-160 | tr '\n' ' ')"; done
