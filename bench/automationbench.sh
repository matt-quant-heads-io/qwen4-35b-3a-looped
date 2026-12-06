#!/usr/bin/env bash
# AutomationBench (public Zapier set: 6 domains x 100 tasks) for ONE arm.
#
# The upstream harness (UpstageShareSpace/AutomationBench, clone at ${AB_HARNESS}, `auto-bench` CLI) drives
# an OpenAI-compatible chat-completions endpoint with function-calling tools and scores every task by its
# assertions over a simulated tool world that runs in-process (no containers needed).  This script
#   1. serves one arm with the vLLM OpenAI server on one GPU (engine settings = bench/common.py),
#   2. waits for the server, smoke-tests tool calling + reasoning parsing through the OpenAI API,
#   3. runs `auto-bench` against it (export JSON = the harness's own result file),
#   4. writes <out>/automationbench_<tag>.summary.json in the shape of the other bench/ summaries,
#   5. stops the server and verifies the GPU memory is released.
#
#   bench/automationbench.sh --arm "stock|stock|1|none"      --gpu 4 --port 8001 --out /dev/shm/bench/stock/automationbench
#   bench/automationbench.sh --arm "loop_t2|looped|2|$CKPT"   --gpu 5 --port 8002 --out /dev/shm/bench/loop_t2/automationbench
#   bench/automationbench.sh --arm "loop_t3|looped|3|$CKPT"   --gpu 6 --port 8003 --out /dev/shm/bench/loop_t3/automationbench
#   bench/automationbench.sh --arm "control_t1|control|1|$CTRL" --gpu 7 --port 8004 --out /dev/shm/bench/control_t1/automationbench
#   bench/automationbench.sh --summary-only --arm "..." --out <dir>       # rebuild the summary from an existing export
#   a 5th arm field |key=value,... (bench/common.py parse_arm_options): cd_omega=<w>,cd_ref=<first|prev> serves a looped arm with
#   inference-time LoopCD-Hidden; ple=off / qsa_budget=dense|<N> serve the Rapid-MLX ablation switches (VLLM_QWEN4_ABLATE_PLE,
#   hf_overrides text_config.indexer_budget + VLLM_QWEN4_QSA_BUDGET, verified in the serve log below)
#
# Protocol, identical for every arm (never change it between arms): toolset `api`, reasoning_effort xhigh
# (passed by the harness on every request; the Qwen4 chat template honours it), step cap 50, 24 concurrent
# tasks, sampling = the model's generation_config.json (temperature 1.0 / top_p 0.95 / top_k 20 = the model
# card's thinking-mode settings; the harness sends no sampling overrides), 65,536-token context, no per-turn
# max_tokens (harness default).  This is the PUBLIC set, not the AutomationBench-AA private variant on the
# published chart -- label it as such.
#
# In-world LLM tools: the harness's simulated ChatGPT tool and its Salesforce SOQL/SOSL fallbacks call the real
# OpenAI API (the upstream README assumes `export OPENAI_API_KEY=sk-...`). scripts/openai_env.sh reads that key
# from the repo .env into this process only; the agent client authenticates to the local vLLM server with a
# placeholder (AB_MODEL_API_KEY), so the real key is never sent to the model under test, never printed and never
# on argv. A run with a placeholder in OPENAI_API_KEY instead shows 401s in `in_world_openai_key_errors`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920}"
FP8_MODEL="${FP8_MODEL:-/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c}"   # bench/common.py FP8_MODEL
AB_HARNESS="${AB_HARNESS:-/tmp/AutomationBench}"
VLLM_SERVE="${VLLM_SERVE:-/opt/vllm/bin/vllm-serve}"
PY="${PY:-/opt/vllm/bin/python}"
UV="${UV:-/usr/local/bin/uv}"
export HF_HOME="${HF_HOME:-/dev/shm/hf}" HF_HUB_OFFLINE=1
export UV_CACHE_DIR="${UV_CACHE_DIR:-/dev/shm/uv_cache}" UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/opt/uv_python}"

ARM="" OUT="" GPU="" PORT="" LIMIT=0 CONC=24 STEPS=50 EFFORT=xhigh READY_TIMEOUT=2400 SUMMARY_ONLY=0
usage() { sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
die() { echo "[automationbench] ERROR: $*" >&2; exit 1; }
log() { echo "[automationbench] $(date -u +%H:%M:%S) $*"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm) ARM="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --max-concurrent) CONC="$2"; shift 2 ;;
    --max-steps) STEPS="$2"; shift 2 ;;
    --effort) EFFORT="$2"; shift 2 ;;
    --ready-timeout) READY_TIMEOUT="$2"; shift 2 ;;
    --summary-only) SUMMARY_ONLY=1; shift ;;
    -h|--help) usage ;;
    *) die "unknown argument: $1" ;;
  esac
done
[[ -n "${ARM}" && -n "${OUT}" ]] || usage

# ---- arm spec: tag|mode|passes|ckpt (same grammar and checks as bench/common.py ArmSpec.parse) ----
IFS='|' read -r TAG MODE PASSES CKPT CD <<< "${ARM}"
[[ -n "${TAG}" && -n "${MODE}" && -n "${PASSES}" && -n "${CKPT}" ]] || die "arm spec must be tag|mode|passes|ckpt[|key=value,...], got '${ARM}'"
[[ "${TAG}" =~ ^[A-Za-z0-9_.-]+$ ]] || die "arm tag must be [A-Za-z0-9_.-]+: '${TAG}'"
[[ "${PASSES}" =~ ^[0-9]+$ ]] || die "passes must be an integer: '${PASSES}'"
case "${MODE}" in
  stock)   [[ "${PASSES}" == 1 && "${CKPT,,}" == none ]] || die "stock arm must be passes=1 ckpt=none: '${ARM}'" ;;
  looped)  [[ "${PASSES}" -ge 2 && "${PASSES}" -le 8 ]] || die "looped arm needs 2 <= passes <= 8 (with passes=1 the plugin loads no adapter and serves stock): '${ARM}'"
           [[ -f "${CKPT}" ]] || die "adapter checkpoint not found: ${CKPT}" ;;
  control) [[ "${PASSES}" == 1 ]] || die "control arm runs the single-pass topology (passes=1): '${ARM}'"
           [[ -f "${CKPT}" ]] || die "adapter checkpoint not found: ${CKPT}" ;;
  *) die "unknown arm mode '${MODE}' (stock|looped|control)" ;;
esac
# optional 5th field: comma-separated key=value options (bench/common.py parse_arm_options: same rules) --
#   cd_omega=<w>,cd_ref=<first|prev>  inference-time LoopCD-Hidden on a looped arm (both keys, omega > 0; omit for off)
#   ple=off                           Rapid-MLX ablation: the PLE n-gram layer's contribution knocked out at inference
#   qsa_budget=dense|<N>              Rapid-MLX ablation: QSA indexer budget (dense = the engine's context length; N a multiple of 4)
#   base=fp8                          FP8 serving pass: the arm is served from the official FP8 checkpoint (omit for the BF16 snapshot)
CD_OMEGA=0.0 CD_REF="" PLE=on QSA_BUDGET="" BASE=bf16 SEEN_OPTS=""
if [[ -n "${CD}" ]]; then
  IFS=',' read -ra OPTS <<< "${CD}"
  for kv in "${OPTS[@]}"; do
    key="${kv%%=*}"
    [[ "${kv}" == *=* && -n "${key}" ]] || die "arm options must be key=value pairs: '${kv}' in '${ARM}'"
    [[ " ${SEEN_OPTS} " != *" ${key} "* ]] || die "arm options repeat '${key}': '${CD}'"
    SEEN_OPTS+=" ${key}"
    case "${kv}" in
      cd_omega=*) CD_OMEGA="${kv#*=}"; [[ "${CD_OMEGA}" =~ ^[0-9]*\.?[0-9]+$ ]] || die "cd_omega must be a number: '${kv}'" ;;
      cd_ref=first|cd_ref=prev) CD_REF="${kv#*=}" ;;
      cd_ref=*) die "cd_ref must be first or prev: '${kv}'" ;;
      ple=off) PLE=off ;;
      ple=*) die "ple accepts only 'off' (omit the key for the stock PLE layer): '${kv}'" ;;
      qsa_budget=dense) QSA_BUDGET=dense ;;
      qsa_budget=*) QSA_BUDGET="${kv#*=}"
                    [[ "${QSA_BUDGET}" =~ ^[0-9]+$ ]] && (( QSA_BUDGET > 0 && QSA_BUDGET % 4 == 0 )) || die "qsa_budget must be dense or a positive multiple of 4: '${kv}'" ;;
      base=fp8) BASE=fp8 ;;
      base=*) die "base accepts only 'fp8' (omit the key for the BF16 snapshot): '${kv}'" ;;
      kv=*) die "kv=fp8 (FP8 KV cache) is not served by this script: '${kv}'" ;;
      *) die "unknown arm option '${kv}' (cd_omega=<w>,cd_ref=<first|prev>, ple=off, qsa_budget=dense|<N>, base=fp8; kv=fp8 is not served here)" ;;
    esac
  done
  if [[ " ${SEEN_OPTS} " == *" cd_omega "* || " ${SEEN_OPTS} " == *" cd_ref "* ]]; then
    [[ " ${SEEN_OPTS} " == *" cd_omega "* && -n "${CD_REF}" ]] || die "LoopCD needs both cd_omega and cd_ref (or neither): '${CD}'"
    [[ "${MODE}" == looped ]] || die "LoopCD needs a looped arm: '${ARM}'"
    awk -v w="${CD_OMEGA}" 'BEGIN{exit !(w+0 > 0)}' || die "cd_omega must be > 0 (omit the keys for LoopCD off): '${ARM}'"
  fi
fi
if [[ "${BASE}" == fp8 ]]; then MODEL="${FP8_MODEL}"; fi   # the FP8 serving pass: the arm names its base (bench/common.py BASES)
[[ -f "${MODEL}/config.json" ]] || die "model directory has no config.json: ${MODEL}"
[[ "${EFFORT}" =~ ^(low|high|xhigh)$ ]] || die "effort must be low|high|xhigh (the Qwen4 encoder's reasoning efforts; anything else is rejected per request or disables thinking)"

mkdir -p "${OUT}"
EXPORT="${OUT}/automationbench_${TAG}.json"
SUMMARY="${OUT}/automationbench_${TAG}.summary.json"
SERVE_LOG="${OUT}/serve_${TAG}.log"
AB_LOG="${OUT}/auto-bench_${TAG}.log"
RUN_META="${OUT}/automationbench_${TAG}.run.json"   # the run's own parameters, read back by write_summary

# ---- summary: the harness export -> bench/-style summary.json (stdlib only, runs in isolated mode) ----
write_summary() {
  [[ -f "${EXPORT}" ]] || die "no export JSON at ${EXPORT}"
  local harness_rev; harness_rev="$(git -C "${AB_HARNESS}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  "${PY}" -I - "${EXPORT}" "${SUMMARY}" "${TAG}" "${MODE}" "${PASSES}" "${CKPT}" "${CONC}" "${harness_rev}" "${RUN_META}" "${LIMIT}" "${AB_ALLOW_INCOMPLETE:-0}" <<'PY'
import json, os, sys
export, out, tag, mode, passes, ckpt, conc, harness_rev, run_meta_path, limit, allow_incomplete = sys.argv[1:12]
data = json.load(open(export))
tasks = data["tasks"]
meta = data.get("meta", {})
summ = data.get("summary", {})
n = len(tasks)
run_meta = json.load(open(run_meta_path)) if os.path.isfile(run_meta_path) else {}
cd_omega = float(run_meta.get("cd_omega", 0.0) or 0.0)          # LoopCD-Hidden weight the server ran with (0.0 = off)
cd_ref = (run_meta.get("cd_ref") or None) if cd_omega > 0.0 else None
# A run whose model side failed still exports with rc=0 (such tasks show no assistant message at all, score 0),
# so refuse to summarise an incomplete or failure-ridden export instead of publishing it as a result.  The harness
# also logs output_tokens 0 for a task whose single call was cut by the length cap inside its reasoning (no content,
# no tool call: the PLE-knockout arms do this on 90-110 tasks); that is the model's own failure, not the server's,
# so the guard counts tasks without ANY model output and both counts are recorded.
zero_out = sum(1 for t in tasks if int(t.get("output_tokens", 0) or 0) == 0)


def model_output(t):
    """True when the model produced anything for the task: content, reasoning or a tool call."""
    for m in t.get("messages") or []:
        if isinstance(m, dict) and m.get("role") == "assistant" and (m.get("content") or m.get("reasoning_content") or m.get("tool_calls")):
            return True
    return False


no_output = sum(1 for t in tasks if not model_output(t))
# In-world OpenAI usage: api_fetch calls the agent made to api.openai.com (the harness's ChatGPT tool) and tool results
# carrying an OpenAI authentication error. A run with a placeholder key shows 401s here; one with the real key must show 0.
import re
ERR = re.compile(r"Incorrect API key|Error code: 401|invalid_api_key|OPENAI_API_KEY environment variable")
openai_calls = key_errors = 0
for t in tasks:
    for m in t.get("messages") or []:
        if not isinstance(m, dict):
            continue
        for tc in m.get("tool_calls") or []:
            if isinstance(tc, str):
                try:
                    tc = json.loads(tc)
                except Exception:
                    tc = {}
            args = (tc.get("arguments") if isinstance(tc, dict) else "") or ""
            if isinstance(args, dict):
                args = json.dumps(args)
            if "api.openai.com" in str(args):
                openai_calls += 1
        if m.get("role") == "tool" and ERR.search(str(m.get("content", ""))):
            key_errors += 1
in_world = run_meta.get("in_world_openai", "placeholder key (OPENAI_API_KEY=dummy): in-world ChatGPT calls fail with 401")
want = int(run_meta.get("limit", limit) or 0) or 600          # the public set: 6 domains x 100 tasks
problems = []
if n != want: problems.append(f"{n} tasks exported, expected {want}")
if int(summ.get("total_tasks", n) or n) != n: problems.append("summary.total_tasks != len(tasks)")
if no_output > max(1, n // 33): problems.append(f"{no_output} tasks got no model output at all (model-side failures)")
if key_errors and in_world.startswith("real"): problems.append(f"{key_errors} in-world OpenAI key errors although the real key was configured")
if problems and allow_incomplete != "1":
    sys.exit("[automationbench] REFUSING to write a summary: " + "; ".join(problems) + " (AB_ALLOW_INCOMPLETE=1 overrides)")
passed = sum(1 for t in tasks if t.get("passed"))
public_domains = ("sales", "marketing", "operations", "support", "finance", "hr")
by_domain = {}
for t in tasks:
    name = str(t.get("name", ""))
    dom = name.split(".", 1)[0] if "." in name else "other"
    if dom not in public_domains:
        dom = "other"
    d = by_domain.setdefault(dom, {"n": 0, "passed": 0})
    d["n"] += 1
    d["passed"] += 1 if t.get("passed") else 0
for d in by_domain.values():
    d["acc_pct"] = round(100.0 * d["passed"] / max(1, d["n"]), 2)
out_tokens = [int(t.get("output_tokens", 0) or 0) for t in tasks]
steps = [int(t.get("steps", 0) or 0) for t in tasks]
summary = {
    "suite": "automationbench_public",
    "arm": tag, "mode": mode, "passes": int(passes), "ckpt": ckpt, "cd_omega": cd_omega, "cd_ref": cd_ref,
    "ple": run_meta.get("ple", "on"), "qsa_budget": run_meta.get("qsa_budget"), "max_model_len": run_meta.get("max_model_len"),
    "base": run_meta.get("base", "bf16"), "model": run_meta.get("model"),
    "n": n, "passed": passed,
    "acc_pct": round(100.0 * passed / max(1, n), 2),
    "avg_score_pct": round(100.0 * sum(float(t.get("score", 0.0) or 0.0) for t in tasks) / max(1, n), 2),
    "by_domain": dict(sorted(by_domain.items())),
    "aborted": len(summ.get("aborted_tasks", []) or []),
    "tasks_with_errors": int(summ.get("tasks_with_errors", 0) or 0),
    "tasks_with_empty_responses": int(summ.get("tasks_with_empty_responses", 0) or 0),
    "tasks_with_zero_output": zero_out,              # the harness's count: output_tokens == 0 (includes a first call cut by the length cap inside its reasoning)
    "tasks_without_model_output": no_output,         # no assistant content, reasoning or tool call at all (model-side failures)
    "mean_tokens": round(sum(out_tokens) / max(1, n), 1),
    "total_output_tokens": sum(out_tokens),
    "mean_steps": round(sum(steps) / max(1, n), 2),
    "hit_step_cap": sum(1 for s in steps if s >= int(meta.get("max_steps", 50) or 50)),
    "total_tool_calls": sum(int(t.get("num_tool_calls", 0) or 0) for t in tasks),   # per task: the heal pass does not refresh the aggregate
    "in_world_openai": in_world,
    "in_world_openai_calls": openai_calls,
    "in_world_openai_key_errors": key_errors,
    "reasoning_effort": meta.get("reasoning_effort"),
    "max_steps": meta.get("max_steps"),
    "toolset": meta.get("toolset"),
    "max_concurrent": int(run_meta.get("max_concurrent", conc)),
    "domains": meta.get("domains"),
    "duration_seconds": meta.get("duration_seconds"),
    "harness": f"UpstageShareSpace/AutomationBench @ {harness_rev} (benchmark_version {meta.get('benchmark_version')})",
    "protocol": ("public Zapier set, 6 domains x 100 tasks, simulated in-process tool world, OpenAI chat-completions "
                 "API with function calling; sampling = model generation_config (temp 1.0 / top_p 0.95 / top_k 20); "
                 "NOT comparable with the AutomationBench-AA private variant on the published chart; the in-world "
                 "ChatGPT / Salesforce-LLM tools are described by the in_world_openai field"),
    "export": export,
}
json.dump(summary, open(out, "w"), indent=1)
print(f"[automationbench] {tag}: {passed}/{n} = {summary['acc_pct']}% (aborted {summary['aborted']}, "
      f"errors {summary['tasks_with_errors']}, mean {summary['mean_tokens']} output tok/task, "
      f"mean {summary['mean_steps']} steps, zero-output {zero_out}, no model output {no_output})", flush=True)
PY
}

if [[ "${SUMMARY_ONLY}" == 1 ]]; then write_summary; exit 0; fi

[[ -n "${GPU}" && -n "${PORT}" ]] || die "--gpu and --port are required (unless --summary-only)"
[[ "${GPU}" =~ ^[0-9]+$ && "${PORT}" =~ ^[0-9]+$ ]] || die "--gpu and --port must be integers"
[[ -d "${MODEL}" ]] || die "model dir not found: ${MODEL}"
[[ -x "${VLLM_SERVE}" && -x "${PY}" && -x "${UV}" ]] || die "missing ${VLLM_SERVE} / ${PY} / ${UV}"
[[ -d "${AB_HARNESS}/.venv" ]] || die "${AB_HARNESS}/.venv missing -- run: cd ${AB_HARNESS} && uv sync"
[[ -f "${HF_HOME}/hub/version.txt" || -d "${HF_HOME}/hub" ]] || die "HF_HOME=${HF_HOME} has no hub/ (export HF_HOME=/dev/shm/hf)"

# ---- in-world OpenAI key: the harness's ChatGPT tool and Salesforce LLM fallbacks call api.openai.com for real ----
. "${ROOT}/scripts/openai_env.sh"      # exports only OPENAI_API_KEY from the repo .env (never printed, never on argv)
[[ -n "${OPENAI_API_KEY:-}" ]] || die "OPENAI_API_KEY is not set: put it in ${ROOT}/.env (scripts/openai_env.sh reads only that line); the harness's in-world tools need it"
IN_WORLD_OPENAI="real OPENAI_API_KEY from .env for the in-world ChatGPT / Salesforce-LLM tools (upstream default); agent client uses a placeholder via --api-key-var AB_MODEL_API_KEY"

# ---- pre-flight: the GPU must be idle (orphan EngineCore processes keep memory) and the port free ----
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU}" | tr -d ' '; }
used="$(gpu_used_mib || true)"
[[ "${used}" =~ ^[0-9]+$ ]] || die "could not read GPU ${GPU} memory via nvidia-smi"
[[ "${used}" -lt 2048 ]] || die "GPU ${GPU} already has ${used} MiB in use (another job or an orphan EngineCore) -- refusing"
"${PY}" -I -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1", int(sys.argv[1]))); s.close()' "${PORT}" 2>/dev/null \
  || die "port ${PORT} is busy"

# ---- server: same engine settings as bench/common.py build_engine(), one topology per server ----
ple_host=true   # the PLE n-gram table is offloaded for every base, the FP8 checkpoint's FP8 table included (bench/common.py _ple_host_for)
# Never inherit topology settings from the caller's environment (bench/common.py clears them the same way):
# a stale VLLM_LOOPED_CONTROL_T1=1 would silently turn a looped arm into the control topology.
for v in $(env | sed -n 's/^\(VLLM_LOOPED_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "${v}"; done
SERVE_ENV=(CUDA_VISIBLE_DEVICES="${GPU}" HF_HOME="${HF_HOME}" HF_HUB_OFFLINE=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 VLLM_WORKER_MULTIPROC_METHOD=spawn)
# --tokenizer-mode qwen4 for EVERY arm: vLLM auto-selects the native Qwen4 chat renderer only when the resolved
# architecture is the stock class name (config/model.py); with the looped --hf-overrides below it would fall
# back to the HF renderer, which has no chat template for this checkpoint (400 on every request), and even a
# template would render prompts differently from stock. Explicit = identical rendering for all arms.
MAX_MODEL_LEN=65536
SERVE_ARGS=("${MODEL}" --served-model-name "${TAG}" --host 127.0.0.1 --port "${PORT}" --trust-remote-code --seed 0 --tokenizer-mode qwen4
  --max-model-len "${MAX_MODEL_LEN}" --max-num-seqs 32 --gpu-memory-utilization 0.90 --disable-prefix-caching --disable-flashinfer-autotune
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
  --additional-config '{"gdn_prefill_backend":"triton"}'
  --attention-config '{"indexer_kv_dtype":"fp8"}'
  --engram-config "{\"cpu_offload\":${ple_host},\"disk_offload\":${ple_host},\"dp_shared_memory\":false}"
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --disable-log-requests)
HF_OVR=""
if [[ "${MODE}" != stock ]]; then
  # the vendored plugin (entry point vllm.general_plugins -> vllm_looped_qwen38:register) registers the class
  # LoopCD-Hidden omega / reference pass as the arm spec asks (0.0 = off: plain T-pass refinement, what was trained)
  SERVE_ENV+=(VLLM_LOOPED_CKPT="${CKPT}" VLLM_LOOPED_NO_AUTO_DOWNLOAD=1 VLLM_LOOPED_CD_OMEGA="${CD_OMEGA}")
  if [[ -n "${CD_REF}" ]]; then SERVE_ENV+=(VLLM_LOOPED_CD_REF="${CD_REF}"); fi
  if [[ "${MODE}" == control ]]; then
    SERVE_ENV+=(VLLM_LOOPED_CONTROL_T1=1 VLLM_LOOPED_NUM_PASSES=1)
  else
    SERVE_ENV+=(VLLM_LOOPED_NUM_PASSES="${PASSES}")
  fi
  HF_OVR='"architectures":["LoopedQwen4MoeForCausalLM"]'
fi
# Rapid-MLX ablation switches (bench/common.py build_engine does the same for the offline suites): the PLE knock-out is an
# env var read by the vendored plugin in every engine process; the QSA budget goes through vLLM's nested hf_overrides and the
# env var makes the plugin verify it when the indexers are built (and log it; checked below).
QSA_N=""
if [[ "${PLE}" == off ]]; then SERVE_ENV+=(VLLM_QWEN4_ABLATE_PLE=1); fi
if [[ -n "${QSA_BUDGET}" ]]; then
  QSA_N="${QSA_BUDGET}"; [[ "${QSA_BUDGET}" == dense ]] && QSA_N=$(( (MAX_MODEL_LEN + 3) / 4 * 4 ))
  SERVE_ENV+=(VLLM_QWEN4_QSA_BUDGET="${QSA_N}")
  HF_OVR+="${HF_OVR:+,}\"text_config\":{\"indexer_budget\":${QSA_N}}"
fi
if [[ -n "${HF_OVR}" ]]; then SERVE_ARGS+=(--hf-overrides "{${HF_OVR}}"); fi

SERVER_PID=""
AB_PID=""
proc_tree() { local p="$1"; echo "${p}"; local c; for c in $(pgrep -P "${p}" 2>/dev/null); do proc_tree "${c}"; done; }
cleanup() {  # cleanup EXIT|INT|TERM
  local rc=$? why="${1:-EXIT}"
  trap - EXIT INT TERM
  case "${why}" in INT) rc=130 ;; TERM) rc=143 ;; esac
  if [[ -n "${AB_PID}" ]] && kill -0 "${AB_PID}" 2>/dev/null; then
    log "stopping auto-bench pid ${AB_PID}"
    # shellcheck disable=SC2046
    kill -TERM $(proc_tree "${AB_PID}") 2>/dev/null || true
  fi
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    local tree; tree="$(proc_tree "${SERVER_PID}" | tr '\n' ' ')"
    log "stopping server pid ${SERVER_PID} (tree: ${tree})"
    # shellcheck disable=SC2086
    kill -TERM ${tree} 2>/dev/null || true
    local i alive p
    for i in $(seq 1 45); do
      alive=0; for p in ${tree}; do kill -0 "${p}" 2>/dev/null && alive=1; done
      [[ "${alive}" == 0 ]] && break
      sleep 2
    done
    for p in ${tree}; do kill -KILL "${p}" 2>/dev/null || true; done
  fi
  local u="" j
  for j in $(seq 1 30); do u="$(gpu_used_mib || echo 99999)"; [[ "${u}" -lt 2048 ]] && break; sleep 4; done
  if [[ "${u}" -lt 2048 ]]; then log "GPU ${GPU} released (${u} MiB used)"; else log "WARNING: GPU ${GPU} still has ${u} MiB in use -- check for orphan EngineCore processes"; fi
  exit "${rc}"
}
trap 'cleanup EXIT' EXIT
trap 'cleanup INT' INT
trap 'cleanup TERM' TERM

log "arm ${TAG} (${MODE}, passes=${PASSES}, ckpt=${CKPT}, loopcd omega=${CD_OMEGA}${CD_REF:+ ref=${CD_REF}}) on GPU ${GPU}, port ${PORT}; serve log ${SERVE_LOG}"
env "${SERVE_ENV[@]}" "${VLLM_SERVE}" "${SERVE_ARGS[@]}" > "${SERVE_LOG}" 2>&1 < /dev/null &
SERVER_PID=$!

deadline=$(( SECONDS + READY_TIMEOUT ))
until curl -sf "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "\"${TAG}\""; do
  kill -0 "${SERVER_PID}" 2>/dev/null || { tail -n 40 "${SERVE_LOG}" >&2; die "server exited during startup (see ${SERVE_LOG})"; }
  (( SECONDS < deadline )) || die "server not ready after ${READY_TIMEOUT}s (see ${SERVE_LOG})"
  sleep 10
done
log "server ready ($(grep -c 'engine ready\|Application startup complete' "${SERVE_LOG}" || true) startup markers)"
# The engine-config line of the serve log must show the native renderer. Adapter arms must have resolved
# to the plugin's class and the plugin must have logged the adapter load for this arm's checkpoint and
# topology -- "Loaded <cls> adapters from <ckpt> (T=<passes>, control_t1=<bool>, ..." (logged through the
# vllm logger namespace during load_weights, so it precedes readiness); the only no-adapter path logs
# "adapters remain zero-initialized" instead.
grep -q "tokenizer_mode=qwen4" "${SERVE_LOG}" || die "server is not using the native Qwen4 chat renderer (no tokenizer_mode=qwen4 in ${SERVE_LOG})"
if [[ "${MODE}" != stock ]]; then
  ct=False; [[ "${MODE}" == control ]] && ct=True
  grep -q "Resolved architecture: LoopedQwen4MoeForCausalLM" "${SERVE_LOG}" || die "adapter arm but the architecture did not resolve to LoopedQwen4MoeForCausalLM (see ${SERVE_LOG})"
  grep -q "adapters remain zero-initialized" "${SERVE_LOG}" && die "the plugin served zero-initialised adapters (see ${SERVE_LOG})"
  cd3="$(LC_ALL=C printf '%.3f' "${CD_OMEGA}")"
  grep -q "Loaded [A-Za-z0-9_]* adapters from [^ ]*${CKPT##*/} (T=${PASSES}, control_t1=${ct},.*cd_omega=${cd3})" "${SERVE_LOG}" \
    || die "the plugin did not report loading ${CKPT##*/} with T=${PASSES}, control_t1=${ct}, cd_omega=${cd3} (see ${SERVE_LOG})"
else
  grep -q "Resolved architecture: Qwen4MoeForConditionalGeneration" "${SERVE_LOG}" || die "stock arm did not resolve to Qwen4MoeForConditionalGeneration (see ${SERVE_LOG})"
  grep -q "Loaded Looped" "${SERVE_LOG}" && die "stock arm but the serve log reports loaded loop adapters (see ${SERVE_LOG})"
fi
# Ablation switches: the plugin's qwen4_ablation module logs what it installed from every engine process; the engine core /
# worker lines are the evidence that the served model ran with the switch (and that an arm without the switch did not).
if [[ "${PLE}" == off ]]; then
  grep -q "qwen4_ablation\] PLE n-gram contribution ablated" "${SERVE_LOG}" || die "ple=off but no engine process logged the PLE knock-out (see ${SERVE_LOG})"
else
  grep -q "qwen4_ablation\] PLE n-gram contribution ablated" "${SERVE_LOG}" && die "the PLE knock-out is active although the arm did not ask for it (see ${SERVE_LOG})"
fi
if [[ -n "${QSA_N}" ]]; then
  grep -q "qwen4_ablation\] QSA indexer budget ${QSA_N} tokens in effect" "${SERVE_LOG}" || die "qsa_budget=${QSA_BUDGET} but the indexers did not report budget ${QSA_N} (see ${SERVE_LOG})"
else
  grep -q "qwen4_ablation\] QSA indexer budget" "${SERVE_LOG}" && die "a QSA budget override is active although the arm did not ask for it (see ${SERVE_LOG})"
fi
# base evidence: vLLM's engine-init line names the quantization it resolved from the checkpoint's config (fp8 for the FP8
# checkpoint, None for the BF16 snapshot) and the served model path
if [[ "${BASE}" == fp8 ]]; then
  grep -q "quantization=fp8" "${SERVE_LOG}" || die "base=fp8 but the engine did not report quantization=fp8 (see ${SERVE_LOG})"
  grep -q "model='${MODEL}'" "${SERVE_LOG}" || die "base=fp8 but the engine did not report model='${MODEL}' (see ${SERVE_LOG})"
else
  grep -q "quantization=fp8" "${SERVE_LOG}" && die "the engine reports quantization=fp8 although the arm serves the BF16 snapshot (see ${SERVE_LOG})"
fi

# ---- smoke: one request with a tool definition must come back with parsed tool_calls and a reasoning field ----
"${PY}" -I - "${PORT}" "${TAG}" "${EFFORT}" <<'PY'
import json, sys, urllib.error, urllib.request
port, tag, effort = sys.argv[1], sys.argv[2], sys.argv[3]
url = f"http://127.0.0.1:{port}/v1/chat/completions"
body = {
    "model": tag,
    "messages": [{"role": "user", "content": "What is the weather in Paris right now? Call the get_weather tool to find out."}],
    "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
    "reasoning_effort": effort,
    "max_tokens": 16384,
}
ok_tool = ok_reason = False
for attempt in range(3):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            resp = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"[smoke] FAILED: HTTP {e.code} from the server: {e.read().decode(errors='replace')[:800]}")
    choice = resp["choices"][0]
    msg = choice["message"]
    calls = msg.get("tool_calls") or []
    reasoning = msg.get("reasoning") if msg.get("reasoning") is not None else msg.get("reasoning_content")
    ok_reason = ok_reason or bool(reasoning)
    print(f"[smoke] attempt {attempt + 1}: finish={choice.get('finish_reason')} tool_calls={len(calls)} "
          f"reasoning_chars={len(reasoning or '')} content_chars={len(msg.get('content') or '')} "
          f"completion_tokens={resp.get('usage', {}).get('completion_tokens')}", flush=True)
    if calls:
        fn = calls[0]["function"]
        args = json.loads(fn["arguments"])
        if fn["name"] == "get_weather" and isinstance(args, dict) and "city" in args:
            ok_tool = True
            break
if not ok_tool:
    sys.exit("[smoke] FAILED: no parsed get_weather tool call in 3 attempts -- tool parser / template problem")
if not ok_reason:
    sys.exit("[smoke] FAILED: no `reasoning` field on any response -- reasoning parser / effort not applied")
print("[smoke] OK: parsed tool call + reasoning field present", flush=True)
PY

# ---- benchmark ----
AB_ARGS=(--model "${TAG}" --base-url "http://127.0.0.1:${PORT}/v1" --api chat_completions --toolset api
  --reasoning-effort "${EFFORT}" --max-concurrent "${CONC}" --max-steps "${STEPS}" --export-json "${EXPORT}")
if [[ "${LIMIT}" -gt 0 ]]; then AB_ARGS+=(--num-examples "${LIMIT}"); fi
log "running auto-bench (${LIMIT:-0} = all tasks when 0) -> ${EXPORT}; log ${AB_LOG}"
printf '{"limit": %d, "max_concurrent": %d, "max_steps": %d, "reasoning_effort": "%s", "started_utc": "%s", "in_world_openai": "%s", "cd_omega": %s, "cd_ref": "%s", "ple": "%s", "qsa_budget": %s, "max_model_len": %d, "base": "%s", "model": "%s"}\n' \
  "${LIMIT}" "${CONC}" "${STEPS}" "${EFFORT}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${IN_WORLD_OPENAI}" "${CD_OMEGA}" "${CD_REF:-none}" "${PLE}" "${QSA_N:-null}" "${MAX_MODEL_LEN}" "${BASE}" "${MODEL}" > "${RUN_META}"
(
  cd "${AB_HARNESS}"
  # OPENAI_API_KEY (real, from scripts/openai_env.sh) stays in the environment for the in-world tools; the agent
  # client reads its placeholder from AB_MODEL_API_KEY, so the real key is never sent to the local vLLM server.
  AB_MODEL_API_KEY=dummy exec "${UV}" run --no-sync auto-bench "${AB_ARGS[@]}" --api-key-var AB_MODEL_API_KEY
) > "${AB_LOG}" 2>&1 &
AB_PID=$!
ab_rc=0; wait "${AB_PID}" || ab_rc=$?
AB_PID=""
(( ab_rc == 0 )) || die "auto-bench exited with rc=${ab_rc} (see ${AB_LOG})"
kill -0 "${SERVER_PID}" 2>/dev/null || die "the vLLM server died during the run (see ${SERVE_LOG}); the export cannot be trusted"
log "auto-bench finished (rc=0)"
write_summary
