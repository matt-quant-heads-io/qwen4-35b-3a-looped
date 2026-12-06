#!/bin/bash
# bench/terminal_bench.sh -- Terminal-Bench 4.1 for one arm of the study: the model served here (bench/serve_arm.sh), the task
# sandboxes on Modal through Harbor, the agent Terminus 2 (Harbor's reference agent) talking to the model over a Cloudflare
# quick tunnel (HTTPS; the server still requires the bearer key).
#
#   bench/terminal_bench.sh --arm "<tag>|<mode>|<passes>|<ckpt>[|key=value,...]" --gpu G --port P --out DIR
#                           [--attempts K] [--concurrency N] [--retries R] [--limit L] [--tasks glob,glob] [--effort xhigh] [--job-name NAME]
#   bench/terminal_bench.sh --summary-only --arm "..." --out DIR [--job-name NAME]     # rebuild the summary from the job directory
#
# Steps: serve_arm.sh start (VLLM_API_KEY from DIR/model_api_key, created 0600 if absent) -> scripts/study/keepalive_relay.py on
# 127.0.0.1:<port+1000> in front of the server -> cloudflared quick tunnel to the relay, checked end to end with the key -> harbor run -d terminal-bench/terminal-bench@4.1.0 -e modal -a terminus-2
# -m openai/<tag> --base-url <tunnel>/v1 --api-key-name TB_MODEL_API_KEY --effort <effort> --ak enable_summarize=false
# --ak model_info={"max_input_tokens":65536,"max_output_tokens":32768} -c bench/terminal_bench_harbor.yaml -k K -n N
# -o DIR/jobs --job-name NAME -> DIR/terminal_bench_<tag>.summary.json in the shape of the other bench/ summaries -> stop the
# tunnel and the server.
# --retries R (default 2) is Harbor's -r: a trial that raised an infrastructure exception (sandbox build or start, rate limit)
# is retried; agent timeouts and non-zero agent exits are graded, not retried (Harbor's error classification), and the
# summary counts them as graded trials -- an error is a trial that ended without a reward.
#
# Protocol, identical for every arm (never change it between arms): dataset terminal-bench/terminal-bench@4.1.0 (66 tasks, the
# dataset's own per-task agent timeouts, no turn cap), agent Terminus 2 (json parser) told the served model's window through
# Harbor's model_info (max_input_tokens 65,536 = the server's --max-model-len, max_output_tokens 32,768): without it Harbor's
# LiteLLM asks litellm's registry, which does not know openai/<tag>, and falls back to a 1,000,000-token context, so the agent
# never sees the wall coming (the wave of 2026-12-06 19:50 UTC ran that way and thrashed at the wall: at every 400 from vLLM
# its fallback summarisation unwound nothing, failed, and the trial continued with "Technical difficulties" towards the 8-h
# timeout). Context summarisation is OFF (--ak enable_summarize=false): the budget of a trial is one 65,536-token context,
# and a trial that fills it ends there -- vLLM rejects the request, Harbor raises ContextLengthExceededError and verifies the
# sandbox as it stands (reward valid, no retry). That is the budget notion of mini-swe-agent on DeepSWE (no summarisation)
# and it does not depend on the arm's speed, unlike a wall-clock cap; summarisation ON would run every unfinished trial to
# the dataset's 28,800-s agent timeout (198 trials x 8 h per arm), beyond this study's compute. A prompt that fills the
# window exactly is reported by this vLLM build as "max_tokens must be at least 1, got 0" (a litellm BadRequestError, which
# Harbor's context-length phrase list does not recognise): bench/terminal_bench_harbor.yaml (harbor run -c) gives
# BadRequestError the valid-reward policy of ContextLengthExceededError, and the summary refuses the job if any
# BadRequestError carries another message. reasoning_effort xhigh (sent on every request; the Qwen4 chat template honours
# it), sampling = the model's generation_config.json (temperature 1.0 / top_p 0.95 / top_k 20; the agent sends no sampling
# overrides), K = 3 attempts per task (Artificial Analysis's Terminal-Bench 4.1 protocol, the source Qwen's model card cites:
# the attempt scores are averaged per task, then across tasks), reward = the task's test suite (1 / 0); a trial whose reward
# Harbor marks invalid counts in neither numerator nor denominator (Harbor's rule).  The published figure is Artificial
# Analysis's own run with its own agent configuration (and, presumably, the model's full context); this is a reproduction
# under this study's protocol.
#
# Transport: Cloudflare answers 524 when the origin sends no response headers within 100 s and cloudflared then closes the
# origin connection, so a non-streaming completion whose generation lasts over 100 s is cancelled (vLLM aborts it), litellm
# raises Timeout and the agent retries the step -- a step can then only succeed by a shorter sample, a loss that grows with the
# arm's time per token (measured 2026-12-06 21:16-22:05 UTC on the DeepSWE wave, tunnels straight to the servers: 16% of the
# stock FP8 server's requests cancelled, 25-39% of the looped arms').  The relay forwards every request verbatim and relays
# every answer that arrives within 85 s as it is; past 85 s it commits a 200 application/json chunked response and writes one
# space every 30 s until the server answers, then the body (leading whitespace is valid JSON); a late non-200 drops the
# connection, which the client retries.  Its log is DIR/relay_<tag>.log; its counters enter the summary (relay_stats).
#
# Keys: the model server's bearer key is a throwaway generated here and is the only credential handed to the sandboxes;
# the real OPENAI / ANTHROPIC / OPENROUTER keys and HF_TOKEN are removed from harbor's environment.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HARBOR="${HARBOR:-/root/.local/bin/harbor}"
CLOUDFLARED="${CLOUDFLARED:-/opt/instance-tools/bin/cloudflared}"
PY="${PY:-/opt/vllm/bin/python}"
DATASET="${TB_DATASET:-terminal-bench/terminal-bench@4.1.0}"
AGENT="${TB_AGENT:-terminus-2}"
CONTEXT_TOKENS="${TB_CONTEXT_TOKENS:-65536}"        # the server's --max-model-len and the window declared to the agent
MAX_OUTPUT_TOKENS="${TB_MAX_OUTPUT_TOKENS:-32768}"  # the model's output budget declared to the agent (Harbor's model_info)
HARBOR_CFG="${ROOT}/bench/terminal_bench_harbor.yaml"   # the error-policy layer (see that file)
WALL_MSG="max_tokens must be at least 1, got 0"     # this vLLM build's message for a prompt that fills the window exactly
export HF_HOME="${HF_HOME:-/dev/shm/hf}" HF_HUB_OFFLINE=1

ARM="" OUT="" GPU="" PORT="" ATTEMPTS=3 CONC=12 RETRIES=2 LIMIT=0 TASKS="" EFFORT=xhigh JOB="" SUMMARY_ONLY=0
usage() { sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
die() { echo "[terminal_bench] ERROR: $*" >&2; exit 1; }
log() { echo "[terminal_bench] $(date -u +%H:%M:%S) $*"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm) ARM="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --attempts) ATTEMPTS="$2"; shift 2 ;;
    --concurrency) CONC="$2"; shift 2 ;;
    --retries) RETRIES="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --tasks) TASKS="$2"; shift 2 ;;
    --effort) EFFORT="$2"; shift 2 ;;
    --job-name) JOB="$2"; shift 2 ;;
    --summary-only) SUMMARY_ONLY=1; shift ;;
    -h|--help) usage ;;
    *) die "unknown argument: $1" ;;
  esac
done
[[ -n "${ARM}" && -n "${OUT}" ]] || usage
IFS='|' read -r TAG MODE PASSES CKPT CD <<< "${ARM}"
[[ "${TAG}" =~ ^[A-Za-z0-9_.-]+$ ]] || die "arm tag must be [A-Za-z0-9_.-]+: '${TAG}'"
[[ "${ATTEMPTS}" =~ ^[0-9]+$ && "${CONC}" =~ ^[0-9]+$ && "${RETRIES}" =~ ^[0-9]+$ && "${LIMIT}" =~ ^[0-9]+$ ]] || die "--attempts, --concurrency, --retries and --limit must be integers"
[[ "${EFFORT}" =~ ^(low|high|xhigh)$ ]] || die "effort must be low|high|xhigh (the Qwen4 encoder's reasoning efforts)"
JOB="${JOB:-${TAG}}"
mkdir -p "${OUT}/jobs"
JOB_DIR="${OUT}/jobs/${JOB}"
SUMMARY="${OUT}/terminal_bench_${TAG}.summary.json"
RUN_META="${OUT}/terminal_bench_${TAG}.run.json"
HARBOR_LOG="${OUT}/harbor_${TAG}.log"

# ---- summary: Harbor's job + trial results -> bench/-style summary.json (stdlib only, isolated mode) ----
write_summary() {
  [[ -d "${JOB_DIR}" ]] || die "no job directory ${JOB_DIR}"
  local harbor_ver; harbor_ver="$("${HARBOR}" --version 2>/dev/null | grep -v -i warning | tr -d '\n' | sed 's/[^0-9A-Za-z. ]//g' || echo unknown)"
  "${PY}" -I - "${JOB_DIR}" "${SUMMARY}" "${TAG}" "${MODE}" "${PASSES}" "${CKPT}" "${RUN_META}" "${harbor_ver}" "${TB_ALLOW_INCOMPLETE:-0}" "${WALL_MSG}" <<'PY'
import glob, json, os, sys
job_dir, out, tag, mode, passes, ckpt, run_meta_path, harbor_ver, allow_incomplete, wall_msg = sys.argv[1:11]
job = json.load(open(os.path.join(job_dir, "result.json")))
run_meta = json.load(open(run_meta_path)) if os.path.isfile(run_meta_path) else {}
trials = []
for f in sorted(glob.glob(os.path.join(job_dir, "*", "result.json"))):
    t = json.load(open(f))
    vr = (t.get("verifier_result") or {}).get("rewards") or {}
    ag = t.get("agent_result") or {}
    ex = t.get("exception_info")
    ae = t.get("agent_execution") or {}
    trials.append({
        "trial": t.get("trial_name"), "task": (t.get("task_id") or {}).get("name") or t.get("task_name"),
        "reward": vr.get("reward"), "reward_valid": t.get("reward_valid"),
        "exception": (ex.get("exception_type") if isinstance(ex, dict) else (str(ex)[:200] if ex else None)),
        "exception_message": (ex.get("exception_message") if isinstance(ex, dict) else None),
        "n_input_tokens": ag.get("n_input_tokens"), "n_output_tokens": ag.get("n_output_tokens"), "n_cache_tokens": ag.get("n_cache_tokens"),
        "agent_started": ae.get("started_at"), "agent_finished": ae.get("finished_at"),
    })
n_trials = len(trials)
def graded(t): return bool(t["reward_valid"]) and t["reward"] is not None
valid = [t for t in trials if graded(t)]
# Harbor still verifies a trial whose agent timed out or exited non-zero (its error policy grades them): those trials are
# graded, not errors; an error is a trial that ended without a reward (sandbox build or start failure, ...).
errors = [t for t in trials if t["exception"] and not graded(t)]
timeouts = [t for t in trials if t["exception"] == "AgentTimeoutError"]
# The context wall (summarisation is off): a prompt beyond the window -> ContextLengthExceededError; a prompt that fills it
# exactly -> this vLLM build's BadRequestError "max_tokens must be at least 1, got 0" (given the same policy by the -c layer).
# Both are graded as the sandbox stands. A BadRequestError with any other message is a harness problem: the summary is refused.
badreq = [t for t in trials if t["exception"] == "BadRequestError"]
badreq_other = [t for t in badreq if wall_msg not in (t.get("exception_message") or "")]
wall = [t for t in trials if t["exception"] == "ContextLengthExceededError"] + [t for t in badreq if t not in badreq_other]
per_task = {}
for t in trials:
    d = per_task.setdefault(t["task"], {"rewards": [], "invalid": 0, "errors": 0, "timeouts": 0, "context_wall": 0})
    if graded(t):
        d["rewards"].append(float(t["reward"]))
    else:
        d["invalid"] += 1
    if t["exception"] and not graded(t):
        d["errors"] += 1
    if t["exception"] == "AgentTimeoutError":
        d["timeouts"] += 1
    if t in wall:
        d["context_wall"] += 1
for d in per_task.values():
    d["mean"] = (sum(d["rewards"]) / len(d["rewards"])) if d["rewards"] else None
task_means = [d["mean"] for d in per_task.values() if d["mean"] is not None]
want_tasks = int(run_meta.get("n_tasks_expected") or 0)
attempts = int(run_meta.get("attempts") or 0)
problems = []
if want_tasks and len(per_task) != want_tasks: problems.append(f"{len(per_task)} tasks in the job, expected {want_tasks}")
if attempts and n_trials != len(per_task) * attempts: problems.append(f"{n_trials} trials, expected {len(per_task) * attempts} ({attempts} per task)")
if job.get("finished_at") is None: problems.append("the job has not finished")
if len(errors) > max(1, n_trials // 33): problems.append(f"{len(errors)} trials ended without a reward")
if badreq_other: problems.append(f"{len(badreq_other)} BadRequestError trial(s) with a message other than the full-window message: " + "; ".join((t.get("exception_message") or "")[:120] for t in badreq_other[:3]))
if problems and allow_incomplete != "1":
    sys.exit("[terminal_bench] REFUSING to write a summary: " + "; ".join(problems) + " (TB_ALLOW_INCOMPLETE=1 overrides)")
evals = (job.get("stats") or {}).get("evals") or {}
harbor_mean = None
for v in evals.values():
    m = (v.get("metrics") or [{}])[0]
    harbor_mean = m.get("mean", harbor_mean)
def dur(t):
    from datetime import datetime
    try:
        a = datetime.fromisoformat(t["agent_started"].replace("Z", "+00:00")); b = datetime.fromisoformat(t["agent_finished"].replace("Z", "+00:00"))
        return (b - a).total_seconds()
    except Exception:
        return None
durs = [x for x in (dur(t) for t in trials) if x is not None]
out_tok = [t["n_output_tokens"] for t in trials if isinstance(t.get("n_output_tokens"), (int, float))]
summary = {
    "suite": "terminal_bench_4_1",
    "arm": tag, "mode": mode, "passes": int(passes), "ckpt": ckpt,
    "cd_omega": run_meta.get("cd_omega", 0.0), "cd_ref": run_meta.get("cd_ref"), "ple": run_meta.get("ple", "on"),
    "qsa_budget": run_meta.get("qsa_budget"), "base": run_meta.get("base", "bf16"), "model": run_meta.get("model"),
    "max_model_len": run_meta.get("max_model_len"),
    "n": len(per_task), "attempts": attempts or None, "n_trials": n_trials, "n_valid": len(valid), "n_invalid": n_trials - len(valid),
    "n_errors": len(errors), "n_agent_timeouts": len(timeouts), "resolved": int(sum(float(t["reward"]) for t in valid)),
    "n_context_wall": len(wall), "n_badrequest_fullwindow": len(badreq) - len(badreq_other), "n_badrequest_other": len(badreq_other),
    "context_tokens": run_meta.get("context_tokens"), "max_output_tokens": run_meta.get("max_output_tokens"),
    "agent_kwargs": run_meta.get("agent_kwargs"), "override_error_policy": run_meta.get("override_error_policy"),
    "acc_pct": round(100.0 * sum(float(t["reward"]) for t in valid) / max(1, len(valid)), 2),           # mean over valid trials (Harbor's metric)
    "acc_pct_task_mean": round(100.0 * sum(task_means) / max(1, len(task_means)), 2) if task_means else None,   # per-task means averaged (AA's rule)
    "harbor_mean": harbor_mean,
    "by_task": {k: {"mean": v["mean"], "rewards": v["rewards"], "invalid": v["invalid"], "errors": v["errors"], "timeouts": v["timeouts"], "context_wall": v["context_wall"]} for k, v in sorted(per_task.items())},
    "exceptions": sorted({t["exception"] for t in trials if t["exception"]}),
    "mean_agent_seconds": round(sum(durs) / len(durs), 1) if durs else None,
    "mean_output_tokens": round(sum(out_tok) / len(out_tok), 1) if out_tok else None,
    "dataset": run_meta.get("dataset"), "agent": run_meta.get("agent"), "effort": run_meta.get("effort"),
    "concurrency": run_meta.get("concurrency"), "retries": run_meta.get("retries"), "n_retries": (job.get("stats") or {}).get("n_retries"),
    "limit": run_meta.get("limit"), "tasks_filter": run_meta.get("tasks"),
    "environment": "modal", "tunnel_host": run_meta.get("tunnel_host"), "transport": run_meta.get("transport"), "relay_stats": run_meta.get("relay_stats"),
    "harness": f"Harbor {harbor_ver} ({run_meta.get('dataset')}), agent {run_meta.get('agent')}, sandboxes on Modal, the model reached through a Cloudflare "
               "quick tunnel and scripts/study/keepalive_relay.py (no answer lost to the tunnel's 100-s limit)",
    "protocol": ("Terminal-Bench 4.1 through Harbor: Terminus 2 (json parser) with the served window declared (model_info: 65,536 input / "
                 "32,768 output tokens) and context summarisation off -- the budget of a trial is one 65,536-token context, and a trial "
                 "that fills it is verified as it stands (ContextLengthExceededError, or this vLLM build's full-window BadRequestError "
                 "given the same policy; reward valid, no retry); reasoning_effort xhigh on every request, sampling = the model's "
                 "generation_config (no overrides), the dataset's own agent timeouts, no turn cap; K attempts per task averaged per "
                 "task then across tasks (Artificial Analysis's protocol); reward = the task's test suite; invalid rewards excluded as "
                 "Harbor does. The published figure is Artificial Analysis's own run; this is a reproduction under this study's protocol"),
    "job_dir": job_dir, "job_id": job.get("id"), "started_at": job.get("started_at"), "finished_at": job.get("finished_at"),
    "problems": problems,
}
json.dump(summary, open(out, "w"), indent=1)
print(f"[terminal_bench] {tag}: {summary['resolved']}/{len(valid)} valid trials = {summary['acc_pct']}% (task-mean {summary['acc_pct_task_mean']}%, "
      f"{len(per_task)} tasks x {attempts or '?'} attempts, invalid {summary['n_invalid']}, errors {len(errors)}, agent timeouts {len(timeouts)}, context wall {len(wall)}, mean agent {summary['mean_agent_seconds']} s)", flush=True)
PY
}
if [[ "${SUMMARY_ONLY}" == 1 ]]; then write_summary; exit 0; fi

[[ -n "${GPU}" && -n "${PORT}" ]] || die "--gpu and --port are required (unless --summary-only)"
[[ -x "${HARBOR}" ]] || die "harbor not found at ${HARBOR} (uv tool install 'harbor[modal]')"
[[ -x "${CLOUDFLARED}" ]] || die "cloudflared not found at ${CLOUDFLARED}"
[[ -f "${HOME}/.modal.toml" ]] || die "no ~/.modal.toml (Modal token)"
[[ -f "${HARBOR_CFG}" ]] || die "missing ${HARBOR_CFG}"
RELAY="${ROOT}/scripts/study/keepalive_relay.py"
RELAY_LOG="${OUT}/relay_${TAG}.log"
[[ -f "${RELAY}" ]] || die "relay not found at ${RELAY}"
RELAY_PORT="${TB_RELAY_PORT:-$((PORT + 1000))}"
! ss -ltn 2>/dev/null | grep -q -E "[:.]${RELAY_PORT} " || die "relay port ${RELAY_PORT} is already in use"
[[ "${CONTEXT_TOKENS}" =~ ^[0-9]+$ && "${MAX_OUTPUT_TOKENS}" =~ ^[0-9]+$ ]] || die "TB_CONTEXT_TOKENS / TB_MAX_OUTPUT_TOKENS must be integers"
[[ -d "${JOB_DIR}" ]] && die "job directory exists: ${JOB_DIR} (pass another --job-name, or --summary-only)"
umask 077; KEY_FILE="${OUT}/model_api_key"; [[ -f "${KEY_FILE}" ]] || openssl rand -hex 24 > "${KEY_FILE}"; chmod 600 "${KEY_FILE}"; umask 022
TB_MODEL_API_KEY="$(cat "${KEY_FILE}")"

TUNNEL_PID="" HARBOR_PID="" RELAY_PID=""
proc_tree() { local p="$1"; echo "${p}"; local c; for c in $(pgrep -P "${p}" 2>/dev/null); do proc_tree "${c}"; done; }
cleanup() {
  local rc=$? why="${1:-EXIT}"
  trap - EXIT INT TERM
  case "${why}" in INT) rc=130 ;; TERM) rc=143 ;; esac
  if [[ -n "${HARBOR_PID}" ]] && kill -0 "${HARBOR_PID}" 2>/dev/null; then log "stopping harbor pid ${HARBOR_PID}"; kill -TERM $(proc_tree "${HARBOR_PID}") 2>/dev/null || true; fi
  if [[ -n "${TUNNEL_PID}" ]] && kill -0 "${TUNNEL_PID}" 2>/dev/null; then log "stopping cloudflared pid ${TUNNEL_PID}"; kill -TERM "${TUNNEL_PID}" 2>/dev/null || true; fi
  if [[ -n "${RELAY_PID}" ]] && kill -0 "${RELAY_PID}" 2>/dev/null; then log "stopping relay pid ${RELAY_PID}"; kill -TERM "${RELAY_PID}" 2>/dev/null || true; fi
  if [[ -f "${OUT}/serve_${TAG}.pid" ]]; then "${ROOT}/bench/serve_arm.sh" stop --out "${OUT}" --tag "${TAG}" || true; fi
  exit "${rc}"
}
trap 'cleanup EXIT' EXIT
trap 'cleanup INT' INT
trap 'cleanup TERM' TERM

# ---- 1. the model server ----
VLLM_API_KEY="${TB_MODEL_API_KEY}" "${ROOT}/bench/serve_arm.sh" start --arm "${ARM}" --gpu "${GPU}" --port "${PORT}" --out "${OUT}" --max-model-len "${CONTEXT_TOKENS}" || die "serve_arm.sh start failed"
SERVE_META="${OUT}/serve_${TAG}.json"

# ---- 2. the relay and the tunnel ----
setsid "${PY}" "${RELAY}" --port "${RELAY_PORT}" --upstream "http://127.0.0.1:${PORT}" > "${RELAY_LOG}" 2>&1 < /dev/null &
RELAY_PID=$!
for i in $(seq 1 20); do ss -ltn 2>/dev/null | grep -q -E "127.0.0.1:${RELAY_PORT} " && break; sleep 1; done
kill -0 "${RELAY_PID}" 2>/dev/null && ss -ltn 2>/dev/null | grep -q -E "127.0.0.1:${RELAY_PORT} " || { tail -n 5 "${RELAY_LOG}" >&2; die "the relay did not come up on 127.0.0.1:${RELAY_PORT} (see ${RELAY_LOG})"; }
printf 'header = "Authorization: Bearer %s"\nurl = "http://127.0.0.1:%s/v1/models"\n' "${TB_MODEL_API_KEY}" "${RELAY_PORT}" | curl -s -m 30 -K - 2>/dev/null | grep -q "\"${TAG}\"" || die "the server does not answer through the relay on 127.0.0.1:${RELAY_PORT}"
log "relay 127.0.0.1:${RELAY_PORT} -> 127.0.0.1:${PORT} (pid ${RELAY_PID})"
TUNNEL_LOG="${OUT}/tunnel_${TAG}.log"
setsid "${CLOUDFLARED}" tunnel --url "http://127.0.0.1:${RELAY_PORT}" --no-autoupdate > "${TUNNEL_LOG}" 2>&1 < /dev/null &
TUNNEL_PID=$!
URL=""
for i in $(seq 1 24); do URL="$(grep -o -E 'https://[a-z0-9-]+\.trycloudflare\.com' "${TUNNEL_LOG}" | head -n 1 || true)"; [[ -n "${URL}" ]] && break; sleep 5; done
[[ -n "${URL}" ]] || { tail -n 20 "${TUNNEL_LOG}" >&2; die "no quick-tunnel URL after 120 s (see ${TUNNEL_LOG})"; }
ok=0
for i in $(seq 1 18); do
  if printf 'header = "Authorization: Bearer %s"\nurl = "%s/v1/models"\n' "${TB_MODEL_API_KEY}" "${URL}" | curl -s -m 30 -K - 2>/dev/null | grep -q "\"${TAG}\""; then ok=1; break; fi
  sleep 10
done
[[ "${ok}" == 1 ]] || die "the server does not answer through the tunnel ${URL} (see ${TUNNEL_LOG})"
code="$(curl -s -m 30 -o /dev/null -w '%{http_code}' "${URL}/v1/models" || true)"
[[ "${code}" == 401 ]] || die "an unauthenticated request through the tunnel got HTTP ${code}, not 401"
log "tunnel ${URL} -> relay 127.0.0.1:${RELAY_PORT} -> 127.0.0.1:${PORT} (bearer key required, verified end to end)"

# ---- 3. harbor ----
N_TASKS=66
MODEL_INFO="{\"max_input_tokens\":${CONTEXT_TOKENS},\"max_output_tokens\":${MAX_OUTPUT_TOKENS}}"
HARBOR_ARGS=(run -d "${DATASET}" -e modal -a "${AGENT}" -m "openai/${TAG}" --base-url "${URL}/v1" --api-key-name TB_MODEL_API_KEY
  --effort "${EFFORT}" --ak enable_summarize=false --ak "model_info=${MODEL_INFO}" -c "${HARBOR_CFG}"
  -k "${ATTEMPTS}" -n "${CONC}" -r "${RETRIES}" -o "${OUT}/jobs" --job-name "${JOB}" -y -q)
if [[ "${LIMIT}" -gt 0 ]]; then HARBOR_ARGS+=(-l "${LIMIT}"); N_TASKS="${LIMIT}"; fi
if [[ -n "${TASKS}" ]]; then IFS=',' read -ra TL <<< "${TASKS}"; for t in "${TL[@]}"; do HARBOR_ARGS+=(-i "${t}"); done; N_TASKS=0; fi
"${PY}" -I - "${SERVE_META}" "${RUN_META}" "${DATASET}" "${AGENT}" "${EFFORT}" "${ATTEMPTS}" "${CONC}" "${LIMIT}" "${TASKS}" "${URL}" "${N_TASKS}" "${JOB_DIR}" "${RETRIES}" "${CONTEXT_TOKENS}" "${MAX_OUTPUT_TOKENS}" "${HARBOR_CFG}" "${RELAY_PORT}" <<'PY'
import json, sys
from datetime import datetime, timezone
serve, out, dataset, agent, effort, attempts, conc, limit, tasks, url, n_tasks, job_dir, retries, ctx, max_out, cfg, relay_port = sys.argv[1:18]
m = json.load(open(serve))
m.update({"dataset": dataset, "agent": agent, "effort": effort, "attempts": int(attempts), "concurrency": int(conc), "limit": int(limit), "retries": int(retries),
          "tasks": tasks or None, "n_tasks_expected": int(n_tasks), "tunnel_host": url.split("//", 1)[-1], "job_dir": job_dir,
          "context_tokens": int(ctx), "max_output_tokens": int(max_out),
          "agent_kwargs": {"enable_summarize": False, "model_info": {"max_input_tokens": int(ctx), "max_output_tokens": int(max_out)}},
          "harbor_config": cfg, "override_error_policy": {"BadRequestError": {"has_valid_reward": True}},
          "transport": {"path": "cloudflared quick tunnel -> keepalive_relay.py -> vLLM", "relay_port": int(relay_port), "relay_commit_after_s": 85, "relay_keepalive_s": 30},
          "run_started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
json.dump(m, open(out, "w"), indent=1)
PY
log "harbor ${HARBOR_ARGS[*]} (log ${HARBOR_LOG})"
# the real keys never reach harbor or the sandboxes; the throwaway server key is the only credential it gets
TB_MODEL_API_KEY="${TB_MODEL_API_KEY}" env -u OPENAI_API_KEY -u ANTHROPIC_API_KEY -u OPENROUTER_API_KEY -u HF_TOKEN -u ANTHROPIC_BASE_URL \
  "${HARBOR}" "${HARBOR_ARGS[@]}" > "${HARBOR_LOG}" 2>&1 < /dev/null &
HARBOR_PID=$!
wait "${HARBOR_PID}" && hrc=0 || hrc=$?
HARBOR_PID=""
log "harbor finished (rc=${hrc}); job ${JOB_DIR}"
# the relay's counters (answers it committed past 85 s, late non-200 answers it dropped, its last periodic counter line) -> run meta -> summary
"${PY}" -I - "${RUN_META}" "${RELAY_LOG}" <<'PY'
import json, os, re, sys
meta_path, relay_log = sys.argv[1:3]
m = json.load(open(meta_path))
lines = open(relay_log, errors="replace").read().splitlines() if os.path.isfile(relay_log) else []
last = next((l for l in reversed(lines) if "stats requests=" in l), "")
m["relay_stats"] = {"committed": sum(1 for l in lines if " INFO committed " in l), "late_errors_dropped": sum(1 for l in lines if " WARNING late " in l),
                    "last_counters": {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", last.split("stats", 1)[-1])} if last else None}
json.dump(m, open(meta_path, "w"), indent=1)
PY
write_summary
