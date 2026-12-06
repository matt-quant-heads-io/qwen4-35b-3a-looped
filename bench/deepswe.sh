#!/bin/bash
# bench/deepswe.sh -- DeepSWE v1.1 for one arm of the study: the model served here (bench/serve_arm.sh), the task sandboxes on
# Modal through Pier (Datacurve's Harbor fork, the harness behind every score on the DeepSWE leaderboard), the agent
# mini-swe-agent talking to the model over a Cloudflare quick tunnel (HTTPS; the server still requires the bearer key).
#
#   bench/deepswe.sh --arm "<tag>|<mode>|<passes>|<ckpt>[|key=value,...]" --gpu G --port P --out DIR
#                    [--attempts K] [--concurrency N] [--retries R] [--limit L] [--tasks name,name] [--effort xhigh]
#                    [--model-class auto|litellm|litellm_response] [--job-name NAME]
#   bench/deepswe.sh --summary-only --arm "..." --out DIR [--job-name NAME]     # rebuild the summary from the job directory
#
# Steps: serve_arm.sh start (VLLM_API_KEY from DIR/model_api_key, created 0600 if absent) -> scripts/study/keepalive_relay.py on
# 127.0.0.1:<port+1000> in front of the server -> cloudflared quick tunnel to the relay, checked end to end with the key -> pier run -p <dataset dir> -e modal -a mini-swe-agent -m openai/<tag>
# --ak reasoning_effort=<effort> --ak version=<mini-swe-agent version> -k K -n N -r R -o DIR/jobs --job-name NAME, with
# OPENAI_API_KEY (the throwaway key) and OPENAI_BASE_URL / OPENAI_API_BASE (<tunnel>/v1) set for the pier process only: Pier
# hands them to the agent sandbox and allowlists the tunnel's host in the sandbox's egress proxy (the tasks run with
# network_mode no-network; the model endpoint is the one host the agent may reach) -> DIR/deepswe_<tag>.summary.json in the
# shape of the other bench/ summaries -> stop the tunnel and the server.  Task names for --tasks are the dataset's directory
# names (abs-module-cache-flags, ...).
# --retries R (default 2) is Pier's -r: a trial that raised an infrastructure exception is retried; agent timeouts, non-zero
# agent exits, verifier timeouts and unreadable rewards are not (Pier's RetryConfig.exclude_exceptions).  A trial whose
# agent timed out or exited non-zero is still verified and graded (Pier runs the verifier after those two exceptions); the
# summary counts it as graded, and as an error only a trial that ends without a reward.  The summary also reads each trial's
# mini-swe-agent trajectory for how the run ended (exit_status: Submitted, RepeatedFormatError, or the name of the exception
# that ended it -- Pier runs the agent through `tee`, so an agent that died of an exception still exits 0 and is verified and
# graded 0): a RepeatedFormatError whose final responses were cut by the window (the server grants a response only the room
# left in the 65,536-token context, so at the wall every response is cut before an action: incomplete_details.reason
# max_output_tokens), a ContextWindowExceededError (the request itself exceeded the window; mini-swe-agent aborts at once) or the
# exact-fit BadRequestError of this vLLM build ("max_tokens must be at least 1, got 0") is the 65,536-token budget closing on the
# trial (n_context_wall, by kind; graded as it stands), and an exception the protocol does not foresee (a connection error, a
# rate limit, ...) is counted under n_other_exits -- more than 1 in 33 and the summary refuses.
#
# Protocol, identical for every arm (never change it between arms): dataset datacurve/deep-swe-1-1 from the Harbor registry
# (113 tasks over 91 repositories; every task: agent timeout 5,400 s, no network, the committed patch collected as
# /logs/artifacts/model.patch and verified in a separate fresh container with a 1,800-s timeout), agent mini-swe-agent
# <version> with its packaged mini.yaml (step_limit 0 and cost_limit 0 = unlimited, no sampling overrides; model class
# `auto` = mini-swe-agent's litellm_response class for openai/ models, i.e. the OpenAI Responses API, as Pier runs the
# leaderboard's OpenAI-compatible models), reasoning_effort <effort> on every request (the Qwen4 chat template honours
# it), sampling = the model's generation_config.json (temperature 1.0 / top_p 0.95 / top_k 20), 65,536-token context (one per
# trial: mini-swe-agent does not summarise, so a trial that fills the window ends there, graded as it stands), K attempts per task (default 1: the leaderboard reports pass@1 over completed trials), reward = the task's test suite
# (1 / 0).  The published figure's protocol is not public (the model is not on the public leaderboard and its card names
# no run); this is a run under this study's protocol.
#
# Transport: Cloudflare answers 524 when the origin sends no response headers within 100 s and cloudflared then closes the
# origin connection, so a non-streaming completion whose generation lasts over 100 s is cancelled (vLLM aborts it), litellm
# raises Timeout and mini-swe-agent retries the step -- a step can then only succeed by a shorter sample, a loss that grows with
# the arm's time per token (2026-12-06 21:16-22:05 UTC, tunnels straight to the servers: 16% of the stock FP8 server's requests
# cancelled, 25-39% of the looped arms'; the wave was stopped on the author's word).  The relay forwards every request verbatim
# and relays every answer that arrives within 85 s as it is; past 85 s it commits a 200 application/json chunked response and
# writes one space every 30 s until the server answers, then the body (leading whitespace is valid JSON); a late non-200 drops
# the connection, which the client retries.  Its log is DIR/relay_<tag>.log; its counters enter the summary (relay_stats).
#
# Keys: the model server's bearer key is a throwaway generated here and is the only credential handed to the sandboxes;
# the real OPENAI / ANTHROPIC / OPENROUTER keys and HF_TOKEN are removed from pier's environment.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIER="${PIER:-/root/.local/bin/pier}"
CLOUDFLARED="${CLOUDFLARED:-/opt/instance-tools/bin/cloudflared}"
PY="${PY:-/opt/vllm/bin/python}"
DATASET_DIR="${DS_DATASET_DIR:-/dev/shm/data/deepswe_1_1/deep-swe-1-1}"
DATASET_NAME="${DS_DATASET_NAME:-datacurve/deep-swe-1-1}"
AGENT="mini-swe-agent"
AGENT_VERSION="${DS_AGENT_VERSION:-2.4.6}"
N_TASKS_EXPECTED="${DS_N_TASKS:-113}"
export HF_HOME="${HF_HOME:-/dev/shm/hf}" HF_HUB_OFFLINE=1

ARM="" OUT="" GPU="" PORT="" ATTEMPTS=1 CONC=10 RETRIES=2 LIMIT=0 TASKS="" EFFORT=xhigh MODEL_CLASS=auto JOB="" SUMMARY_ONLY=0
usage() { sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
die() { echo "[deepswe] ERROR: $*" >&2; exit 1; }
log() { echo "[deepswe] $(date -u +%H:%M:%S) $*"; }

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
    --model-class) MODEL_CLASS="$2"; shift 2 ;;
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
[[ "${MODEL_CLASS}" =~ ^(auto|litellm|litellm_response)$ ]] || die "--model-class must be auto|litellm|litellm_response"
[[ "${AGENT_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "DS_AGENT_VERSION must be an exact mini-swe-agent release (x.y.z): '${AGENT_VERSION}'"
JOB="${JOB:-${TAG}}"
mkdir -p "${OUT}/jobs"
JOB_DIR="${OUT}/jobs/${JOB}"
SUMMARY="${OUT}/deepswe_${TAG}.summary.json"
RUN_META="${OUT}/deepswe_${TAG}.run.json"
PIER_LOG="${OUT}/pier_${TAG}.log"
RELAY="${ROOT}/scripts/study/keepalive_relay.py"
RELAY_LOG="${OUT}/relay_${TAG}.log"

# ---- summary: Pier's job + trial results -> bench/-style summary.json (stdlib only, isolated mode) ----
write_summary() {
  [[ -d "${JOB_DIR}" ]] || die "no job directory ${JOB_DIR}"
  local pier_ver; pier_ver="$("${PIER}" --version 2>/dev/null | grep -v -i warning | tr -d '\n' | sed 's/[^0-9A-Za-z. ]//g' || echo unknown)"
  "${PY}" -I - "${JOB_DIR}" "${SUMMARY}" "${TAG}" "${MODE}" "${PASSES}" "${CKPT}" "${RUN_META}" "${pier_ver}" "${DS_ALLOW_INCOMPLETE:-0}" <<'PY'
import collections, glob, json, os, sys
job_dir, out, tag, mode, passes, ckpt, run_meta_path, pier_ver, allow_incomplete = sys.argv[1:10]
job = json.load(open(os.path.join(job_dir, "result.json")))
run_meta = json.load(open(run_meta_path)) if os.path.isfile(run_meta_path) else {}
def traj_info(f):
    # how the agent's run ended, from mini-swe-agent's own trajectory beside the trial result (see the header)
    p = os.path.join(os.path.dirname(f), "agent", "mini-swe-agent.trajectory.json")
    r = {"exit_status": None, "submission_empty": None, "n_format_errors_tail": None, "n_truncated_tail": None, "exception_str": None, "api_calls": None}
    if not os.path.isfile(p):
        return r
    try:
        j = json.load(open(p))
    except Exception as e:
        r["exit_status"] = f"(unreadable trajectory: {type(e).__name__})"
        return r
    info = j.get("info") or {}; msgs = j.get("messages") or []
    last = msgs[-1] if msgs else {}; lx = last.get("extra") or {}
    tail = trunc = 0          # the consecutive FormatError interrupts that end the run, and how many of their responses the window cut
    for m in reversed(msgs):
        x = m.get("extra") or {}
        if m.get("role") == "exit":
            continue
        if x.get("interrupt_type") != "FormatError":
            break
        tail += 1
        resp = x.get("response") or {}
        if ((resp.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
                or any((c or {}).get("finish_reason") == "length" for c in (resp.get("choices") or []))):
            trunc += 1
    r.update({"exit_status": info.get("exit_status") or lx.get("exit_status") or None, "submission_empty": not (info.get("submission") or lx.get("submission")),
              "n_format_errors_tail": tail, "n_truncated_tail": trunc, "exception_str": ((lx.get("exception_str") or "")[:300] or None),
              "api_calls": (info.get("model_stats") or {}).get("api_calls")})
    return r
trials = []
for f in sorted(glob.glob(os.path.join(job_dir, "*", "result.json"))):
    t = json.load(open(f))
    rewards = (t.get("verifier_result") or {}).get("rewards") or {}
    reward = rewards.get("reward")
    if reward is None and len(rewards) == 1:
        reward = next(iter(rewards.values()))
    ag = t.get("agent_result") or {}
    ex = t.get("exception_info")
    ae = t.get("agent_execution") or {}
    trials.append({
        "trial": t.get("trial_name"), "task": t.get("task_name") or (t.get("task_id") or {}).get("name"),
        "reward": reward, "reward_valid": t.get("reward_valid", True),
        "exception": (ex.get("exception_type") if isinstance(ex, dict) else (str(ex)[:200] if ex else None)),
        "n_input_tokens": ag.get("n_input_tokens"), "n_output_tokens": ag.get("n_output_tokens"), "n_cache_tokens": ag.get("n_cache_tokens"),
        "n_agent_steps": t.get("n_agent_steps"), "peak_context_tokens": ag.get("peak_context_tokens"),
        "agent_started": ae.get("started_at"), "agent_finished": ae.get("finished_at"),
        "agent_version": (t.get("agent_info") or {}).get("version"),
        **traj_info(f),
    })
def graded(t): return bool(t["reward_valid"]) and t["reward"] is not None
n_trials = len(trials)
valid = [t for t in trials if graded(t)]
# Pier verifies the trial after AgentTimeoutError / NonZeroAgentExitCodeError: those trials are graded; an error is a trial without a reward.
errors = [t for t in trials if t["exception"] and not graded(t)]
timeouts = [t for t in trials if t["exception"] == "AgentTimeoutError"]
nonzero = [t for t in trials if t["exception"] == "NonZeroAgentExitCodeError"]
# the 65,536-token window closing on a trial (see the header): the budget, graded as it stands
KNOWN_EXITS = {"Submitted", "RepeatedFormatError", "LimitsExceeded", "TimeExceeded", "ContextWindowExceededError"}
def wall_kind(t):
    es = t["exit_status"] or ""
    if es == "RepeatedFormatError" and (t["n_truncated_tail"] or 0) > 0: return "truncated"
    if es == "ContextWindowExceededError": return "rejected"
    if es == "BadRequestError" and "max_tokens must be at least 1" in (t["exception_str"] or ""): return "exact_fit"
    return None
for t in trials:
    t["context_wall"] = wall_kind(t)
submitted = [t for t in trials if t["exit_status"] == "Submitted"]
wall = [t for t in trials if t["context_wall"]]
format_other = [t for t in trials if t["exit_status"] == "RepeatedFormatError" and not t["context_wall"]]
other_exits = [t for t in trials if t["exit_status"] is not None and t["exit_status"] not in KNOWN_EXITS and not t["context_wall"]]
no_traj = [t for t in trials if t["exit_status"] is None and not t["exception"]]
per_task = {}
for t in trials:
    d = per_task.setdefault(t["task"], {"rewards": [], "invalid": 0, "errors": 0, "timeouts": 0, "exits": [], "context_wall": 0})
    d["exits"].append(t["exit_status"]); d["context_wall"] += 1 if t["context_wall"] else 0
    if graded(t):
        d["rewards"].append(float(t["reward"]))
    else:
        d["invalid"] += 1
    if t["exception"] and not graded(t):
        d["errors"] += 1
    if t["exception"] == "AgentTimeoutError":
        d["timeouts"] += 1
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
if len(other_exits) > max(1, n_trials // 33): problems.append(f"{len(other_exits)} trials ended in an exception the protocol does not foresee: " + ", ".join(sorted({t["exit_status"] for t in other_exits})))
if len(no_traj) > max(1, n_trials // 33): problems.append(f"{len(no_traj)} trials have no readable mini-swe-agent trajectory")
if problems and allow_incomplete != "1":
    sys.exit("[deepswe] REFUSING to write a summary: " + "; ".join(problems) + " (DS_ALLOW_INCOMPLETE=1 overrides)")
evals = (job.get("stats") or {}).get("evals") or {}
pier_mean = None
for v in evals.values():
    m = (v.get("metrics") or [{}])[0]
    pier_mean = m.get("mean", pier_mean)
def dur(t):
    from datetime import datetime
    try:
        a = datetime.fromisoformat(t["agent_started"].replace("Z", "+00:00")); b = datetime.fromisoformat(t["agent_finished"].replace("Z", "+00:00"))
        return (b - a).total_seconds()
    except Exception:
        return None
def wilson(k, n, z=1.96):
    if n <= 0: return None
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]
durs = [x for x in (dur(t) for t in trials) if x is not None]
def mean_of(key):
    xs = [t[key] for t in trials if isinstance(t.get(key), (int, float))]
    return round(sum(xs) / len(xs), 1) if xs else None
resolved_f = sum(float(t["reward"]) for t in valid)
agent_versions = sorted({t["agent_version"] for t in trials if t["agent_version"]})
summary = {
    "suite": "deepswe_1_1",
    "arm": tag, "mode": mode, "passes": int(passes), "ckpt": ckpt,
    "cd_omega": run_meta.get("cd_omega", 0.0), "cd_ref": run_meta.get("cd_ref"), "ple": run_meta.get("ple", "on"),
    "qsa_budget": run_meta.get("qsa_budget"), "base": run_meta.get("base", "bf16"), "model": run_meta.get("model"),
    "max_model_len": run_meta.get("max_model_len"),
    "n": len(per_task), "attempts": attempts or None, "n_trials": n_trials, "n_valid": len(valid), "n_invalid": n_trials - len(valid),
    "n_errors": len(errors), "n_agent_timeouts": len(timeouts), "n_nonzero_agent_exits": len(nonzero),
    "n_submitted": len(submitted), "n_context_wall": len(wall),
    "context_wall_kinds": {k: sum(1 for t in wall if t["context_wall"] == k) for k in ("truncated", "rejected", "exact_fit")},
    "n_format_error_other": len(format_other), "n_other_exits": len(other_exits), "other_exits": sorted({t["exit_status"] for t in other_exits}),
    "n_no_trajectory": len(no_traj),
    "exit_statuses": dict(sorted(collections.Counter(t["exit_status"] or "(none)" for t in trials).items())),
    "resolved": int(resolved_f),
    "acc_pct": round(100.0 * resolved_f / max(1, len(valid)), 2),                                    # pass@1 over graded trials (the leaderboard's rule)
    "acc_pct_task_mean": round(100.0 * sum(task_means) / max(1, len(task_means)), 2) if task_means else None,   # per-task means averaged
    "ci95_pct": wilson(resolved_f, len(valid)),                                                     # Wilson interval over graded trials
    "pier_mean": pier_mean,
    "by_task": {k: {"mean": v["mean"], "rewards": v["rewards"], "invalid": v["invalid"], "errors": v["errors"], "timeouts": v["timeouts"], "exits": v["exits"], "context_wall": v["context_wall"]}
                for k, v in sorted(per_task.items())},
    "exceptions": sorted({t["exception"] for t in trials if t["exception"]}),
    "mean_agent_seconds": round(sum(durs) / len(durs), 1) if durs else None,
    "mean_agent_steps": mean_of("n_agent_steps"),
    "mean_input_tokens": mean_of("n_input_tokens"), "mean_output_tokens": mean_of("n_output_tokens"),
    "mean_peak_context_tokens": mean_of("peak_context_tokens"), "mean_api_calls": mean_of("api_calls"),
    "dataset": run_meta.get("dataset"), "dataset_dir": run_meta.get("dataset_dir"), "agent": run_meta.get("agent"),
    "agent_version": run_meta.get("agent_version"), "agent_version_seen": agent_versions, "model_class": run_meta.get("model_class"),
    "effort": run_meta.get("effort"),
    "concurrency": run_meta.get("concurrency"), "retries": run_meta.get("retries"), "n_retries": (job.get("stats") or {}).get("n_retries"),
    "limit": run_meta.get("limit"), "tasks_filter": run_meta.get("tasks"),
    "environment": "modal", "tunnel_host": run_meta.get("tunnel_host"), "transport": run_meta.get("transport"), "relay_stats": run_meta.get("relay_stats"),
    "harness": f"Pier {pier_ver} ({run_meta.get('dataset')}), agent {run_meta.get('agent')} {run_meta.get('agent_version')}, sandboxes on Modal, the model reached "
               "through a Cloudflare quick tunnel and scripts/study/keepalive_relay.py (no answer lost to the tunnel's 100-s limit)",
    "protocol": ("DeepSWE v1.1 through Pier: mini-swe-agent with its packaged mini.yaml (no step or cost limit, no sampling overrides), "
                 f"model class {run_meta.get('model_class')}, reasoning_effort {run_meta.get('effort')} on every request, sampling = the model's "
                 "generation_config, 65,536-token context (one per trial, no summarisation: a trial that fills the window ends there -- three "
                 "consecutive responses cut by the window, or a request the server rejects -- and is graded as it stands), the dataset's own "
                 "agent timeout (5,400 s) and separate-container verification of "
                 "the collected patch; K attempts per task, pass@1 = mean reward over graded trials (the leaderboard's rule), with the per-task "
                 "mean beside it; a trial whose agent timed out or exited non-zero is verified and graded. The published figure's protocol is "
                 "not public; this is a run under this study's protocol"),
    "job_dir": job_dir, "job_id": job.get("id"), "started_at": job.get("started_at"), "finished_at": job.get("finished_at"),
    "problems": problems,
}
json.dump(summary, open(out, "w"), indent=1)
print(f"[deepswe] {tag}: {summary['resolved']}/{len(valid)} graded trials = {summary['acc_pct']}% (95% CI {summary['ci95_pct']}, task-mean {summary['acc_pct_task_mean']}%, "
      f"{len(per_task)} tasks x {attempts or '?'} attempts, invalid {summary['n_invalid']}, errors {len(errors)}, agent timeouts {len(timeouts)}, "
      f"submitted {len(submitted)}, context wall {len(wall)} {summary['context_wall_kinds']}, other format-error exits {len(format_other)}, "
      f"unforeseen exits {len(other_exits)}, "
      f"mean agent {summary['mean_agent_seconds']} s)", flush=True)
PY
}
if [[ "${SUMMARY_ONLY}" == 1 ]]; then write_summary; exit 0; fi

[[ -n "${GPU}" && -n "${PORT}" ]] || die "--gpu and --port are required (unless --summary-only)"
[[ -x "${PIER}" ]] || die "pier not found at ${PIER} (uv tool install datacurve-pier)"
[[ -x "${CLOUDFLARED}" ]] || die "cloudflared not found at ${CLOUDFLARED}"
[[ -f "${RELAY}" ]] || die "relay not found at ${RELAY}"
RELAY_PORT="${DS_RELAY_PORT:-$((PORT + 1000))}"
! ss -ltn 2>/dev/null | grep -q -E "[:.]${RELAY_PORT} " || die "relay port ${RELAY_PORT} is already in use"
[[ -f "${HOME}/.modal.toml" ]] || die "no ~/.modal.toml (Modal token)"
[[ -d "${DATASET_DIR}" ]] || die "no dataset directory ${DATASET_DIR} (harbor datasets download ${DATASET_NAME})"
N_FOUND="$(find "${DATASET_DIR}" -mindepth 2 -maxdepth 2 -name task.toml | wc -l | tr -d ' ')"
[[ "${N_FOUND}" == "${N_TASKS_EXPECTED}" ]] || die "${N_FOUND} tasks under ${DATASET_DIR}, expected ${N_TASKS_EXPECTED}"
[[ -d "${JOB_DIR}" ]] && die "job directory exists: ${JOB_DIR} (pass another --job-name, or --summary-only)"
umask 077; KEY_FILE="${OUT}/model_api_key"; [[ -f "${KEY_FILE}" ]] || openssl rand -hex 24 > "${KEY_FILE}"; chmod 600 "${KEY_FILE}"; umask 022
DS_MODEL_API_KEY="$(cat "${KEY_FILE}")"

TUNNEL_PID="" PIER_PID="" RELAY_PID=""
proc_tree() { local p="$1"; echo "${p}"; local c; for c in $(pgrep -P "${p}" 2>/dev/null); do proc_tree "${c}"; done; }
cleanup() {
  local rc=$? why="${1:-EXIT}"
  trap - EXIT INT TERM
  case "${why}" in INT) rc=130 ;; TERM) rc=143 ;; esac
  if [[ -n "${PIER_PID}" ]] && kill -0 "${PIER_PID}" 2>/dev/null; then log "stopping pier pid ${PIER_PID}"; kill -TERM $(proc_tree "${PIER_PID}") 2>/dev/null || true; fi
  if [[ -n "${TUNNEL_PID}" ]] && kill -0 "${TUNNEL_PID}" 2>/dev/null; then log "stopping cloudflared pid ${TUNNEL_PID}"; kill -TERM "${TUNNEL_PID}" 2>/dev/null || true; fi
  if [[ -n "${RELAY_PID}" ]] && kill -0 "${RELAY_PID}" 2>/dev/null; then log "stopping relay pid ${RELAY_PID}"; kill -TERM "${RELAY_PID}" 2>/dev/null || true; fi
  if [[ -f "${OUT}/serve_${TAG}.pid" ]]; then "${ROOT}/bench/serve_arm.sh" stop --out "${OUT}" --tag "${TAG}" || true; fi
  exit "${rc}"
}
trap 'cleanup EXIT' EXIT
trap 'cleanup INT' INT
trap 'cleanup TERM' TERM

# ---- 1. the model server ----
VLLM_API_KEY="${DS_MODEL_API_KEY}" "${ROOT}/bench/serve_arm.sh" start --arm "${ARM}" --gpu "${GPU}" --port "${PORT}" --out "${OUT}" || die "serve_arm.sh start failed"
SERVE_META="${OUT}/serve_${TAG}.json"

# ---- 2. the relay and the tunnel ----
setsid "${PY}" "${RELAY}" --port "${RELAY_PORT}" --upstream "http://127.0.0.1:${PORT}" > "${RELAY_LOG}" 2>&1 < /dev/null &
RELAY_PID=$!
for i in $(seq 1 20); do ss -ltn 2>/dev/null | grep -q -E "127.0.0.1:${RELAY_PORT} " && break; sleep 1; done
kill -0 "${RELAY_PID}" 2>/dev/null && ss -ltn 2>/dev/null | grep -q -E "127.0.0.1:${RELAY_PORT} " || { tail -n 5 "${RELAY_LOG}" >&2; die "the relay did not come up on 127.0.0.1:${RELAY_PORT} (see ${RELAY_LOG})"; }
printf 'header = "Authorization: Bearer %s"\nurl = "http://127.0.0.1:%s/v1/models"\n' "${DS_MODEL_API_KEY}" "${RELAY_PORT}" | curl -s -m 30 -K - 2>/dev/null | grep -q "\"${TAG}\"" || die "the server does not answer through the relay on 127.0.0.1:${RELAY_PORT}"
log "relay 127.0.0.1:${RELAY_PORT} -> 127.0.0.1:${PORT} (pid ${RELAY_PID})"
TUNNEL_LOG="${OUT}/tunnel_${TAG}.log"
setsid "${CLOUDFLARED}" tunnel --url "http://127.0.0.1:${RELAY_PORT}" --no-autoupdate > "${TUNNEL_LOG}" 2>&1 < /dev/null &
TUNNEL_PID=$!
URL=""
for i in $(seq 1 24); do URL="$(grep -o -E 'https://[a-z0-9-]+\.trycloudflare\.com' "${TUNNEL_LOG}" | head -n 1 || true)"; [[ -n "${URL}" ]] && break; sleep 5; done
[[ -n "${URL}" ]] || { tail -n 20 "${TUNNEL_LOG}" >&2; die "no quick-tunnel URL after 120 s (see ${TUNNEL_LOG})"; }
ok=0
for i in $(seq 1 18); do
  if printf 'header = "Authorization: Bearer %s"\nurl = "%s/v1/models"\n' "${DS_MODEL_API_KEY}" "${URL}" | curl -s -m 30 -K - 2>/dev/null | grep -q "\"${TAG}\""; then ok=1; break; fi
  sleep 10
done
[[ "${ok}" == 1 ]] || die "the server does not answer through the tunnel ${URL} (see ${TUNNEL_LOG})"
code="$(curl -s -m 30 -o /dev/null -w '%{http_code}' "${URL}/v1/models" || true)"
[[ "${code}" == 401 ]] || die "an unauthenticated request through the tunnel got HTTP ${code}, not 401"
log "tunnel ${URL} -> relay 127.0.0.1:${RELAY_PORT} -> 127.0.0.1:${PORT} (bearer key required, verified end to end)"

# ---- 3. pier ----
N_TASKS="${N_TASKS_EXPECTED}"
PIER_ARGS=(run -p "${DATASET_DIR}" -e modal -a "${AGENT}" -m "openai/${TAG}" --ak "reasoning_effort=${EFFORT}" --ak "version=${AGENT_VERSION}"
  -k "${ATTEMPTS}" -n "${CONC}" -r "${RETRIES}" -o "${OUT}/jobs" --job-name "${JOB}" -y -q)
[[ "${MODEL_CLASS}" != auto ]] && PIER_ARGS+=(--ak "model_class=${MODEL_CLASS}")
if [[ "${LIMIT}" -gt 0 ]]; then PIER_ARGS+=(-l "${LIMIT}"); N_TASKS="${LIMIT}"; fi
if [[ -n "${TASKS}" ]]; then IFS=',' read -ra TL <<< "${TASKS}"; for t in "${TL[@]}"; do PIER_ARGS+=(-i "${t}"); done; N_TASKS=0; fi
"${PY}" -I - "${SERVE_META}" "${RUN_META}" "${DATASET_NAME}" "${DATASET_DIR}" "${AGENT}" "${AGENT_VERSION}" "${MODEL_CLASS}" "${EFFORT}" "${ATTEMPTS}" "${CONC}" "${LIMIT}" "${TASKS}" "${URL}" "${N_TASKS}" "${JOB_DIR}" "${RETRIES}" "${RELAY_PORT}" <<'PY'
import json, sys
from datetime import datetime, timezone
serve, out, dataset, dataset_dir, agent, agent_version, model_class, effort, attempts, conc, limit, tasks, url, n_tasks, job_dir, retries, relay_port = sys.argv[1:18]
m = json.load(open(serve))
m.update({"dataset": dataset, "dataset_dir": dataset_dir, "agent": agent, "agent_version": agent_version, "model_class": model_class, "effort": effort,
          "attempts": int(attempts), "concurrency": int(conc), "limit": int(limit), "retries": int(retries),
          "tasks": tasks or None, "n_tasks_expected": int(n_tasks), "tunnel_host": url.split("//", 1)[-1], "job_dir": job_dir,
          "transport": {"path": "cloudflared quick tunnel -> keepalive_relay.py -> vLLM", "relay_port": int(relay_port), "relay_commit_after_s": 85, "relay_keepalive_s": 30},
          "run_started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
json.dump(m, open(out, "w"), indent=1)
PY
log "pier ${PIER_ARGS[*]} (log ${PIER_LOG}; OPENAI_BASE_URL=${URL}/v1)"
# the real keys never reach pier or the sandboxes; the throwaway server key is the only credential they get
OPENAI_API_KEY="${DS_MODEL_API_KEY}" OPENAI_BASE_URL="${URL}/v1" OPENAI_API_BASE="${URL}/v1" \
  env -u ANTHROPIC_API_KEY -u OPENROUTER_API_KEY -u HF_TOKEN -u ANTHROPIC_BASE_URL -u MSWEA_API_KEY \
  "${PIER}" "${PIER_ARGS[@]}" > "${PIER_LOG}" 2>&1 < /dev/null &
PIER_PID=$!
wait "${PIER_PID}" && prc=0 || prc=$?
PIER_PID=""
log "pier finished (rc=${prc}); job ${JOB_DIR}"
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
