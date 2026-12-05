#!/usr/bin/env bash
# Three-adapter study: unattended, idempotent driver (run it from the main checkout, appending to its log):
#
#   cd /workspace/qwen4-35b-3a-looped && setsid nohup scripts/run_adapter_study.sh all >> /dev/shm/logs/adapter_study/driver.log 2>&1 < /dev/null &
#
# Phases (each skips work whose outputs already exist, judged from the stage's own files, and stops on a failed gate):
#   data   wait for the Qwen3.8-Max (0902) teacher (scripts/distill_teacher_traces.py writes `finished_utc` into its manifest),
#          build the SFT pool from its traces with scripts/build_qwen4_sft_dataset.py into ${DATA}, copy the
#          execution-verifiable RL prompt pool (rlvr_pool.jsonl: prompts + unit tests, no model output) next to it.
#   sft    the three adapters' SFT chains concurrently, two NCCL ranks each, through scripts/run_v3_recipe.sh:
#            control  control-2k -> control-4k   (RECIPE_EXTRA_SFT=--train-control-t1 : d=1, inter-pass channel shut)
#            loop_t2  stage1a   -> stage1b       (RECIPE_EXTRA_SFT=--force-passes 2  : every training step at T=2)
#            loop_t3  stage1a   -> stage1b       (RECIPE_EXTRA_SFT=--force-passes 3  : every training step at T=3)
#   post   per adapter, concurrently: Stage 2 rollouts (vLLM in the grader sandbox; LLM judge verdict = reward,
#          execution verdicts logged beside) -> GSPO update -> v3.1 stop-guard -> FINAL_ADAPTER_READY
#            control  rollouts/update --policy-control-t1 (T=1 policy, forward_control_t1)   stop-guard --train-control-t1
#            loop_t2  rollouts --t2-prob 1.0 (all groups T=2)                                 stop-guard --force-passes 2
#            loop_t3  rollouts --t2-prob 0.0 (all groups T=3)                                 stop-guard --force-passes 3
#   bench  stock + the three arms through bench/run_arm_sweep.sh (gpqa, ref | hb, ab on the arm's two GPUs), then the
#          LLM grading passes: hbgrade once (every responses file), llmgrade per arm.
#   all    data sft post bench        status   print what exists
# Everything else (hyperparameters, data caps, sampling, prompts, seeds) is scripts/run_v3_recipe.sh's unchanged recipe;
# the RECIPE_EXTRA_* flags above are the only differences between the adapters. One engine = one topology throughout.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/opt/vllm/bin/python}"
MODEL_HF="${MODEL_HF:-/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920}"
TEACHER_DIR="${TEACHER_DIR:-/dev/shm/data/teacher_traces}"
POOL_SRC="${POOL_SRC:-/dev/shm/data/v3_bugopt/rlvr_pool.jsonl}"
DATA="${DATA:-/dev/shm/data/v3_teacher}"
RUNS_BASE="${RUNS_BASE:-/dev/shm/runs/adapter_study}"
LOGS_BASE="${LOGS_BASE:-/dev/shm/logs/adapter_study}"
BENCH="${BENCH:-/dev/shm/bench/adapter_study}"
ADAPTERS="${ADAPTERS:-${ROOT}/results/adapters_study}"
JUDGE_WORKERS="${JUDGE_WORKERS:-48}"
MIN_THINK_ROWS="${MIN_THINK_ROWS:-3500}"      # teacher sanity floor: thinking traces kept (of 4,632 prompts)
# GPU plan (8 GPUs): each adapter owns one pair for SFT ranks, rollout shards, the update (first GPU) and the
# stop-guard ranks, and later for its benchmark sweeps; the stock arm's sweeps use 6,7 (started while the adapters train).
declare -A GPUS=([control]="${GPUS_CONTROL:-0,1}" [loop_t2]="${GPUS_T2:-2,3}" [loop_t3]="${GPUS_T3:-4,5}" [stock]="${GPUS_STOCK:-6,7}")
declare -A NCCL_BASE=([control]=29500 [loop_t2]=30500 [loop_t3]=31500)
declare -A PORT=([control]=8001 [loop_t2]=8002 [loop_t3]=8003 [stock]=8007)
ARMS=(control loop_t2 loop_t3)
export HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
mkdir -p "${LOGS_BASE}" "${RUNS_BASE}" "${ADAPTERS}"

log() { echo "[study] $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
die() { log "ERROR: $*"; exit 1; }

# ---------------------------------------------------------------------------------------------- per-adapter settings
extra_sft()      { case "$1" in control) echo "--train-control-t1" ;; loop_t2) echo "--force-passes 2" ;; loop_t3) echo "--force-passes 3" ;; esac; }
extra_rollouts() { local j="--judge llm --judge-workers ${JUDGE_WORKERS} --api-key-stdin"
                   case "$1" in control) echo "--policy-control-t1 ${j}" ;; loop_t2) echo "--t2-prob 1.0 ${j}" ;; loop_t3) echo "--t2-prob 0.0 ${j}" ;; esac; }
extra_update()   { case "$1" in control) echo "--policy-control-t1" ;; *) echo "" ;; esac; }
sft_ckpt()       { case "$1" in control) echo "${RUNS_BASE}/control/control_t1_4k/ckpt_600.safetensors" ;; *) echo "${RUNS_BASE}/$1/stage1b_4k/ckpt_600.safetensors" ;; esac; }
final_ckpt()     { echo "${RUNS_BASE}/$1/v31_stopguard/ckpt_200.safetensors"; }
arm_spec()       { case "$1" in stock) echo "stock|stock|1|none" ;; control) echo "control_t1|control|1|$(final_ckpt control)" ;;
                   loop_t2) echo "loop_t2|looped|2|$(final_ckpt loop_t2)" ;; loop_t3) echo "loop_t3|looped|3|$(final_ckpt loop_t3)" ;; esac; }
first_gpu()      { echo "${GPUS[$1]%%,*}"; }
second_gpu()     { echo "${GPUS[$1]##*,}"; }

# ---------------------------------------------------------------------------------------------- helpers
wait_for() {  # wait_for <test-command...> ; reports every 10 min
  local last=-600
  until "$@"; do
    if (( SECONDS - last >= 600 )); then log "waiting: $*"; last=${SECONDS}; fi
    sleep 60
  done
}
gpus_idle() {  # gpus_idle "0,1" <timeout_s>: every listed GPU holds < 2 GB
  local gpus="$1" timeout="$2" start=${SECONDS} g used busy fails=0 last=-600
  while true; do
    busy=""
    for g in ${gpus//,/ }; do
      used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${g}" 2>/dev/null | tr -d ' ' || true)"
      if [[ ! "${used}" =~ ^[0-9]+$ ]]; then fails=$((fails + 1)); (( fails < 10 )) || die "cannot read GPU ${g} memory"; busy="${busy} ${g}(unreadable)"; continue; fi
      fails=0; (( used < 2048 )) || busy="${busy} ${g}(${used}MiB)"
    done
    [[ -z "${busy}" ]] && return 0
    (( SECONDS - start < timeout )) || die "GPUs still busy after ${timeout}s:${busy}"
    if (( SECONDS - last >= 600 )); then log "GPUs busy:${busy}; waiting"; last=${SECONDS}; fi
    sleep 30
  done
}
assert_finite() {  # every tensor of an adapter finite (CPU, seconds)
  "${PY}" -I - "$1" <<'PY' || die "non-finite values in $1"
import sys, torch
from safetensors.torch import load_file
bad = [k for k, v in load_file(sys.argv[1], device="cpu").items() if not torch.isfinite(v.float()).all()]
print(f"[finite] {sys.argv[1]}: " + ("all tensors finite" if not bad else "NON-FINITE tensors: " + ", ".join(bad[:5])))
sys.exit(1 if bad else 0)
PY
}
secure() {  # secure <adapter> <stage> <ckpt base> -> ${ADAPTERS}/<adapter>__<stage>__<base>.{safetensors,json} (never git-added)
  local a="$1" stage="$2" base="$3" ext src dst
  src="${RUNS_BASE}/${a}/${stage}/${base}"; dst="${ADAPTERS}/${a}__${stage}__${base}"
  for ext in safetensors json; do [[ -f "${src}.${ext}" ]] || die "cannot secure ${src}.${ext}: missing"; done
  assert_finite "${src}.safetensors"
  for ext in safetensors json; do
    if ! cmp -s "${src}.${ext}" "${dst}.${ext}"; then cp -f "${src}.${ext}" "${dst}.${ext}.tmp" && mv -f "${dst}.${ext}.tmp" "${dst}.${ext}"; log "${a}: secured ${dst}.${ext}"; fi
  done
}
stage_complete() {  # stage_complete <stage dir> <step>: final checkpoint + sidecar, and the trainer removed its resume state (only after the last step)
  [[ -f "$1/ckpt_$2.safetensors" && -f "$1/ckpt_$2.json" && ! -f "$1/_resume_state.safetensors" ]]
}
val_gate() {  # val_gate <adapter> <stage dir> first|warm  (held-out NLL, nats/token, from the trainer's val.jsonl)
  local a="$1" dir="$2" start="$3"
  "${PY}" -I - "${dir}/val.jsonl" "${a}" "${start}" <<'PY'
import json, math, sys
path, adapter, start = sys.argv[1:4]
rows = [json.loads(l) for l in open(path, encoding="utf-8").read().split("\n") if l.strip()]
if len(rows) < 2:
    sys.exit(f"[gate] {path}: {len(rows)} row(s); need the step-0 row and at least one later validation")
first, last = rows[0], rows[-1]
ref = float(first["nll_d1"])
vals = {k: float(last[k]) for k in ("nll_d1", "nll_t2", "nll_t3")}
if not all(math.isfinite(v) for v in list(vals.values()) + [ref]):
    sys.exit(f"[gate] {path} FAILED: non-finite validation values {last}")
if start == "first" and not (float(first["nll_t2"]) == float(first["nll_t3"]) == ref):
    sys.exit(f"[gate] {path}: step-0 row is not the identity adapter although the stage is a first stage")
key = {"control": "nll_d1", "loop_t2": "nll_t2", "loop_t3": "nll_t3"}[adapter]
own = vals[key]
print(f"[gate] {path} step {last['step']}: step-0 nll_d1 {ref:.5f} ({'stock' if start == 'first' else 'warm start'}) | "
      f"nll_d1 {vals['nll_d1']:.5f} nll_t2 {vals['nll_t2']:.5f} nll_t3 {vals['nll_t3']:.5f} | own depth {key} = {own:.5f}")
problems = []
if not (own < ref): problems.append(f"{key} {own:.5f} >= step-0 nll_d1 {ref:.5f}: the stage did not improve on its start")
if adapter != "control" and not (own < vals["nll_d1"]): problems.append(f"{key} {own:.5f} >= nll_d1 {vals['nll_d1']:.5f}: the loop is not beating its own single pass")
if problems:
    sys.exit(f"[gate] {path} FAILED: " + "; ".join(problems))
print(f"[gate] {path}: PASS")
PY
}
recipe() {  # recipe <adapter> <stage> [args...]: scripts/run_v3_recipe.sh with this adapter's RUNS/LOGS/GPUs and RECIPE_EXTRA_* flags
  local a="$1" stage="$2"; shift 2
  log "${a}: recipe '${stage}' $* on GPUs ${GPUS[$a]} (extra sft='$(extra_sft "$a")' rollouts='$(extra_rollouts "$a")' update='$(extra_update "$a")')"
  ( cd "${ROOT}" && RUNS="${RUNS_BASE}/${a}" LOGS="${LOGS_BASE}/${a}" DATA="${DATA}" GPUS="${GPUS[$a]}" NCCL_PORT_BASE="${NCCL_BASE[$a]}" \
      RECIPE_EXTRA_SFT="$(extra_sft "$a")" RECIPE_EXTRA_ROLLOUTS="$(extra_rollouts "$a")" RECIPE_EXTRA_UPDATE="$(extra_update "$a")" \
      "${ROOT}/scripts/run_v3_recipe.sh" "${stage}" "$@" ) >> "${LOGS_BASE}/${a}/recipe.log" 2>&1 \
    || die "${a}: recipe stage '${stage}' failed (see ${LOGS_BASE}/${a}/recipe.log)"
}
recipe_with_key() {  # like recipe, with the OpenRouter key on the recipe's stdin (train_v3_rlvr.py --api-key-stdin); never in env or argv
  local a="$1" stage="$2"; shift 2
  log "${a}: recipe '${stage}' $* on GPUs ${GPUS[$a]} with the OpenRouter key on stdin (extra rollouts='$(extra_rollouts "$a")')"
  ( cd "${ROOT}" && . scripts/openrouter_env.sh && printf '%s\n' "${OPENROUTER_API_KEY}" | env -u OPENROUTER_API_KEY \
      RUNS="${RUNS_BASE}/${a}" LOGS="${LOGS_BASE}/${a}" DATA="${DATA}" GPUS="${GPUS[$a]}" NCCL_PORT_BASE="${NCCL_BASE[$a]}" \
      RECIPE_EXTRA_SFT="$(extra_sft "$a")" RECIPE_EXTRA_ROLLOUTS="$(extra_rollouts "$a")" RECIPE_EXTRA_UPDATE="$(extra_update "$a")" \
      "${ROOT}/scripts/run_v3_recipe.sh" "${stage}" "$@" ) >> "${LOGS_BASE}/${a}/recipe.log" 2>&1 \
    || die "${a}: recipe stage '${stage}' failed (see ${LOGS_BASE}/${a}/recipe.log)"
}

# ---------------------------------------------------------------------------------------------- data
teacher_complete() {
  [[ -s "${TEACHER_DIR}/traces.jsonl" && -f "${TEACHER_DIR}/manifest.json" ]] || return 1
  "${PY}" -I - "${TEACHER_DIR}/manifest.json" "${MIN_THINK_ROWS}" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
ok = "finished_utc" in m and int(m.get("rows_on_disk", {}).get("think", 0)) >= int(sys.argv[2])
sys.exit(0 if ok else 1)
PY
}
data_complete() { [[ -f "${DATA}/manifest.json" && -s "${DATA}/sft_train_2k.jsonl" && -s "${DATA}/sft_train_4k_curated.jsonl" && -s "${DATA}/rlvr_pool.jsonl" && -f "${DATA}/DATA_READY" ]]; }
phase_data() {
  if data_complete; then log "data: ${DATA} complete; skipping"; return 0; fi
  wait_for teacher_complete
  log "data: teacher finished: $("${PY}" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print(json.dumps({k:m.get(k) for k in ("finished_utc","rows_on_disk","kept_this_run","rejected_this_run","api")}))' "${TEACHER_DIR}/manifest.json")"
  ! pgrep -f "distill_teacher_trace[s].py" >/dev/null || die "data: a teacher process is still running although its manifest says finished"
  mkdir -p "${DATA}"
  log "data: building the SFT pool from ${TEACHER_DIR}/traces.jsonl -> ${DATA} (scripts/build_qwen4_sft_dataset.py, default caps, seed 42)"
  ( cd "${ROOT}" && "${PY}" -u scripts/build_qwen4_sft_dataset.py --traces "${TEACHER_DIR}/traces.jsonl" --model-dir "${MODEL_HF}" --out-dir "${DATA}" \
      --min-tokens 120 --max-tokens 6000 --exec-trace-frac 0.20 --max-prog-bug 250 --max-prog-opt 250 --workers 8 --seed 42 ) > "${LOGS_BASE}/build_sft_dataset.log" 2>&1 \
    || die "data: SFT pool build failed (see ${LOGS_BASE}/build_sft_dataset.log)"
  cp -f "${POOL_SRC}" "${DATA}/rlvr_pool.jsonl.tmp" && mv -f "${DATA}/rlvr_pool.jsonl.tmp" "${DATA}/rlvr_pool.jsonl"
  cp -f "${TEACHER_DIR}/manifest.json" "${DATA}/teacher_manifest.json"
  ( cd "${DATA}" && sha256sum sft_train_2k.jsonl sft_train_4k_curated.jsonl rlvr_pool.jsonl > SHA256SUMS )
  chown -R grader:grader "${DATA}"
  touch "${DATA}/DATA_READY"
  log "data: $(wc -l < "${DATA}/sft_train_2k.jsonl") rows (2k) / $(wc -l < "${DATA}/sft_train_4k_curated.jsonl") rows (4k curated); manifest: $(tr -d '\n' < "${DATA}/manifest.json" | cut -c1-400)"
}

# ---------------------------------------------------------------------------------------------- sft
sft_chain() {  # one adapter's SFT chain (runs as a background job of phase_sft)
  local a="$1" runs="${RUNS_BASE}/$1"
  mkdir -p "${runs}" "${LOGS_BASE}/${a}"
  case "${a}" in
    control)
      if stage_complete "${runs}/control_t1_2k" 600; then log "${a}: control_t1_2k complete"; else gpus_idle "${GPUS[$a]}" 7200; recipe "${a}" control-2k; fi
      stage_complete "${runs}/control_t1_2k" 600 || die "${a}: control_t1_2k did not finish"
      val_gate "${a}" "${runs}/control_t1_2k" first; secure "${a}" control_t1_2k ckpt_600
      if stage_complete "${runs}/control_t1_4k" 600; then log "${a}: control_t1_4k complete"; else gpus_idle "${GPUS[$a]}" 7200; recipe "${a}" control-4k; fi
      stage_complete "${runs}/control_t1_4k" 600 || die "${a}: control_t1_4k did not finish"
      val_gate "${a}" "${runs}/control_t1_4k" warm; secure "${a}" control_t1_4k ckpt_600 ;;
    loop_t2|loop_t3)
      if stage_complete "${runs}/stage1a_2k" 600; then log "${a}: stage1a_2k complete"; else gpus_idle "${GPUS[$a]}" 7200; recipe "${a}" stage1a; fi
      stage_complete "${runs}/stage1a_2k" 600 || die "${a}: stage1a_2k did not finish"
      val_gate "${a}" "${runs}/stage1a_2k" first; secure "${a}" stage1a_2k ckpt_600
      if stage_complete "${runs}/stage1b_4k" 600; then log "${a}: stage1b_4k complete"; else gpus_idle "${GPUS[$a]}" 7200; recipe "${a}" stage1b; fi
      stage_complete "${runs}/stage1b_4k" 600 || die "${a}: stage1b_4k did not finish"
      val_gate "${a}" "${runs}/stage1b_4k" warm; secure "${a}" stage1b_4k ckpt_600 ;;
  esac
  touch "$(dirname "$(sft_ckpt "${a}")")/SFT_ADAPTER_READY"
  log "${a}: SFT adapter ready: $(sft_ckpt "${a}")"
}
phase_sft() {
  data_complete || die "sft: ${DATA} is not complete (run the data phase first)"
  local a pids=() rc=0
  for a in "${ARMS[@]}"; do sft_chain "${a}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "${p}" || rc=1; done
  (( rc == 0 )) || die "sft: at least one adapter chain failed (see ${LOGS_BASE}/<adapter>/recipe.log)"
  log "sft: all three SFT adapters ready"
}

# ---------------------------------------------------------------------------------------------- post (RL + stop-guard)
rollouts_complete() {  # rollouts_complete <stage2 dir> <rollouts log>
  [[ -s "$1/rollouts_verified.jsonl" && -f "$1/judge_summary.json" ]] || return 1
  grep -q "Saved .* verified GSPO trajectories" "$2" 2>/dev/null
}
post_chain() {
  local a="$1" runs="${RUNS_BASE}/$1" sft out roll rlog final2 sgd mixed
  sft="$(sft_ckpt "${a}")"; out="${runs}/stage2_rlvr"; roll="${out}/rollouts_verified.jsonl"; rlog="${LOGS_BASE}/${a}/stage2_rlvr_rollouts.log"
  [[ -f "${sft}" && -f "$(dirname "${sft}")/SFT_ADAPTER_READY" ]] || die "${a}: SFT adapter not ready (${sft})"
  # 1. rollouts (LLM judge = reward). train_v3_rlvr.py reuses an existing rollouts file > 4 KB, so an incomplete one is moved aside.
  if rollouts_complete "${out}" "${rlog}"; then log "${a}: rollouts present; skipping"; else
    [[ -e "${roll}" ]] && { mv -f "${roll}" "${roll}.partial.$(date -u +%Y%m%dT%H%M%SZ)"; log "${a}: moved an incomplete rollouts file aside"; }
    gpus_idle "${GPUS[$a]}" 7200; recipe_with_key "${a}" rlvr-rollouts "${sft}"
  fi
  rollouts_complete "${out}" "${rlog}" || die "${a}: rollouts finished but ${roll} / judge_summary.json / the Saved line is missing"
  mixed="$(grep -o "[0-9]* mixed groups" "${rlog}" | tail -n 1 | awk '{print $1}' || true)"
  [[ "${mixed}" =~ ^[0-9]+$ ]] || die "${a}: could not read the number of mixed (pass/fail) groups from ${rlog}"
  (( mixed > 0 )) || die "${a}: no mixed (pass/fail) groups -- GSPO has no advantage signal"
  log "${a}: rollouts: $(wc -l < "${roll}") trajectories, ${mixed} mixed groups; judge: $("${PY}" -I -c 'import json,sys; j=json.load(open(sys.argv[1])); print(json.dumps({k:j.get(k) for k in ("graded","agreement_rate","exec_fallback","unparsed","precheck_fail","model","provider","effort")}))' "${out}/judge_summary.json")"
  "${PY}" -I - "${out}/judge_summary.json" "${ROOT}/scripts" <<'PY' || die "${a}: judge summary rejects the rollouts"
import json, sys
sys.path.insert(0, sys.argv[2])
from openrouter_client import JUDGE_EFFORT, JUDGE_MODEL, JUDGE_PROVIDER  # the study's pinned teacher / judge / grader
j = json.load(open(sys.argv[1]))
assert j.get("graded", 0) > 0, "judge graded nothing"
assert j.get("exec_fallback", 0) == 0, f"{j['exec_fallback']} verdicts fell back to execution (API failures)"
assert (j.get("model"), j.get("provider"), j.get("effort")) == (JUDGE_MODEL, JUDGE_PROVIDER, JUDGE_EFFORT), f"judge {j.get('model')} @ {j.get('provider')} effort {j.get('effort')} differs from the pinned {JUDGE_MODEL} @ {JUDGE_PROVIDER} effort {JUDGE_EFFORT}"
PY
  # 2. GSPO update
  final2="${out}/ckpt_final.safetensors"
  if [[ -f "${final2}" && -f "${final2%.safetensors}.json" ]]; then log "${a}: Stage 2 adapter present; skipping update"; else
    gpus_idle "$(first_gpu "${a}")" 7200; recipe "${a}" rlvr-update "${sft}"
  fi
  [[ -f "${final2}" && -f "${final2%.safetensors}.json" ]] || die "${a}: update finished but ${final2} (+ .json) is missing"
  "${PY}" -I - "${out}/rlvr_train.jsonl" <<'PY' || die "${a}: GSPO training log missing or non-finite"
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8").read().split("\n") if l.strip()]
bad = [r["step"] for r in rows if not math.isfinite(float(r["loss"]))]
print(f"[finite] rlvr_train.jsonl: {len(rows)} rows, last step {rows[-1]['step'] if rows else 'none'}, non-finite losses: {bad[:5] if bad else 'none'}")
sys.exit(1 if (bad or not rows) else 0)
PY
  secure "${a}" stage2_rlvr ckpt_final
  # 3. v3.1 stop-guard (200 steps of the Stage 1B configuration + --lam-stop 0.50, continued from the Stage 2 adapter)
  sgd="${runs}/v31_stopguard"
  if stage_complete "${sgd}" 200; then log "${a}: stop-guard adapter present; skipping"; else gpus_idle "${GPUS[$a]}" 7200; recipe "${a}" stopguard "${final2}"; fi
  stage_complete "${sgd}" 200 || die "${a}: stop-guard did not finish"
  val_gate "${a}" "${sgd}" warm; secure "${a}" v31_stopguard ckpt_200
  touch "${sgd}/FINAL_ADAPTER_READY"
  log "${a}: FINAL adapter ready: $(final_ckpt "${a}")"
}
phase_post() {
  local a pids=() rc=0
  for a in "${ARMS[@]}"; do post_chain "${a}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "${p}" || rc=1; done
  (( rc == 0 )) || die "post: at least one adapter chain failed (see ${LOGS_BASE}/<adapter>/recipe.log)"
  log "post: all three final adapters ready"
}

# ---------------------------------------------------------------------------------------------- bench
sweep() {  # sweep <arm> <gpu> <steps> [extra sweep args]
  local a="$1" gpu="$2" steps="$3"; shift 3
  ( cd "${ROOT}" && BENCH="${BENCH}" LOGS="${LOGS_BASE}" LOCKS=/dev/shm/locks JUDGE_WORKERS="${JUDGE_WORKERS}" \
      bench/run_arm_sweep.sh --arm "$(arm_spec "${a}")" --gpu "${gpu}" --port "${PORT[$a]}" --steps "${steps}" "$@" ) >> "${LOGS_BASE}/sweep_${a}_${steps//,/_}.log" 2>&1 \
    || die "bench: sweep ${a} ${steps} failed (see ${LOGS_BASE}/sweep_${a}_${steps//,/_}.log)"
}
bench_arm() {  # the arm's two sweeps on its two GPUs (adapters wait for their FINAL_ADAPTER_READY marker)
  local a="$1" wait_args=() pids=() rc=0
  [[ "${a}" == stock ]] || wait_args=(--wait-file "$(dirname "$(final_ckpt "${a}")")/FINAL_ADAPTER_READY")
  sweep "${a}" "$(first_gpu "${a}")" gpqa,ref "${wait_args[@]}" & pids+=($!)
  sweep "${a}" "$(second_gpu "${a}")" hb,ab "${wait_args[@]}" & pids+=($!)
  for p in "${pids[@]}"; do wait "${p}" || rc=1; done
  (( rc == 0 )) || die "bench: ${a} sweeps failed"
  log "bench: ${a} generation benchmarks done"
}
phase_bench() {
  local a pids=() rc=0
  for a in stock "${ARMS[@]}"; do bench_arm "${a}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "${p}" || rc=1; done
  (( rc == 0 )) || die "bench: at least one arm failed"
  log "bench: LLM grading passes (HealthBench rubrics once over every responses file; answer extraction per arm)"
  sweep stock "$(first_gpu stock)" hbgrade
  for a in stock "${ARMS[@]}"; do sweep "${a}" "$(first_gpu "${a}")" llmgrade; done
  log "bench: ALL DONE -> summarise with scripts/make_results.py"
}

# ---------------------------------------------------------------------------------------------- status
phase_status() {
  local a d
  echo "teacher: $( teacher_complete && echo complete || echo "not finished ($( [[ -f "${TEACHER_DIR}/traces.jsonl" ]] && wc -l < "${TEACHER_DIR}/traces.jsonl" || echo 0 ) trace rows on disk)")"
  echo "data:    $( data_complete && echo complete || echo missing) (${DATA})"
  for a in "${ARMS[@]}"; do
    for d in control_t1_2k control_t1_4k stage1a_2k stage1b_4k stage2_rlvr v31_stopguard; do
      [[ -d "${RUNS_BASE}/${a}/${d}" ]] || continue
      case "${d}" in stage2_rlvr) s="rollouts=$( [[ -f ${RUNS_BASE}/${a}/${d}/rollouts_verified.jsonl ]] && echo yes || echo no) update=$( [[ -f ${RUNS_BASE}/${a}/${d}/ckpt_final.safetensors ]] && echo yes || echo no)" ;;
        v31_stopguard) s="$( stage_complete "${RUNS_BASE}/${a}/${d}" 200 && echo complete || echo running/missing) final_marker=$( [[ -f ${RUNS_BASE}/${a}/${d}/FINAL_ADAPTER_READY ]] && echo yes || echo no)" ;;
        *) s="$( stage_complete "${RUNS_BASE}/${a}/${d}" 600 && echo complete || echo running/missing)" ;; esac
      echo "${a}/${d}: ${s}"
    done
  done
  for a in stock "${ARMS[@]}"; do
    echo "bench ${a}: gpqa=$( [[ -f ${BENCH}/${a/control/control_t1}/gpqa_diamond/gpqa_diamond_${a/control/control_t1}.summary.json ]] && echo yes || echo no) ref=$(ls "${BENCH}/${a/control/control_t1}/ref_suites/"*.summary.json 2>/dev/null | wc -l)/9 hb=$( [[ -f ${BENCH}/healthbench/healthbench_pro_${a/control/control_t1}.responses.jsonl ]] && echo yes || echo no) hbgrade=$( [[ -f ${BENCH}/healthbench/healthbench_pro_${a/control/control_t1}.summary.json ]] && echo yes || echo no) ab=$( [[ -f ${BENCH}/${a/control/control_t1}/automationbench/automationbench_${a/control/control_t1}.summary.json ]] && echo yes || echo no) llmgrade=$(ls "${BENCH}/${a/control/control_t1}"/*/*.llm_summary.json 2>/dev/null | wc -l)/4"
  done
}

case "${1:-}" in
  data) phase_data ;;
  sft) phase_sft ;;
  post) phase_post ;;
  bench) phase_bench ;;
  all)
    exec 9>"${RUNS_BASE}/.study.lock"; flock -n 9 || die "another run_adapter_study.sh holds ${RUNS_BASE}/.study.lock"
    log "root ${ROOT}; data ${DATA}; runs ${RUNS_BASE}; bench ${BENCH}; adapters -> ${ADAPTERS}; GPUs control=${GPUS[control]} loop_t2=${GPUS[loop_t2]} loop_t3=${GPUS[loop_t3]} stock=${GPUS[stock]}"
    phase_data; phase_sft; phase_post; phase_bench ;;
  status) phase_status ;;
  *) echo "usage: $0 <data|sft|post|bench|all|status>"; exit 2 ;;
esac
