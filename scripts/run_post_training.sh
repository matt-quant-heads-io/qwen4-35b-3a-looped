#!/usr/bin/env bash
# Post-SFT chain of the v3 / v3.1 recipe (resume_from_here.md §4.3-4.8), unattended:
#
#   wait for Stage 1B (looped) and the control arm  ->  stage gates (val.jsonl)  ->  secure the SFT adapters
#   ->  Stage 2 rollouts (vLLM workers in the grader sandbox)  ->  GSPO update  ->  v3.1 stop-guard
#   ->  checkpoint smoke gate (8 GPQA items at T=2)  ->  FINAL_ADAPTER_READY marker  ->  MTP drafter
#   ->  secure the final adapters.
#
# Every stage is skipped when its output already exists -- judged from the stage's own files, never from
# this script's log -- so the script can simply be re-run after a failure; a failed gate stops the chain
# with a message (nothing is retried or re-tuned automatically). Stages run through
# scripts/run_v3_recipe.sh with its recipe settings unchanged; only the GPU lists are chosen here
# (defaults: rollouts on 0-3 once both trainings have exited, update 0, stop-guard 0,1, smoke 1, MTP 0).
# Run it from the main checkout (the vendored data symlinks live there), APPENDING to its log:
#
#   cd /workspace/qwen4-35b-3a-looped && export HF_HOME=/dev/shm/hf
#   setsid nohup scripts/run_post_training.sh >> /dev/shm/logs/post_training.log 2>&1 < /dev/null &
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNS="${RUNS:-/dev/shm/runs/v3_recipe}"
LOGS="${LOGS:-/dev/shm/logs}"
BENCH="${BENCH:-/dev/shm/bench}"
ADAPTERS="${ADAPTERS:-${ROOT}/results/adapters}"
PY="${PY:-/opt/vllm/bin/python}"
ROLLOUT_GPUS="${ROLLOUT_GPUS:-0,1,2,3}"
UPDATE_GPU="${UPDATE_GPU:-0}"
STOPGUARD_GPUS="${STOPGUARD_GPUS:-0,1}"
SMOKE_GPU="${SMOKE_GPU:-1}"
MTP_GPU="${MTP_GPU:-0}"
export HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1   # handoff §7: the HF cache lives on /dev/shm, never the root disk
export RUNS LOGS
mkdir -p "${LOGS}" "${ADAPTERS}"

log() { echo "[post] $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
die() { log "ERROR: $*"; exit 1; }

# One chain at a time: a second instance would relaunch stages.
exec 9>"${RUNS}/.post_training.lock"
flock -n 9 || die "another run_post_training.sh holds ${RUNS}/.post_training.lock"

# Wait until the LAST "[recipe] <stage> done|FAILED" line of the chain log (scripts/run_v3_recipe.sh
# launch_sft prints exactly one of them when all ranks have exited) says done and the checkpoint exists.
# A FAILED line followed by a later done line (a relaunch appended to the same log) is fine. A stage whose
# rank-0 log has been silent for 30 min with no trainer process alive died without a FAILED line (killed
# rank, NCCL hang): stop with a message instead of waiting forever.
wait_for_stage() {  # wait_for_stage <stage> <chain_log> <ckpt>
  local stage="$1" chain_log="$2" ckpt="$3" last_report=-600
  local verdict step r0
  r0="${LOGS}/${stage}_r0.log"
  while true; do
    verdict="$(grep -E "^\[recipe\] ${stage} (done|FAILED)" "${chain_log}" 2>/dev/null | tail -n 1 || true)"
    case "${verdict}" in
      *" done")
        [[ -f "${ckpt}" ]] || die "${stage} reported done but ${ckpt} is missing"
        log "${stage} done (${ckpt})"
        return 0 ;;
      *FAILED*)
        die "${stage} FAILED (${verdict}); relaunch ONLY that stage's recipe command from resume_from_here.md §3/§4 (scripts/run_v3_recipe.sh <stage>, appending '>> ${chain_log} 2>&1'; the trainer auto-resumes from its _resume_state), then re-run this script" ;;
    esac
    if [[ -f "${r0}" ]] && (( $(date +%s) - $(stat -c %Y "${r0}") > 1800 )) && ! pgrep -f "train_flash_loop.py .*--out ${RUNS}/${stage}\$" >/dev/null; then
      die "${stage}: ${r0} has not changed for 30 min and no trainer for it is running, yet ${chain_log} has no done/FAILED line for it; relaunch the stage (auto-resume) and re-run this script"
    fi
    if (( SECONDS - last_report >= 600 )); then
      step="$(grep -E '^step ' "${r0}" 2>/dev/null | tail -n 1 | awk '{print $2}' || true)"
      log "waiting for ${stage} (last logged step: ${step:-none})"
      last_report=${SECONDS}
    fi
    sleep 60
  done
}

# Gates on <stage>/val.jsonl (held-out NLL, nats/token; train_flash_loop.py validates at step 0, every
# 150 steps and at the final step). The step-0 row is the STOCK model only for a stage that starts from the
# zero-initialised adapter (first|stock: stage1a_2k, control_t1_2k); a warm-started stage (warm:
# stage1b_4k, control_t1_4k, v31_stopguard) validates the previous adapter at step 0, and the 4k stages
# use a different held-out set than the 2k stages, so their numbers are not comparable with 0.34566.
#   looped:  nll_t2 < nll_d1, nll_t3 < nll_d1, state_gain_t3 > 0 on the last row (handoff §7), and
#            nll_t3 < step-0 nll_d1 (the stage improved on its own start / on stock)
#   control: last-row nll_d1 < step-0 nll_d1 (stock for control_t1_2k, the 2k control adapter for control_t1_4k)
val_gate() {  # val_gate <stage> looped|control first|warm
  local stage="$1" kind="$2" start="$3"
  "${PY}" -I - "${RUNS}/${stage}/val.jsonl" "${stage}" "${kind}" "${start}" <<'PY'
import json, math, sys
path, stage, kind, start = sys.argv[1:5]
rows = [json.loads(l) for l in open(path, encoding="utf-8").read().split("\n") if l.strip()]
if len(rows) < 2:
    sys.exit(f"[gate] {stage}: val.jsonl has {len(rows)} row(s); need the step-0 row and at least one later validation")
first, last = rows[0], rows[-1]
ref = float(first["nll_d1"])
ref_name = "stock" if start == "first" else "warm start"
if start == "first" and not (float(first["nll_t2"]) == float(first["nll_t3"]) == ref):
    sys.exit(f"[gate] {stage}: step-0 row is not the identity adapter (nll_d1/t2/t3 differ) although the stage is declared a first stage")
d1, t2, t3, gain = (float(last[k]) for k in ("nll_d1", "nll_t2", "nll_t3", "state_gain_t3"))
if not all(math.isfinite(v) for v in (ref, d1, t2, t3, gain)):
    sys.exit(f"[gate] {stage} FAILED: non-finite validation values in the last row {last}")
print(f"[gate] {stage} step {last['step']}: step-0 nll_d1 {ref:.5f} ({ref_name}) | nll_d1 {d1:.5f} | nll_t2 {t2:.5f} | nll_t3 {t3:.5f} | state_gain_t3 {gain:.5f}")
problems = []
if kind == "looped":
    if not (t3 < d1): problems.append("nll_t3 >= nll_d1")
    if not (t2 < d1): problems.append("nll_t2 >= nll_d1")
    if not (gain > 0): problems.append("state_gain_t3 <= 0")
    if not (t3 < ref): problems.append(f"nll_t3 >= step-0 nll_d1 ({ref_name})")
else:
    if not (d1 < ref): problems.append(f"nll_d1 >= step-0 nll_d1 ({ref_name}): the control did not improve")
if problems:
    sys.exit(f"[gate] {stage} FAILED: " + "; ".join(problems))
print(f"[gate] {stage}: PASS")
PY
}

# Reporting gate (plan: held-out NLL must order 3x < 2x < control < stock); warns, never stops. Stock is
# only measured on the 2k held-out set (step-0 rows of stage1a_2k / control_t1_2k); the 4k stages
# (stage1b_4k / control_t1_4k) share a different held-out set, so the ordering is checked in two parts.
ordering_gate() {
  "${PY}" -I - "${RUNS}/stage1a_2k/val.jsonl" "${RUNS}/control_t1_2k/val.jsonl" "${RUNS}/stage1b_4k/val.jsonl" "${RUNS}/control_t1_4k/val.jsonl" <<'PY'
import json, sys
def rows(p):
    r = [json.loads(l) for l in open(p, encoding="utf-8").read().split("\n") if l.strip()]
    return r[0], r[-1]
a0, a1 = rows(sys.argv[1]); c0, c1 = rows(sys.argv[2]); b0, b1 = rows(sys.argv[3]); d0, d1 = rows(sys.argv[4])
stock, stock_c = float(a0["nll_d1"]), float(c0["nll_d1"])
t3a, t2a, ctrl_a = float(a1["nll_t3"]), float(a1["nll_t2"]), float(c1["nll_d1"])
t3b, t2b, ctrl_b = float(b1["nll_t3"]), float(b1["nll_t2"]), float(d1["nll_d1"])
ok_2k = t3a < t2a < ctrl_a < stock
ok_4k = t3b < t2b < ctrl_b
print(f"[gate] ordering on the 2k held-out set (Stage 1A step {a1['step']} / control_t1_2k step {c1['step']}; stock = step-0 row {stock:.5f}, control run's step-0 row {stock_c:.5f}): "
      f"T3 {t3a:.5f} < T2 {t2a:.5f} < control {ctrl_a:.5f} < stock {stock:.5f}: {'PASS' if ok_2k else 'NOT SATISFIED'}")
print(f"[gate] ordering on the 4k held-out set (Stage 1B step {b1['step']} / control_t1_4k step {d1['step']}; stock not measured on this set): "
      f"T3 {t3b:.5f} < T2 {t2b:.5f} < control {ctrl_b:.5f}: {'PASS' if ok_4k else 'NOT SATISFIED'}")
if not (ok_2k and ok_4k):
    print("[gate] ordering NOT fully satisfied (reported alongside the scores, per the plan)")
PY
}

gpus_idle() {  # gpus_idle "0,1" <timeout_s>: wait until every listed GPU holds < 2 GB (a previous job / orphan EngineCore)
  local gpus="$1" timeout="$2" start=${SECONDS} g used busy fails=0
  while true; do
    busy=""
    for g in ${gpus//,/ }; do
      used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${g}" 2>/dev/null | tr -d ' ' || true)"
      if [[ ! "${used}" =~ ^[0-9]+$ ]]; then   # transient nvidia-smi failure: retry, never exit silently
        fails=$((fails + 1)); (( fails < 10 )) || die "cannot read GPU ${g} memory (nvidia-smi failed ${fails} times)"
        busy="${busy} ${g}(unreadable)"; continue
      fi
      fails=0
      (( used < 2048 )) || busy="${busy} ${g}(${used}MiB)"
    done
    [[ -z "${busy}" ]] && return 0
    (( SECONDS - start < timeout )) || die "GPUs still busy after ${timeout}s:${busy} -- check for orphan EngineCore / trainer processes"
    sleep 15
  done
}

# Every tensor of an adapter must be finite before it is secured or built upon (the GSPO trainer has no
# finiteness guard; the SFT trainer aborts on a non-finite state). Seconds on the CPU.
assert_finite() {  # assert_finite <file.safetensors>
  "${PY}" -I - "$1" <<'PY' || die "non-finite values in $1"
import sys, torch
from safetensors.torch import load_file
bad = [k for k, v in load_file(sys.argv[1], device="cpu").items() if not torch.isfinite(v.float()).all()]
print(f"[finite] {sys.argv[1]}: " + ("all tensors finite" if not bad else "NON-FINITE tensors: " + ", ".join(bad[:5])))
sys.exit(1 if bad else 0)
PY
}

secure() {  # secure <stage> <ckpt basename> -> results/adapters/<stage>_<basename>.{safetensors,json}
  local stage="$1" base="$2" ext
  local src="${RUNS}/${stage}/${base}" dst="${ADAPTERS}/${stage}_${base}"
  for ext in safetensors json; do
    [[ -f "${src}.${ext}" ]] || die "cannot secure ${src}.${ext}: missing"
  done
  assert_finite "${src}.safetensors"
  for ext in safetensors json; do
    if ! cmp -s "${src}.${ext}" "${dst}.${ext}"; then   # missing or different content (every adapter has the same size)
      cp -f "${src}.${ext}" "${dst}.${ext}.tmp" && mv -f "${dst}.${ext}.tmp" "${dst}.${ext}"
      log "secured ${dst}.${ext} ($(stat -c %s "${dst}.${ext}") bytes)"
    else
      log "secured copy already current: ${dst}.${ext}"
    fi
  done
}

run_recipe() {  # run_recipe <GPUS> <stage> [args...]  (through scripts/run_v3_recipe.sh, unchanged recipe)
  local gpus="$1"; shift
  local stage="$1"
  log "launching recipe stage '${stage}' on GPUs ${gpus}"
  ( cd "${ROOT}" && GPUS="${gpus}" NCCL_PORT_BASE="${NCCL_PORT_BASE:-29500}" "${ROOT}/scripts/run_v3_recipe.sh" "$@" ) || die "recipe stage '${stage}' failed (rc=$?)"
}

# ----------------------------------------------------------------------------- 1. wait for the SFT stages
log "root ${ROOT}; runs ${RUNS}; adapters -> ${ADAPTERS}"
# The control arm finishes first (1,200 short steps); its marker lets the control benchmarks start before Stage 1B ends.
wait_for_stage stage1a_2k "${LOGS}/recipe_looped.log" "${RUNS}/stage1a_2k/ckpt_600.safetensors"
val_gate stage1a_2k looped first
secure stage1a_2k ckpt_600
wait_for_stage control_t1_2k "${LOGS}/recipe_control.log" "${RUNS}/control_t1_2k/ckpt_600.safetensors"
wait_for_stage control_t1_4k "${LOGS}/recipe_control.log" "${RUNS}/control_t1_4k/ckpt_600.safetensors"
val_gate control_t1_2k control first
val_gate control_t1_4k control warm
secure control_t1_2k ckpt_600
secure control_t1_4k ckpt_600
touch "${RUNS}/control_t1_4k/CONTROL_ADAPTER_READY"
log "control adapter ready: ${RUNS}/control_t1_4k/ckpt_600.safetensors (marker CONTROL_ADAPTER_READY)"
wait_for_stage stage1b_4k "${LOGS}/recipe_looped.log" "${RUNS}/stage1b_4k/ckpt_600.safetensors"
val_gate stage1b_4k looped warm
ordering_gate
secure stage1b_4k ckpt_600

# ----------------------------------------------------------------------------- 2. Stage 2 rollouts
ROLL="${RUNS}/stage2_rlvr/rollouts_verified.jsonl"
RLOG="${LOGS}/stage2_rlvr_rollouts.log"
# Complete <=> the file exists and either the rollout script's final "[rlvr-rollouts] Saved ..." line is in
# its log, or (log lost) every line parses, the file ends with a newline and it holds a positive-advantage
# trajectory. train_v3_rlvr.py reuses any such file > 4 KB without regenerating, so an incomplete file is
# moved aside before a relaunch.
rollouts_complete() {
  [[ -s "${ROLL}" ]] || return 1
  grep -q "Saved .* verified GSPO trajectories" "${RLOG}" 2>/dev/null && return 0
  "${PY}" -I - "${ROLL}" <<'PY'
import json, sys
raw = open(sys.argv[1], encoding="utf-8").read()
try:
    recs = [json.loads(l) for l in raw.split("\n") if l.strip()]
except ValueError:
    sys.exit(1)
sys.exit(0 if raw.endswith("\n") and recs and any(float(r["adv"]) > 0 for r in recs) else 1)
PY
}
if rollouts_complete; then
  log "rollouts already present (${ROLL}); skipping"
else
  if [[ -e "${ROLL}" ]]; then
    mv -f "${ROLL}" "${ROLL}.partial.$(date -u +%Y%m%dT%H%M%SZ)"
    log "moved an incomplete ${ROLL} aside"
  fi
  gpus_idle "${ROLLOUT_GPUS}" 600
  run_recipe "${ROLLOUT_GPUS}" rlvr-rollouts
fi
rollouts_complete || die "rollouts finished but ${ROLL} is missing or incomplete"
# Mixed (pass/fail) groups are GSPO's only advantage signal. The rollout script prints their count; if that
# line is gone (reused file), count negative-advantage trajectories instead: train_v3_rlvr.py adds a
# negative-advantage trajectory only inside the mixed-group branch of its selection loop.
mixed="$(grep -o "[0-9]* mixed groups" "${RLOG}" 2>/dev/null | tail -n 1 | awk '{print $1}' || true)"
if [[ -z "${mixed}" ]]; then
  mixed="$("${PY}" -I - "${ROLL}" <<'PY' || true
import json, sys
print(sum(1 for l in open(sys.argv[1], encoding="utf-8").read().split("\n") if l.strip() and float(json.loads(l)["adv"]) < 0))
PY
)"
  log "rollouts: no 'Saved ... mixed groups' line in ${RLOG}; counted ${mixed:-?} negative-advantage trajectories in ${ROLL} instead"
fi
log "rollouts: $(wc -l < "${ROLL}") trajectories; mixed groups: ${mixed:-unknown}"
[[ "${mixed}" =~ ^[0-9]+$ ]] || die "could not determine the number of mixed (pass/fail) groups"
(( mixed > 0 )) || die "no mixed (pass/fail) groups among the rollouts -- GSPO has no advantage signal; investigate before the update"

# ----------------------------------------------------------------------------- 3. GSPO update
FINAL2="${RUNS}/stage2_rlvr/ckpt_final.safetensors"
if [[ -f "${FINAL2}" && -f "${FINAL2%.safetensors}.json" ]]; then   # written only at the final step (train_v3_rlvr.py)
  log "Stage 2 adapter already present (${FINAL2}); skipping update"
else
  gpus_idle "${UPDATE_GPU}" 600
  run_recipe "${UPDATE_GPU}" rlvr-update
fi
[[ -f "${FINAL2}" && -f "${FINAL2%.safetensors}.json" ]] || die "update finished but ${FINAL2} (+ .json) is missing"
"${PY}" -I - "${RUNS}/stage2_rlvr/rlvr_train.jsonl" <<'PY' || die "GSPO update training log is missing or has non-finite losses"
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8").read().split("\n") if l.strip()]
bad = [r["step"] for r in rows if not math.isfinite(float(r["loss"]))]
print(f"[finite] rlvr_train.jsonl: {len(rows)} rows, last step {rows[-1]['step'] if rows else 'none'}, non-finite losses at steps {bad[:5] if bad else 'none'}")
sys.exit(1 if (bad or not rows) else 0)
PY
secure stage2_rlvr ckpt_final

# ----------------------------------------------------------------------------- 4. v3.1 stop-guard
SGD="${RUNS}/v31_stopguard"
SG="${SGD}/ckpt_200.safetensors"
# Complete <=> the final checkpoint (+ sidecar) exists and the trainer has removed its resume state, which
# train_flash_loop.py unlinks only after the last step (ckpt_200 is written at step 200 = the last step).
if [[ -f "${SG}" && -f "${SGD}/ckpt_200.json" && ! -f "${SGD}/_resume_state.safetensors" ]]; then
  log "stop-guard adapter already present (${SG}); skipping"
else
  gpus_idle "${STOPGUARD_GPUS}" 600
  run_recipe "${STOPGUARD_GPUS}" stopguard
fi
[[ -f "${SG}" && -f "${SGD}/ckpt_200.json" ]] || die "stop-guard finished but ${SG} (+ .json) is missing"
val_gate v31_stopguard looped warm
secure v31_stopguard ckpt_200

# ----------------------------------------------------------------------------- 5. checkpoint smoke gate (§4.7)
MARKER="${SGD}/FINAL_ADAPTER_READY"
if [[ -f "${MARKER}" ]]; then
  log "smoke gate already passed (${MARKER} exists); skipping"
else
  SMOKE="${BENCH}/smoke_ckpt"
  rm -rf "${SMOKE}"; mkdir -p "${SMOKE}"
  gpus_idle "${SMOKE_GPU}" 600
  log "smoke gate: 8 GPQA items at T=2 with ${SG} on GPU ${SMOKE_GPU}"
  ( cd "${ROOT}" && CUDA_VISIBLE_DEVICES="${SMOKE_GPU}" "${PY}" -u bench/gpqa_diamond.py --limit 8 --arms "smoke_t2|looped|2|${SG}" --out "${SMOKE}" ) > "${LOGS}/smoke_ckpt.log" 2>&1 \
    || die "smoke gate run failed (see ${LOGS}/smoke_ckpt.log)"
  grep -q "engine ready for topology T2" "${LOGS}/smoke_ckpt.log" || die "smoke gate: engine did not report topology T2 (see ${LOGS}/smoke_ckpt.log)"
  "${PY}" -I - "${SMOKE}/gpqa_diamond_smoke_t2.summary.json" "${SMOKE}/gpqa_diamond_smoke_t2.jsonl" <<'PY' || die "smoke gate FAILED"
import json, sys
s = json.load(open(sys.argv[1]))
recs = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8").read().split("\n") if l.strip()]
# bench/gpqa_diamond.py stores each completion split at </think> (bench/common.py split_think): think_chars is
# the reasoning length and answer the text after the tag (empty when the tag never came), so a record with
# think_chars > 0 and a non-empty answer is exactly a </think>-terminated completion.
n_think = sum(1 for r in recs if r.get("think_chars", 0) > 0 and r.get("answer"))
print(f"[smoke] {s['correct']}/{s['n']} correct ({s['acc_pct']}%), {n_think}/{len(recs)} completions </think>-terminated, "
      f"mean {s['mean_tokens']} tokens, truncated {s['length_truncated']}")
if s["n"] != 8 or len(recs) != 8 or s["correct"] <= 0 or n_think < 4:
    sys.exit("[smoke] expected 8 items, a non-zero score and at least 4 of 8 </think>-terminated answers")
PY
  rm -rf "${SMOKE}"
  touch "${MARKER}"
  log "FINAL looped adapter ready: ${SG} (marker ${MARKER})"
fi

# ----------------------------------------------------------------------------- 6. MTP drafter (deliverable, not used by the benchmarks)
MTPD="${RUNS}/drafter_final"
MTP="${MTPD}/mtp_lora.safetensors"
# scripts/train_qwen4_drafter.py also writes mtp_lora.safetensors at steps 100/200/300; mtp_lora.json only at the end.
if [[ -f "${MTP}" && -f "${MTPD}/mtp_lora.json" ]]; then
  log "drafter already present (${MTP}); skipping"
else
  gpus_idle "${MTP_GPU}" 600
  run_recipe "${MTP_GPU}" mtp
fi
[[ -f "${MTP}" && -f "${MTPD}/mtp_lora.json" ]] || die "MTP calibration finished but ${MTP} (+ .json) is missing"
secure drafter_final mtp_lora
log "ALL DONE: adapters in ${ADAPTERS}: $(ls "${ADAPTERS}" | tr '\n' ' ')"
