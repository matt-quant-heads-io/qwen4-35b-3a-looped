#!/usr/bin/env bash
# Post-SFT chain of the v3 / v3.1 recipe (resume_from_here.md §4.3-4.8), unattended:
#
#   wait for Stage 1B (looped) and the control arm  ->  stage gates (val.jsonl)  ->  secure the SFT adapters
#   ->  Stage 2 rollouts (vLLM workers in the grader sandbox)  ->  GSPO update  ->  v3.1 stop-guard
#   ->  checkpoint smoke gate (8 GPQA items at T=2)  ->  FINAL_ADAPTER_READY marker  ->  MTP drafter
#   ->  secure the final adapters.
#
# Every stage is skipped when its output already exists, so the script can simply be re-run after a
# failure; a failed gate stops the chain with a message (nothing is retried or re-tuned automatically).
# Stages run through scripts/run_v3_recipe.sh with its recipe settings unchanged; only the GPU lists are
# chosen here (defaults: rollouts on 0-3 once both trainings have exited, update 0, stop-guard 0,1,
# smoke 1, MTP 0).  Run it from the main checkout (the vendored data symlinks live there):
#
#   cd /workspace/qwen4-35b-3a-looped && export HF_HOME=/dev/shm/hf
#   setsid nohup scripts/run_post_training.sh > /dev/shm/logs/post_training.log 2>&1 &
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
export HF_HOME="${HF_HOME:-/dev/shm/hf}" HF_HUB_OFFLINE=1
export RUNS LOGS
mkdir -p "${LOGS}" "${ADAPTERS}"

log() { echo "[post] $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
die() { log "ERROR: $*"; exit 1; }

# Wait until "[recipe] <stage> done" is in the chain log and the checkpoint exists; abort on FAILED.
wait_for_stage() {
  local stage="$1" chain_log="$2" ckpt="$3" last_report=0
  while true; do
    if grep -q "\[recipe\] ${stage} FAILED" "${chain_log}" 2>/dev/null; then
      die "${stage} FAILED according to ${chain_log}; relaunch the same recipe command (auto-resume) and re-run this script"
    fi
    if grep -q "\[recipe\] ${stage} done" "${chain_log}" 2>/dev/null; then
      [[ -f "${ckpt}" ]] || die "${stage} reported done but ${ckpt} is missing"
      log "${stage} done (${ckpt})"
      return 0
    fi
    if (( SECONDS - last_report >= 600 )); then
      local step; step="$(grep -E '^step ' "${LOGS}/${stage}_r0.log" 2>/dev/null | tail -n 1 | awk '{print $2}')"
      log "waiting for ${stage} (last logged step: ${step:-none})"
      last_report=${SECONDS}
    fi
    sleep 60
  done
}

# Reference gates on <stage>/val.jsonl: held-out loss must improve on stock (step-0 row); looped stages must
# also show nll_t2 < nll_d1, nll_t3 < nll_d1 and state_gain_t3 > 0 on the last validation row.
val_gate() {
  local stage="$1" kind="$2"
  "${PY}" -I - "${RUNS}/${stage}/val.jsonl" "${stage}" "${kind}" <<'PY'
import json, sys
path, stage, kind = sys.argv[1:4]
rows = [json.loads(l) for l in open(path, encoding="utf-8").read().split("\n") if l.strip()]
if len(rows) < 2:
    sys.exit(f"[gate] {stage}: val.jsonl has {len(rows)} row(s); need the step-0 row and at least one later validation")
first, last = rows[0], rows[-1]
stock = float(first["nll_d1"])
d1, t2, t3, gain = (float(last[k]) for k in ("nll_d1", "nll_t2", "nll_t3", "state_gain_t3"))
print(f"[gate] {stage} step {last['step']}: stock {stock:.5f} | nll_d1 {d1:.5f} | nll_t2 {t2:.5f} | nll_t3 {t3:.5f} | state_gain_t3 {gain:.5f}")
problems = []
if kind == "looped":
    if not (t3 < d1): problems.append("nll_t3 >= nll_d1")
    if not (t2 < d1): problems.append("nll_t2 >= nll_d1")
    if not (gain > 0): problems.append("state_gain_t3 <= 0")
    if not (t3 < stock): problems.append("nll_t3 >= stock")
else:
    if not (d1 < stock): problems.append("nll_d1 >= stock (control did not improve on stock)")
if problems:
    sys.exit(f"[gate] {stage} FAILED: " + "; ".join(problems))
print(f"[gate] {stage}: PASS")
PY
}

# Reporting gate (plan: after Phase B the loss must order 3x < 2x < control < stock); warns, never stops.
ordering_gate() {
  "${PY}" -I - "${RUNS}/stage1b_4k/val.jsonl" "${RUNS}/control_t1_4k/val.jsonl" <<'PY'
import json, sys
def last(p):
    rows = [json.loads(l) for l in open(p, encoding="utf-8").read().split("\n") if l.strip()]
    return rows[0], rows[-1]
lf, ll = last(sys.argv[1]); cf, cl = last(sys.argv[2])
stock = float(lf["nll_d1"]); t3 = float(ll["nll_t3"]); t2 = float(ll["nll_t2"]); ctrl = float(cl["nll_d1"])
ok = t3 < t2 < ctrl < stock
print(f"[gate] ordering T3 {t3:.5f} < T2 {t2:.5f} < control {ctrl:.5f} < stock {stock:.5f}: {'PASS' if ok else 'NOT SATISFIED (reported alongside the scores, per the plan)'}")
PY
}

gpus_idle() {  # gpus_idle "0,1" <timeout_s>
  local gpus="$1" timeout="$2" start=${SECONDS} g used busy
  while true; do
    busy=""
    for g in ${gpus//,/ }; do
      used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${g}" | tr -d ' ')"
      [[ "${used}" =~ ^[0-9]+$ ]] || die "cannot read GPU ${g} memory"
      (( used < 2048 )) || busy="${busy} ${g}(${used}MiB)"
    done
    [[ -z "${busy}" ]] && return 0
    (( SECONDS - start < timeout )) || die "GPUs still busy after ${timeout}s:${busy} -- check for orphan EngineCore / trainer processes"
    sleep 15
  done
}

secure() {  # secure <stage> <ckpt basename> -> results/adapters/<stage>_<basename>.{safetensors,json}
  # two statements: bash expands every right-hand side of one `local` before any of its assignments lands,
  # so ${stage}/${base} would be read before they are set (set -u: "stage: unbound variable")
  local stage="$1" base="$2" ext
  local src="${RUNS}/${stage}/${base}" dst="${ADAPTERS}/${stage}_${base}"
  for ext in safetensors json; do
    [[ -f "${src}.${ext}" ]] || die "cannot secure ${src}.${ext}: missing"
    if [[ ! -f "${dst}.${ext}" ]] || [[ "$(stat -c %s "${src}.${ext}")" != "$(stat -c %s "${dst}.${ext}")" ]]; then
      cp -f "${src}.${ext}" "${dst}.${ext}.tmp" && mv -f "${dst}.${ext}.tmp" "${dst}.${ext}"
    fi
  done
  log "secured ${dst}.safetensors ($(stat -c %s "${dst}.safetensors") bytes)"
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
val_gate stage1a_2k looped
secure stage1a_2k ckpt_600
wait_for_stage control_t1_2k "${LOGS}/recipe_control.log" "${RUNS}/control_t1_2k/ckpt_600.safetensors"
wait_for_stage control_t1_4k "${LOGS}/recipe_control.log" "${RUNS}/control_t1_4k/ckpt_600.safetensors"
val_gate control_t1_4k control
secure control_t1_2k ckpt_600
secure control_t1_4k ckpt_600
touch "${RUNS}/control_t1_4k/CONTROL_ADAPTER_READY"
log "control adapter ready: ${RUNS}/control_t1_4k/ckpt_600.safetensors (marker CONTROL_ADAPTER_READY)"
wait_for_stage stage1b_4k "${LOGS}/recipe_looped.log" "${RUNS}/stage1b_4k/ckpt_600.safetensors"
val_gate stage1b_4k looped
ordering_gate
secure stage1b_4k ckpt_600

# ----------------------------------------------------------------------------- 2. Stage 2 rollouts
ROLL="${RUNS}/stage2_rlvr/rollouts_verified.jsonl"
if [[ -s "${ROLL}" ]] && grep -q "Saved .* verified GSPO trajectories" "${LOGS}/stage2_rlvr_rollouts.log" 2>/dev/null; then
  log "rollouts already present (${ROLL}); skipping"
else
  gpus_idle "${ROLLOUT_GPUS}" 600
  run_recipe "${ROLLOUT_GPUS}" rlvr-rollouts
fi
[[ -s "${ROLL}" ]] || die "rollouts finished but ${ROLL} is missing/empty"
mixed="$(grep -o "[0-9]* mixed groups" "${LOGS}/stage2_rlvr_rollouts.log" | tail -n 1 | awk '{print $1}')"
log "rollouts: $(wc -l < "${ROLL}") trajectories; $(grep -o 'Saved .* mixed groups' "${LOGS}/stage2_rlvr_rollouts.log" | tail -n 1)"
[[ -n "${mixed}" ]] || die "could not find the '[rlvr-rollouts] Saved ... mixed groups' line in ${LOGS}/stage2_rlvr_rollouts.log"
(( mixed > 0 )) || die "no mixed (pass/fail) groups among the rollouts -- GSPO has no advantage signal; investigate before the update"

# ----------------------------------------------------------------------------- 3. GSPO update
FINAL2="${RUNS}/stage2_rlvr/ckpt_final.safetensors"
if [[ -f "${FINAL2}" ]]; then
  log "Stage 2 adapter already present (${FINAL2}); skipping update"
else
  gpus_idle "${UPDATE_GPU}" 600
  run_recipe "${UPDATE_GPU}" rlvr-update
fi
[[ -f "${FINAL2}" ]] || die "update finished but ${FINAL2} is missing"
grep -qi "non-finite" "${LOGS}/stage2_rlvr_update.log" 2>/dev/null && die "non-finite state reported in ${LOGS}/stage2_rlvr_update.log"
secure stage2_rlvr ckpt_final

# ----------------------------------------------------------------------------- 4. v3.1 stop-guard
SG="${RUNS}/v31_stopguard/ckpt_200.safetensors"
if [[ -f "${SG}" ]] && grep -q "\[recipe\] v31_stopguard done" "${LOGS}/post_training.log" "${LOGS}/recipe_stopguard.log" 2>/dev/null; then
  log "stop-guard adapter already present (${SG}); skipping"
else
  gpus_idle "${STOPGUARD_GPUS}" 600
  run_recipe "${STOPGUARD_GPUS}" stopguard
fi
[[ -f "${SG}" ]] || die "stop-guard finished but ${SG} is missing"
val_gate v31_stopguard looped
secure v31_stopguard ckpt_200

# ----------------------------------------------------------------------------- 5. checkpoint smoke gate (§4.7)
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
text = open(sys.argv[2], encoding="utf-8").read()
n_think = text.count("</think>")
print(f"[smoke] {s['correct']}/{s['n']} correct ({s['acc_pct']}%), {n_think} completions carry </think>, mean {s['mean_tokens']} tokens, truncated {s['length_truncated']}")
if s["n"] != 8 or s["correct"] <= 0 or n_think == 0:
    sys.exit("[smoke] expected 8 items, a non-zero score and </think>-terminated answers")
PY
rm -rf "${SMOKE}"
touch "${RUNS}/v31_stopguard/FINAL_ADAPTER_READY"
log "FINAL looped adapter ready: ${SG} (marker ${RUNS}/v31_stopguard/FINAL_ADAPTER_READY)"

# ----------------------------------------------------------------------------- 6. MTP drafter (deliverable, not used by the benchmarks)
MTP="${RUNS}/drafter_final/mtp_lora.safetensors"
if [[ -f "${MTP}" ]]; then
  log "drafter already present (${MTP}); skipping"
else
  gpus_idle "${MTP_GPU}" 600
  run_recipe "${MTP_GPU}" mtp
fi
[[ -f "${MTP}" ]] || die "MTP calibration finished but ${MTP} is missing"
secure drafter_final mtp_lora
log "ALL DONE: adapters in ${ADAPTERS}: $(ls "${ADAPTERS}" | tr '\n' ' ')"
