#!/usr/bin/env bash
# Run ONE benchmark arm through the benchmarks on ONE GPU, sequentially (resume_from_here.md §5):
#   gpqa     bench/gpqa_diamond.py            -> <bench>/<tag>/gpqa_diamond/gpqa_diamond_<tag>.summary.json
#   hb       bench/healthbench_pro.py generate -> <bench>/healthbench/healthbench_pro_<tag>.responses.jsonl (shared dir)
#   ref      bench/ref_suites.py (grader sandbox, grader-owned dir) -> <bench>/<tag>/ref_suites/<suite>_<tag>.summary.json
#   ab       bench/automationbench.sh          -> <bench>/<tag>/automationbench/automationbench_<tag>.summary.json
#   hbgrade  bench/healthbench_pro.py grade (arm-independent; one stock-grader pass over every responses file
#            in <bench>/healthbench that has no summary yet)
# Finished steps are skipped (the harnesses also skip finished arms / suites), so the script can be re-run;
# split the steps of one arm over two GPUs by running two instances with disjoint --steps.
#
#   bench/run_arm_sweep.sh --arm "control_t1|control|1|$CTRL" --gpu 5 --port 8004 --steps gpqa,hb,ab \
#       --wait-file /dev/shm/runs/v3_recipe/control_t1_4k/CONTROL_ADAPTER_READY
#   bench/run_arm_sweep.sh --arm "loop_t3|looped|3|$CKPT" --gpu 2 --steps ref
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/opt/vllm/bin/python}"
BENCH="${BENCH:-/dev/shm/bench}"
LOGS="${LOGS:-/dev/shm/logs}"
export HF_HOME="${HF_HOME:-/dev/shm/hf}" HF_HUB_OFFLINE=1

ARM="" GPU="" PORT="" STEPS="gpqa,hb,ref,ab" WAIT_FILE="" DRY=0
usage() { sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
log() { echo "[sweep] $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
die() { log "ERROR: $*"; exit 1; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm) ARM="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --wait-file) WAIT_FILE="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage ;;
    *) die "unknown argument: $1" ;;
  esac
done
[[ -n "${ARM}" && -n "${GPU}" ]] || usage
[[ "${GPU}" =~ ^[0-9]+$ ]] || die "--gpu must be an integer"
IFS='|' read -r TAG MODE PASSES CKPT <<< "${ARM}"
[[ -n "${TAG}" && -n "${MODE}" && -n "${PASSES}" && -n "${CKPT}" ]] || die "arm spec must be tag|mode|passes|ckpt"
[[ "${TAG}" =~ ^[A-Za-z0-9_.-]+$ ]] || die "arm tag must be [A-Za-z0-9_.-]+"
case "${MODE}" in stock|looped|control) ;; *) die "unknown mode ${MODE}" ;; esac
for s in ${STEPS//,/ }; do
  case "${s}" in gpqa|hb|ref|ab|hbgrade) ;; *) die "unknown step '${s}' (gpqa|hb|ref|ab|hbgrade)" ;; esac
done
[[ "${STEPS}" != *ab* || -n "${PORT}" ]] || die "--port is required for the ab step"
mkdir -p "${LOGS}" "${BENCH}/${TAG}" "${BENCH}/healthbench"

if [[ -n "${WAIT_FILE}" ]]; then
  while [[ ! -e "${WAIT_FILE}" ]]; do sleep 60; done
  log "wait file present: ${WAIT_FILE}"
fi
if [[ "${MODE}" != stock ]]; then
  [[ -f "${CKPT}" ]] || die "adapter checkpoint not found: ${CKPT}"
fi

run() {  # run <logfile> <cmd...>
  local logf="$1"; shift
  log "running: $* (log ${logf})"
  if [[ "${DRY}" == 1 ]]; then return 0; fi
  ( cd "${ROOT}" && "$@" ) > "${logf}" 2>&1 || die "step failed (rc=$?), see ${logf}"
}
gpu_idle() {  # wait (up to GPU_WAIT seconds, default 8 h) until the GPU holds < 2 GB: a previous job or an orphan EngineCore
  local used start=${SECONDS} last_report=-600
  while true; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU}" | tr -d ' ')"
    [[ "${used}" =~ ^[0-9]+$ ]] || die "cannot read GPU ${GPU} memory"
    (( used < 2048 )) && return 0
    (( SECONDS - start < ${GPU_WAIT:-28800} )) || die "GPU ${GPU} still has ${used} MiB in use after ${GPU_WAIT:-28800}s -- another job or an orphan EngineCore"
    if (( SECONDS - last_report >= 600 )); then log "GPU ${GPU} busy (${used} MiB); waiting"; last_report=${SECONDS}; fi
    sleep 30
  done
}

for step in ${STEPS//,/ }; do
  case "${step}" in
    gpqa)
      out="${BENCH}/${TAG}/gpqa_diamond"
      if [[ -f "${out}/gpqa_diamond_${TAG}.summary.json" ]]; then log "gpqa: summary exists, skipping"; continue; fi
      gpu_idle
      CUDA_VISIBLE_DEVICES="${GPU}" run "${LOGS}/bench_gpqa_${TAG}.log" "${PY}" -u bench/gpqa_diamond.py --arms "${ARM}" --out "${out}"
      [[ "${DRY}" == 1 || -f "${out}/gpqa_diamond_${TAG}.summary.json" ]] || die "gpqa produced no summary"
      ;;
    hb)
      out="${BENCH}/healthbench"
      stock_src="${BENCH}/stock/healthbench_pro_gen.jsonl/healthbench_pro_stock.responses.jsonl"
      if [[ -f "${stock_src}" && ! -f "${out}/healthbench_pro_stock.responses.jsonl" ]]; then
        cp -f "${stock_src}" "${out}/healthbench_pro_stock.responses.jsonl.tmp" && mv -f "${out}/healthbench_pro_stock.responses.jsonl.tmp" "${out}/healthbench_pro_stock.responses.jsonl"
        log "hb: copied the stock responses into the shared grading dir"
      fi
      if [[ -f "${out}/healthbench_pro_${TAG}.responses.jsonl" ]]; then log "hb: responses exist, skipping"; continue; fi
      gpu_idle
      CUDA_VISIBLE_DEVICES="${GPU}" run "${LOGS}/bench_hb_${TAG}_gen.log" "${PY}" -u bench/healthbench_pro.py generate --arms "${ARM}" --out "${out}"
      [[ "${DRY}" == 1 || -f "${out}/healthbench_pro_${TAG}.responses.jsonl" ]] || die "hb produced no responses file"
      ;;
    ref)
      out="${BENCH}/${TAG}/ref_suites"
      suites=(humaneval_plus_direct mbpp_plus_direct humaneval_plus_think mbpp_plus_think humanevalfix_think mmlu_pro_500 livecodebench_v6_full aime_2024_official aime_2025_official)
      missing=0; for s in "${suites[@]}"; do [[ -f "${out}/${s}_${TAG}.summary.json" ]] || missing=$((missing + 1)); done
      if (( missing == 0 )); then log "ref: all ${#suites[@]} suite summaries exist, skipping"; continue; fi
      mkdir -p "${out}"; chown -R grader:grader "${out}"
      gpu_idle
      CUDA_VISIBLE_DEVICES="${GPU}" run "${LOGS}/bench_ref_${TAG}.log" scripts/as_grader.sh "${PY}" -u bench/ref_suites.py --arms "${ARM}" --out "${out}"
      missing=0; for s in "${suites[@]}"; do [[ -f "${out}/${s}_${TAG}.summary.json" ]] || missing=$((missing + 1)); done
      [[ "${DRY}" == 1 || "${missing}" == 0 ]] || die "ref: ${missing} suite summaries still missing"
      ;;
    ab)
      out="${BENCH}/${TAG}/automationbench"
      if [[ -f "${out}/automationbench_${TAG}.summary.json" ]]; then log "ab: summary exists, skipping"; continue; fi
      gpu_idle
      run "${LOGS}/bench_ab_${TAG}.log" bench/automationbench.sh --arm "${ARM}" --gpu "${GPU}" --port "${PORT}" --out "${out}"
      [[ "${DRY}" == 1 || -f "${out}/automationbench_${TAG}.summary.json" ]] || die "ab produced no summary"
      ;;
    hbgrade)
      out="${BENCH}/healthbench"
      gpu_idle
      CUDA_VISIBLE_DEVICES="${GPU}" run "${LOGS}/bench_hb_grade.log" "${PY}" -u bench/healthbench_pro.py grade --out "${out}"
      ;;
  esac
  log "step ${step} done for ${TAG}"
done
log "sweep finished for ${TAG} (steps: ${STEPS})"
