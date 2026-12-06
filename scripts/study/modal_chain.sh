#!/bin/bash
# scripts/study/modal_chain.sh -- run the Modal-sandboxed harness jobs of one GPU one after another, each once the GPU is free:
# Terminal-Bench 4.1 (bench/terminal_bench.sh: 3 attempts, concurrency 10) and DeepSWE v1.1 (bench/deepswe.sh: 1 attempt,
# concurrency 10).  Idempotent: a job whose summary exists is skipped.  Runs from the main checkout.
#
#   scripts/study/modal_chain.sh <gpu> <port> <kind>:<tag> [<kind>:<tag> ...]        kind = tb | ds
#   TB_ATTEMPTS=3 TB_CONC=10 DS_ATTEMPTS=1 DS_CONC=10 (defaults)   BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study
#
# A GPU counts as free when no bench/terminal_bench.sh or bench/deepswe.sh launcher names it (--gpu G), nvidia-smi lists no
# compute process on it and its memory reads below 2048 MiB -- twice, 20 s apart (a GPU reading 0 MiB is not necessarily
# free: a launcher between its server's stop and its own exit, or an engine between restarts).  The jobs of a chain share the
# port: the previous job's server is stopped before the next one starts.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
. scripts/study/arm_specs.sh
BENCH="${BENCH:-/dev/shm/bench/adapter_study}"; LOGS="${LOGS:-/dev/shm/logs/adapter_study}"
TB_ATTEMPTS="${TB_ATTEMPTS:-3}"; TB_CONC="${TB_CONC:-10}"; DS_ATTEMPTS="${DS_ATTEMPTS:-1}"; DS_CONC="${DS_CONC:-10}"
usage() { sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
[[ $# -ge 3 ]] || usage
GPU="$1"; PORT="$2"; shift 2
[[ "${GPU}" =~ ^[0-9]+$ && "${PORT}" =~ ^[0-9]+$ ]] || usage
for item in "$@"; do [[ "${item}" =~ ^(tb|ds):[A-Za-z0-9_]+$ ]] || { echo "bad job '${item}' (tb:<tag> | ds:<tag>)" >&2; exit 2; }; spec "${item#*:}" > /dev/null || exit 2; done
mkdir -p "${LOGS}"
log() { echo "[chain gpu${GPU}] $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

gpu_busy() {
  ps -eo args 2>/dev/null | grep -E "[b]ench/(terminal_bench|deepswe)\.sh .*--gpu ${GPU}( |$)" > /dev/null && return 0
  [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "${GPU}" 2>/dev/null)" ]] && return 0
  local used; used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU}" 2>/dev/null | tr -d ' ' || true)"
  [[ "${used:-99999}" =~ ^[0-9]+$ ]] || used=99999
  [[ "${used}" -ge 2048 ]] && return 0
  return 1
}
wait_free() {
  local waited=0 free_checks=0
  while true; do
    if gpu_busy; then free_checks=0; else free_checks=$((free_checks + 1)); fi
    [[ "${free_checks}" -ge 2 ]] && return 0
    sleep 20; waited=$((waited + 20))
    (( waited % 3600 == 0 )) && log "still waiting for GPU ${GPU} to be free (${waited} s)"
  done
}
run_job() {
  local kind="$1" tag="$2" arm out summary jlog rc=0
  arm="$(spec "${tag}")"
  case "${kind}" in
    tb) out="${BENCH}/${tag}/terminal_bench"; summary="${out}/terminal_bench_${tag}.summary.json"; jlog="${LOGS}/terminal_bench_${tag}.log" ;;
    ds) out="${BENCH}/${tag}/deepswe";        summary="${out}/deepswe_${tag}.summary.json";        jlog="${LOGS}/deepswe_${tag}.log" ;;
  esac
  if [[ -f "${summary}" ]]; then log "${kind}:${tag}: summary exists, skipping"; return 0; fi
  log "${kind}:${tag}: waiting for GPU ${GPU}"
  wait_free
  mkdir -p "${out}"
  case "${kind}" in
    tb) log "${kind}:${tag}: starting on GPU ${GPU} port ${PORT} (attempts ${TB_ATTEMPTS}, concurrency ${TB_CONC}); log ${jlog}"
        bench/terminal_bench.sh --arm "${arm}" --gpu "${GPU}" --port "${PORT}" --out "${out}" --attempts "${TB_ATTEMPTS}" --concurrency "${TB_CONC}" >> "${jlog}" 2>&1 < /dev/null && rc=0 || rc=$? ;;
    ds) log "${kind}:${tag}: starting on GPU ${GPU} port ${PORT} (attempts ${DS_ATTEMPTS}, concurrency ${DS_CONC}); log ${jlog}"
        bench/deepswe.sh --arm "${arm}" --gpu "${GPU}" --port "${PORT}" --out "${out}" --attempts "${DS_ATTEMPTS}" --concurrency "${DS_CONC}" >> "${jlog}" 2>&1 < /dev/null && rc=0 || rc=$? ;;
  esac
  if [[ -f "${summary}" ]]; then
    log "${kind}:${tag}: done rc=${rc}; $(/opt/vllm/bin/python -I -c 'import json,sys; s=json.load(open(sys.argv[1])); print(f"{s[\"arm\"]}: {s[\"acc_pct\"]}% ({s[\"resolved\"]}/{s[\"n_valid\"]} valid trials, {s[\"n\"]} tasks, errors {s[\"n_errors\"]})")' "${summary}")"
  else
    log "${kind}:${tag}: FAILED rc=${rc}, no summary (see ${jlog})"
  fi
  return 0
}
log "chain on GPU ${GPU} port ${PORT}: $*"
for item in "$@"; do run_job "${item%%:*}" "${item#*:}"; done
log "CHAIN DONE"
