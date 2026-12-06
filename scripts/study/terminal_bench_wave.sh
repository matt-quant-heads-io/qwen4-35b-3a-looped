#!/bin/bash
# scripts/study/terminal_bench_wave.sh -- run Terminal-Bench 4.1 (bench/terminal_bench.sh) for several arms at once, one GPU each,
# and wait.  Idempotent: an arm whose summary exists is skipped.  Runs from the main checkout.
#
#   scripts/study/terminal_bench_wave.sh <tag>:<gpu>:<port> [<tag>:<gpu>:<port> ...]
#   ATTEMPTS=3 CONC=12 (defaults)   BENCH=/dev/shm/bench/adapter_study LOGS=/dev/shm/logs/adapter_study
#
# Tags and their arm specs (bench/common.py grammar; the adapters of the study):
#   stock, stock_fp8, loop_t2, loop_t3, loopcd_t2, loopcd_t3, loop_t2_fp8, loop_t3_fp8, loopcd_t2_fp8, loopcd_t3_fp8, glm_t2, glm_t2_fp8
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
BENCH="${BENCH:-/dev/shm/bench/adapter_study}"; LOGS="${LOGS:-/dev/shm/logs/adapter_study}"; ATTEMPTS="${ATTEMPTS:-3}"; CONC="${CONC:-12}"
RUNS=/dev/shm/runs/adapter_study
T2="${RUNS}/loop_t2/ckpt_best_alesha_v3.safetensors"; T3="${RUNS}/loop_t3/ckpt_best_alesha_v3.safetensors"; G2="${RUNS}/glm_t2/ckpt_best_alesha_v3.safetensors"
spec() {
  case "$1" in
    stock) echo "stock|stock|1|none" ;;                        stock_fp8) echo "stock_fp8|stock|1|none|base=fp8" ;;
    loop_t2) echo "loop_t2|looped|2|${T2}" ;;                  loop_t2_fp8) echo "loop_t2_fp8|looped|2|${T2}|base=fp8" ;;
    loop_t3) echo "loop_t3|looped|3|${T3}" ;;                  loop_t3_fp8) echo "loop_t3_fp8|looped|3|${T3}|base=fp8" ;;
    loopcd_t2) echo "loopcd_t2|looped|2|${T2}|cd_omega=0.20,cd_ref=first" ;;
    loopcd_t2_fp8) echo "loopcd_t2_fp8|looped|2|${T2}|cd_omega=0.20,cd_ref=first,base=fp8" ;;
    loopcd_t3) echo "loopcd_t3|looped|3|${T3}|cd_omega=0.15,cd_ref=first" ;;
    loopcd_t3_fp8) echo "loopcd_t3_fp8|looped|3|${T3}|cd_omega=0.15,cd_ref=first,base=fp8" ;;
    glm_t2) echo "glm_t2|looped|2|${G2}" ;;                    glm_t2_fp8) echo "glm_t2_fp8|looped|2|${G2}|base=fp8" ;;
    *) echo "unknown tag $1" >&2; return 1 ;;
  esac
}
[[ $# -gt 0 ]] || { sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
mkdir -p "${LOGS}"
declare -A PIDS
for item in "$@"; do
  IFS=':' read -r tag gpu port <<< "${item}"
  [[ -n "${tag}" && "${gpu}" =~ ^[0-9]+$ && "${port}" =~ ^[0-9]+$ ]] || { echo "bad item '${item}' (tag:gpu:port)" >&2; exit 2; }
  arm="$(spec "${tag}")"
  out="${BENCH}/${tag}/terminal_bench"
  if [[ -f "${out}/terminal_bench_${tag}.summary.json" ]]; then echo "[wave] ${tag}: summary exists, skipping"; continue; fi
  mkdir -p "${out}"
  log="${LOGS}/terminal_bench_${tag}.log"
  echo "[wave] $(date -u +%H:%M:%S) ${tag} on GPU ${gpu} port ${port} (attempts ${ATTEMPTS}, concurrency ${CONC}); log ${log}"
  setsid nohup bench/terminal_bench.sh --arm "${arm}" --gpu "${gpu}" --port "${port}" --out "${out}" --attempts "${ATTEMPTS}" --concurrency "${CONC}" >> "${log}" 2>&1 < /dev/null &
  PIDS["${tag}"]=$!
  sleep 20   # stagger the server starts
done
rc=0
for tag in "${!PIDS[@]}"; do
  if wait "${PIDS[${tag}]}"; then echo "[wave] $(date -u +%H:%M:%S) ${tag} done"; else echo "[wave] $(date -u +%H:%M:%S) ${tag} FAILED (see ${LOGS}/terminal_bench_${tag}.log)"; rc=1; fi
done
for item in "$@"; do tag="${item%%:*}"; s="${BENCH}/${tag}/terminal_bench/terminal_bench_${tag}.summary.json"; [[ -f "${s}" ]] && /opt/vllm/bin/python -I -c 'import json,sys; s=json.load(open(sys.argv[1])); print(f"[wave] {s[\"arm\"]}: {s[\"acc_pct\"]}% ({s[\"resolved\"]}/{s[\"n_valid\"]} valid trials, {s[\"n\"]} tasks x {s[\"attempts\"]}, errors {s[\"n_errors\"]})")' "${s}"; done
echo "[wave] $(date -u +%H:%M:%S) WAVE DONE (rc ${rc})"
exit "${rc}"
