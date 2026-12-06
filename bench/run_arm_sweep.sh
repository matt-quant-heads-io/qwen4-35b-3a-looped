#!/usr/bin/env bash
# Run ONE benchmark arm through the benchmarks on ONE GPU, sequentially (resume_from_here.md §5):
#   gpqa     bench/gpqa_diamond.py            -> <bench>/<tag>/gpqa_diamond/gpqa_diamond_<tag>.summary.json
#   hb       bench/healthbench_pro.py generate -> <bench>/healthbench/healthbench_pro_<tag>.responses.jsonl (shared dir)
#   ref      bench/ref_suites.py (grader sandbox, grader-owned dir) -> <bench>/<tag>/ref_suites/<suite>_<tag>.summary.json
#   ab       bench/automationbench.sh          -> <bench>/<tag>/automationbench/automationbench_<tag>.summary.json
#   hbgrade  bench/healthbench_pro.py grade --grader llm (arm-independent, no GPU: the pinned LLM grader grades every rubric
#            item of every responses file in <bench>/healthbench that has no summary yet; the OpenRouter key is read
#            through scripts/openrouter_env.sh and piped on stdin)
#   llmgrade bench/llm_answer_grade.py for this arm's GPQA, MMLU-Pro-500 and AIME rows (needs its gpqa + ref steps; no GPU):
#            The LLM grader reads off each completion's final answer, the regex verdict is stored beside it
# An arm is tag|mode|passes|ckpt, optionally |key=value,... (bench/common.py parse_arm_options): cd_omega=<w>,cd_ref=<first|prev>
# for inference-time LoopCD-Hidden on a looped arm (omega for thinking generation only, 0.0 = off = what was trained);
# ple=off and/or qsa_budget=dense|<N> for the Rapid-MLX ablation switches of the stock implementation.
# Finished steps are skipped (the harnesses also skip finished arms / suites), so the script can be re-run;
# split the steps of one arm over two GPUs by running two instances with disjoint --steps. Instances that
# share a GPU serialise on <locks>/gpu<N>.lock and start a step only after two idle readings of the GPU
# (< 2 GB in use, 20 s apart); --wait-pid (repeatable) first waits for a process that is not lock-aware.
# Step logs are appended to <logs>/bench_<step>_<tag>.log.
#
#   bench/run_arm_sweep.sh --arm "control_t1|control|1|$CTRL" --gpu 5 --port 8004 --steps gpqa,hb,ab \
#       --wait-file /dev/shm/runs/v3_recipe/control_t1_4k/CONTROL_ADAPTER_READY
#   bench/run_arm_sweep.sh --arm "loop_t3|looped|3|$CKPT" --gpu 2 --steps ref --wait-pid 12345
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/opt/vllm/bin/python}"
BENCH="${BENCH:-/dev/shm/bench}"
LOGS="${LOGS:-/dev/shm/logs}"
LOCKS="${LOCKS:-/dev/shm/locks}"
export HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1   # handoff §7: the HF cache lives on /dev/shm, never on the root disk

ARM="" GPU="" PORT="" STEPS="gpqa,hb,ref,ab" WAIT_FILE="" DRY=0
WAIT_PIDS=()
usage() { sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
log() { echo "[sweep] $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
die() { log "ERROR: $*"; exit 1; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm) ARM="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --wait-file) WAIT_FILE="$2"; shift 2 ;;
    --wait-pid) WAIT_PIDS+=("$2"); shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage ;;
    *) die "unknown argument: $1" ;;
  esac
done
[[ -n "${ARM}" && -n "${GPU}" ]] || usage
[[ "${GPU}" =~ ^[0-9]+$ ]] || die "--gpu must be an integer"
IFS='|' read -r TAG MODE PASSES CKPT CD <<< "${ARM}"
[[ -n "${TAG}" && -n "${MODE}" && -n "${PASSES}" && -n "${CKPT}" ]] || die "arm spec must be tag|mode|passes|ckpt[|key=value,...]"
[[ "${TAG}" =~ ^[A-Za-z0-9_.-]+$ ]] || die "arm tag must be [A-Za-z0-9_.-]+"
[[ "${PASSES}" =~ ^[0-9]+$ ]] || die "passes must be an integer in '${ARM}'"
case "${MODE}" in   # the same rules as bench/common.py ArmSpec.parse and bench/automationbench.sh
  stock) [[ "${PASSES}" == 1 && "${CKPT,,}" == none ]] || die "stock arm must be passes=1 ckpt=none: '${ARM}'" ;;
  control) [[ "${PASSES}" == 1 ]] || die "control arm runs the single-pass topology (passes=1): '${ARM}'" ;;
  looped) (( PASSES >= 2 && PASSES <= 8 )) || die "looped arm needs 2 <= passes <= 8 (with passes=1 the plugin loads no adapter and serves stock): '${ARM}'" ;;
  *) die "unknown mode ${MODE}" ;;
esac
# optional 5th field: comma-separated key=value options (bench/common.py parse_arm_options: same rules) --
#   cd_omega=<w>,cd_ref=<first|prev>  inference-time LoopCD-Hidden on a looped arm (both keys, omega > 0; omit for off)
#   ple=off                           Rapid-MLX ablation: the PLE n-gram layer's contribution knocked out at inference
#   qsa_budget=dense|<N>              Rapid-MLX ablation: QSA indexer budget (dense = the engine's context length; N a multiple of 4)
#   base=fp8                          FP8 serving pass: the arm is served from the official FP8 checkpoint (omit for the BF16 snapshot)
#   kv=fp8                            FP8 KV cache (vLLM kv_cache_dtype fp8; bench/common.py build_engine) -- the gpqa/hb/ref steps only; AutomationBench
#                                     serving does not take it (the author-protocol reproduction runs through bench/author_protocol.py)
CD_OMEGA=0.0 CD_REF="" PLE=on QSA_BUDGET="" BASE=bf16 KV=auto SEEN_OPTS=""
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
      kv=fp8) KV=fp8 ;;
      kv=*) die "kv accepts only 'fp8' (omit the key for the KV cache in the model dtype): '${kv}'" ;;
      *) die "unknown arm option '${kv}' (cd_omega=<w>,cd_ref=<first|prev>, ple=off, qsa_budget=dense|<N>, base=fp8, kv=fp8)" ;;
    esac
  done
  if [[ " ${SEEN_OPTS} " == *" cd_omega "* || " ${SEEN_OPTS} " == *" cd_ref "* ]]; then
    [[ " ${SEEN_OPTS} " == *" cd_omega "* && -n "${CD_REF}" ]] || die "LoopCD needs both cd_omega and cd_ref (or neither): '${CD}'"
    [[ "${MODE}" == looped ]] || die "LoopCD needs a looped arm: '${ARM}'"
    awk -v w="${CD_OMEGA}" 'BEGIN{exit !(w+0 > 0)}' || die "cd_omega must be > 0 (omit the keys for LoopCD off): '${ARM}'"
  fi
fi
for s in ${STEPS//,/ }; do
  case "${s}" in gpqa|hb|ref|ab|hbgrade|llmgrade) ;; *) die "unknown step '${s}' (gpqa|hb|ref|ab|hbgrade|llmgrade)" ;; esac
done
[[ "${STEPS}" != *ab* || -n "${PORT}" ]] || die "--port is required for the ab step"
for p in "${WAIT_PIDS[@]}"; do [[ "${p}" =~ ^[0-9]+$ ]] || die "--wait-pid must be an integer, got '${p}'"; done
mkdir -p "${LOGS}" "${BENCH}/${TAG}" "${BENCH}/healthbench" "${LOCKS}"
exec 8>"${LOCKS}/gpu${GPU}.lock"

on_signal() { trap '' INT TERM; log "interrupted; stopping the running step"; kill -- -"$$" 2>/dev/null || true; exit 130; }
trap on_signal INT TERM

if [[ -n "${WAIT_FILE}" ]]; then
  last_report=-600
  while [[ ! -e "${WAIT_FILE}" ]]; do
    if (( SECONDS - last_report >= 600 )); then log "waiting for ${WAIT_FILE}"; last_report=${SECONDS}; fi
    sleep 60
  done
  log "wait file present: ${WAIT_FILE}"
fi
for p in "${WAIT_PIDS[@]}"; do
  if kill -0 "${p}" 2>/dev/null; then
    log "waiting for pid ${p} to exit: $(tr '\0' ' ' < "/proc/${p}/cmdline" 2>/dev/null | cut -c1-120)"
    while kill -0 "${p}" 2>/dev/null; do sleep 60; done
    log "pid ${p} has exited"
  else
    log "pid ${p} is not running"
  fi
done
if [[ "${MODE}" != stock ]]; then
  [[ -f "${CKPT}" ]] || die "adapter checkpoint not found: ${CKPT}"
fi

run() {  # run <logfile> <cmd...>   -- appends to the log, one header line per invocation
  local logf="$1"; shift
  log "running: $* (log ${logf})"
  if [[ "${DRY}" == 1 ]]; then return 0; fi
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) [sweep ${TAG}] $*" >> "${logf}"
  ( cd "${ROOT}" && "$@" ) >> "${logf}" 2>&1 || die "step failed (rc=$?), see ${logf}"
}
run_with_key() {  # run_with_key <logfile> <cmd...> -- like run, with the OpenRouter key piped on the command's stdin (never in its environment or argv)
  local logf="$1"; shift
  log "running (OpenRouter key on stdin): $* (log ${logf})"
  if [[ "${DRY}" == 1 ]]; then return 0; fi
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) [sweep ${TAG}] $*" >> "${logf}"
  ( cd "${ROOT}" && . scripts/openrouter_env.sh && printf '%s\n' "${OPENROUTER_API_KEY}" | env -u OPENROUTER_API_KEY "$@" ) >> "${logf}" 2>&1 || die "step failed (rc=$?), see ${logf}"
}
gpu_idle() {  # wait (up to GPU_WAIT s, default 8 h) for two readings 20 s apart with < 2 GB in use: a previous job or an orphan EngineCore
  local used start=${SECONDS} last_report=-600 fails=0 idle=0
  while true; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU}" 2>/dev/null | tr -d ' ' || true)"
    if [[ ! "${used}" =~ ^[0-9]+$ ]]; then   # transient nvidia-smi failure: retry, never exit silently
      fails=$((fails + 1)); (( fails < 10 )) || die "cannot read GPU ${GPU} memory (nvidia-smi failed ${fails} times in a row)"
      sleep 15; continue
    fi
    fails=0
    if (( used < 2048 )); then
      idle=$((idle + 1)); (( idle >= 2 )) && return 0
      sleep 20; continue
    fi
    idle=0
    (( SECONDS - start < ${GPU_WAIT:-28800} )) || die "GPU ${GPU} still has ${used} MiB in use after ${GPU_WAIT:-28800}s -- another job or an orphan EngineCore"
    if (( SECONDS - last_report >= 600 )); then log "GPU ${GPU} busy (${used} MiB); waiting"; last_report=${SECONDS}; fi
    sleep 30
  done
}
lock_gpu() {   # one engine per GPU at a time among sweeps: hold the GPU lock from the idle check to the end of the step
  if ! flock -n 8; then log "GPU ${GPU} lock held by another sweep (${LOCKS}/gpu${GPU}.lock); waiting"; flock -x 8; fi
  gpu_idle
}
unlock_gpu() { flock -u 8; }

for step in ${STEPS//,/ }; do
  case "${step}" in
    gpqa)
      out="${BENCH}/${TAG}/gpqa_diamond"
      if [[ -f "${out}/gpqa_diamond_${TAG}.summary.json" ]]; then log "gpqa: summary exists, skipping"; continue; fi
      lock_gpu
      CUDA_VISIBLE_DEVICES="${GPU}" run "${LOGS}/bench_gpqa_${TAG}.log" "${PY}" -u bench/gpqa_diamond.py --arms "${ARM}" --out "${out}"
      unlock_gpu
      [[ "${DRY}" == 1 || -f "${out}/gpqa_diamond_${TAG}.summary.json" ]] || die "gpqa produced no summary"
      ;;
    hb)
      out="${BENCH}/healthbench"
      stock_src="${BENCH}/stock/healthbench_pro_gen.jsonl/healthbench_pro_stock.responses.jsonl"
      if [[ -f "${stock_src}" && ! -f "${out}/healthbench_pro_stock.responses.jsonl" ]]; then
        cp -f "${stock_src}" "${out}/healthbench_pro_stock.responses.jsonl.tmp" && mv -f "${out}/healthbench_pro_stock.responses.jsonl.tmp" "${out}/healthbench_pro_stock.responses.jsonl"
        log "hb: copied the stock responses into the shared grading dir"
      fi
      resp="${out}/healthbench_pro_${TAG}.responses.jsonl"
      if [[ -f "${resp}" ]]; then log "hb: responses exist, skipping"; continue; fi
      lock_gpu
      CUDA_VISIBLE_DEVICES="${GPU}" run "${LOGS}/bench_hb_${TAG}_gen.log" "${PY}" -u bench/healthbench_pro.py generate --arms "${ARM}" --out "${out}"
      unlock_gpu
      if [[ "${DRY}" != 1 ]]; then
        [[ -f "${resp}" ]] || die "hb produced no responses file"
        n_resp="$(wc -l < "${resp}")"
        (( n_resp == 525 )) || die "hb: ${resp} has ${n_resp} lines; HealthBench Professional has 525 conversations (bench/healthbench_pro.py)"
      fi
      ;;
    ref)
      out="${BENCH}/${TAG}/ref_suites"
      suites=(humaneval_plus_direct mbpp_plus_direct humaneval_plus_think mbpp_plus_think humanevalfix_think mmlu_pro_500 livecodebench_v6_full aime_2024_official aime_2025_official)
      missing=0; for s in "${suites[@]}"; do [[ -f "${out}/${s}_${TAG}.summary.json" ]] || missing=$((missing + 1)); done
      if (( missing == 0 )); then log "ref: all ${#suites[@]} suite summaries exist, skipping"; continue; fi
      # Every arm must score the same tables: seed this arm's dataset cache from the stock arm's parquet files
      # (MMLU-Pro 500 is a seeded subset of the downloaded table, HumanEvalPack feeds HumanEvalFix) instead of
      # downloading again, and verify after the run that the tables used are byte-identical to the stock arm's.
      src_cache="${BENCH}/stock/ref_suites/_cache"
      mkdir -p "${out}/_cache"
      if [[ -d "${src_cache}" && "${src_cache}" != "${out}/_cache" ]]; then
        for f in "${src_cache}"/*.parquet; do
          [[ -f "${f}" ]] || continue
          [[ -f "${out}/_cache/$(basename "${f}")" ]] || { cp -f "${f}" "${out}/_cache/$(basename "${f}").tmp" && mv -f "${out}/_cache/$(basename "${f}").tmp" "${out}/_cache/$(basename "${f}")"; }
        done
      fi
      chown -R grader:grader "${out}"
      # The suites run as the unprivileged grader, and the trainer writes its checkpoints 0600: make the arm's adapter
      # (and sidecar) readable by that account, or stop here instead of failing inside vLLM's engine start.
      if [[ "${MODE}" != stock && -n "${CKPT}" && "${CKPT}" != none ]]; then
        for f in "${CKPT}" "${CKPT%.safetensors}.json"; do
          [[ -f "${f}" ]] || continue
          runuser -u grader -- test -r "${f}" || { log "ref: ${f} was $(stat -c %A "${f}"); making it readable by the grader"; chmod a+r "${f}"; }
        done
        runuser -u grader -- test -r "${CKPT}" || die "ref: ${CKPT} is not readable by the grader sandbox"
      fi
      lock_gpu
      CUDA_VISIBLE_DEVICES="${GPU}" run "${LOGS}/bench_ref_${TAG}.log" scripts/as_grader.sh "${PY}" -u bench/ref_suites.py --arms "${ARM}" --out "${out}"
      unlock_gpu
      if [[ "${DRY}" != 1 ]]; then
        missing=0; for s in "${suites[@]}"; do [[ -f "${out}/${s}_${TAG}.summary.json" ]] || missing=$((missing + 1)); done
        (( missing == 0 )) || die "ref: ${missing} suite summaries still missing"
      fi
      if [[ -d "${src_cache}" && "${src_cache}" != "${out}/_cache" ]]; then
        for f in "${src_cache}"/*.parquet; do
          [[ -f "${f}" ]] || continue
          cmp -s "${f}" "${out}/_cache/$(basename "${f}")" || die "ref: ${out}/_cache/$(basename "${f}") differs from the stock arm's table -- the arms did not score the same items"
        done
      fi
      ;;
    ab)
      [[ "${KV}" == auto ]] || die "ab: kv=fp8 (FP8 KV cache) is not served by bench/automationbench.sh; the author-protocol reproduction runs through bench/author_protocol.py"
      out="${BENCH}/${TAG}/automationbench"
      if [[ -f "${out}/automationbench_${TAG}.summary.json" ]]; then log "ab: summary exists, skipping"; continue; fi
      if [[ -f "${out}/automationbench_${TAG}.json" ]]; then
        # A finished run whose summary was not written (refused as incomplete, or the wrapper died after the
        # export): summarise it with the same completeness checks instead of re-running the benchmark.
        log "ab: export exists without a summary; summarising it"
        run "${LOGS}/bench_ab_${TAG}.log" bench/automationbench.sh --arm "${ARM}" --out "${out}" --summary-only
      else
        lock_gpu
        run "${LOGS}/bench_ab_${TAG}.log" bench/automationbench.sh --arm "${ARM}" --gpu "${GPU}" --port "${PORT}" --out "${out}"
        unlock_gpu
      fi
      [[ "${DRY}" == 1 || -f "${out}/automationbench_${TAG}.summary.json" ]] || die "ab produced no summary"
      ;;
    hbgrade)
      out="${BENCH}/healthbench"
      run_with_key "${LOGS}/bench_hb_grade.log" "${PY}" -u bench/healthbench_pro.py grade --grader llm --api-key-stdin --judge-workers "${JUDGE_WORKERS:-48}" --out "${out}"
      ;;
    llmgrade)
      gp="${BENCH}/${TAG}/gpqa_diamond/gpqa_diamond_${TAG}.jsonl"
      [[ -f "${gp}" ]] || die "llmgrade: ${gp} missing (run the gpqa step first)"
      run_with_key "${LOGS}/bench_llmgrade_${TAG}.log" "${PY}" -u bench/llm_answer_grade.py --api-key-stdin --kind gpqa --rows "${gp}" --workers "${JUDGE_WORKERS:-48}"
      for s in mmlu_pro_500 aime_2024_official aime_2025_official; do
        rows="${BENCH}/${TAG}/ref_suites/${s}_${TAG}.jsonl"
        [[ -f "${rows}" ]] || die "llmgrade: ${rows} missing (run the ref step first)"
        kind=mmlu_pro; [[ "${s}" == aime* ]] && kind=aime
        run_with_key "${LOGS}/bench_llmgrade_${TAG}.log" "${PY}" -u bench/llm_answer_grade.py --api-key-stdin --kind "${kind}" --suite "${s}" --rows "${rows}" --cache-dir "${BENCH}/${TAG}/ref_suites/_cache" --workers "${JUDGE_WORKERS:-48}"
      done
      chown -R grader:grader "${BENCH}/${TAG}/ref_suites" 2>/dev/null || true   # the ref step's sandbox owns that tree
      ;;
  esac
  log "step ${step} done for ${TAG}"
done
log "sweep finished for ${TAG} (steps: ${STEPS})"
