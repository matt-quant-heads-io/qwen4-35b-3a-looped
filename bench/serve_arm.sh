#!/bin/bash
# bench/serve_arm.sh -- serve one arm of the study with vLLM's OpenAI-compatible server, for harnesses that talk to an
# endpoint (Terminal-Bench through Harbor, ...).  The engine settings, the arm grammar and the serve-log verification are
# those of bench/automationbench.sh (one topology per server; never change a setting between arms).
#
#   bench/serve_arm.sh start --arm "<tag>|<mode>|<passes>|<ckpt>[|key=value,...]" --gpu G --port P --out DIR [--max-model-len N] [--ready-timeout S]
#   bench/serve_arm.sh stop  --out DIR --tag TAG          # stops the server started from DIR (pid file), waits for the GPU
#   bench/serve_arm.sh status --out DIR --tag TAG         # 0 when the server answers /v1/models with the tag
#
# `start` launches the server detached (setsid), waits until /v1/models lists the arm, verifies the serve log exactly as
# automationbench.sh does (native Qwen4 renderer, the plugin's adapter-load line for looped arms, the ablation switches,
# the FP8 base) and returns; the server keeps running until `stop`.  Files under DIR: serve_<tag>.log, serve_<tag>.pid,
# serve_<tag>.json (the settings the server runs with).
#
# Auth: export VLLM_API_KEY=<key> before `start` and vLLM requires `Authorization: Bearer <key>` on every request
# (the key is read from the environment, never put on argv).  The server binds 127.0.0.1; publish it with a tunnel.
#
# Arm options (5th field, bench/common.py parse_arm_options): cd_omega=<w>,cd_ref=<first|prev> (inference-time LoopCD-Hidden),
# ple=off, qsa_budget=dense|<N> (Rapid-MLX ablation switches), base=fp8 (serve from the official FP8 checkpoint).
set -euo pipefail

MODEL="${MODEL:-/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920}"
FP8_MODEL="${FP8_MODEL:-/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c}"   # bench/common.py FP8_MODEL
VLLM_SERVE="${VLLM_SERVE:-/opt/vllm/bin/vllm-serve}"
export HF_HOME="${HF_HOME:-/dev/shm/hf}" HF_HUB_OFFLINE=1

CMD="" ARM="" OUT="" GPU="" PORT="" TAG="" MAX_MODEL_LEN=65536 READY_TIMEOUT=2400
usage() { sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
die() { echo "[serve_arm] ERROR: $*" >&2; exit 1; }
log() { echo "[serve_arm] $(date -u +%H:%M:%S) $*"; }

[[ $# -gt 0 ]] || usage
CMD="$1"; shift
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm) ARM="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --ready-timeout) READY_TIMEOUT="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) die "unknown argument: $1" ;;
  esac
done
[[ -n "${OUT}" ]] || usage
proc_tree() { local p="$1"; echo "${p}"; local c; for c in $(pgrep -P "${p}" 2>/dev/null); do proc_tree "${c}"; done; }

# ---- stop / status -------------------------------------------------------------------------------------------------
if [[ "${CMD}" == stop || "${CMD}" == status ]]; then
  [[ -n "${TAG}" ]] || die "$CMD needs --tag"
  PIDF="${OUT}/serve_${TAG}.pid"; META="${OUT}/serve_${TAG}.json"
  if [[ "${CMD}" == status ]]; then
    [[ -f "${META}" ]] || { echo "no server metadata for ${TAG} under ${OUT}"; exit 1; }
    port="$(sed -n 's/.*"port": \([0-9]*\).*/\1/p' "${META}")"
    curl -sf -H "Authorization: Bearer ${VLLM_API_KEY:-none}" "http://127.0.0.1:${port}/v1/models" 2>/dev/null | grep -q "\"${TAG}\"" && { echo "${TAG} up on port ${port}"; exit 0; }
    echo "${TAG} not answering on port ${port}"; exit 1
  fi
  [[ -f "${PIDF}" ]] || die "no pid file ${PIDF}"
  SERVER_PID="$(cat "${PIDF}")"; gpu="$(sed -n 's/.*"gpu": \([0-9]*\).*/\1/p' "${META}" 2>/dev/null || true)"
  if kill -0 "${SERVER_PID}" 2>/dev/null; then
    tree="$(proc_tree "${SERVER_PID}" | tr '\n' ' ')"
    log "stopping server pid ${SERVER_PID} (tree: ${tree})"
    # shellcheck disable=SC2086
    kill -TERM ${tree} 2>/dev/null || true
    for i in $(seq 1 45); do
      alive=0; for p in ${tree}; do kill -0 "${p}" 2>/dev/null && alive=1; done
      [[ "${alive}" == 0 ]] && break
      sleep 2
    done
    for p in ${tree}; do kill -KILL "${p}" 2>/dev/null || true; done
  else
    log "server pid ${SERVER_PID} is not running"
  fi
  rm -f "${PIDF}"
  if [[ -n "${gpu}" ]]; then
    u=99999
    for j in $(seq 1 30); do u="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}" | tr -d ' ' || echo 99999)"; [[ "${u}" -lt 2048 ]] && break; sleep 4; done
    if [[ "${u}" -lt 2048 ]]; then log "GPU ${gpu} released (${u} MiB used)"; else log "WARNING: GPU ${gpu} still has ${u} MiB in use -- check for orphan EngineCore processes"; fi
  fi
  exit 0
fi
[[ "${CMD}" == start ]] || die "unknown command '${CMD}' (start|stop|status)"
[[ -n "${ARM}" && -n "${GPU}" && -n "${PORT}" ]] || usage
[[ "${GPU}" =~ ^[0-9]+$ && "${PORT}" =~ ^[0-9]+$ ]] || die "--gpu and --port must be integers"
[[ "${MAX_MODEL_LEN}" =~ ^[0-9]+$ ]] || die "--max-model-len must be an integer"

# ---- arm spec: tag|mode|passes|ckpt[|options] (same grammar and checks as bench/common.py ArmSpec.parse / automationbench.sh) ----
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
if [[ "${BASE}" == fp8 ]]; then MODEL="${FP8_MODEL}"; fi
[[ -f "${MODEL}/config.json" ]] || die "model directory has no config.json: ${MODEL}"
[[ -d "${HF_HOME}/hub" ]] || die "HF_HOME=${HF_HOME} has no hub/ (export HF_HOME=/dev/shm/hf)"
mkdir -p "${OUT}"
SERVE_LOG="${OUT}/serve_${TAG}.log"; PIDF="${OUT}/serve_${TAG}.pid"; META="${OUT}/serve_${TAG}.json"
if [[ -f "${PIDF}" ]] && kill -0 "$(cat "${PIDF}")" 2>/dev/null; then die "a server for ${TAG} is already running (pid $(cat "${PIDF}"), ${PIDF})"; fi
used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU}" | tr -d ' ')"
[[ "${used}" -lt 2048 ]] || die "GPU ${GPU} has ${used} MiB in use -- not free"

# ---- server: same engine settings as bench/common.py build_engine() / automationbench.sh, one topology per server ----
ple_host=true   # the PLE n-gram table is offloaded for every base, the FP8 checkpoint's FP8 table included
for v in $(env | sed -n 's/^\(VLLM_LOOPED_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "${v}"; done   # never inherit topology settings
SERVE_ENV=(CUDA_VISIBLE_DEVICES="${GPU}" HF_HOME="${HF_HOME}" HF_HUB_OFFLINE=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 VLLM_WORKER_MULTIPROC_METHOD=spawn)
# --tokenizer-mode qwen4 for EVERY arm (the native Qwen4 chat renderer; identical rendering for all arms -- see automationbench.sh)
SERVE_ARGS=("${MODEL}" --served-model-name "${TAG}" --host 127.0.0.1 --port "${PORT}" --trust-remote-code --seed 0 --tokenizer-mode qwen4
  --max-model-len "${MAX_MODEL_LEN}" --max-num-seqs 32 --gpu-memory-utilization 0.90 --disable-prefix-caching --disable-flashinfer-autotune
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
  --additional-config '{"gdn_prefill_backend":"triton"}'
  --attention-config '{"indexer_kv_dtype":"fp8"}'
  --engram-config "{\"cpu_offload\":${ple_host},\"disk_offload\":${ple_host},\"dp_shared_memory\":false}"
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --disable-log-requests)
HF_OVR=""
if [[ "${MODE}" != stock ]]; then
  SERVE_ENV+=(VLLM_LOOPED_CKPT="${CKPT}" VLLM_LOOPED_NO_AUTO_DOWNLOAD=1 VLLM_LOOPED_CD_OMEGA="${CD_OMEGA}")
  if [[ -n "${CD_REF}" ]]; then SERVE_ENV+=(VLLM_LOOPED_CD_REF="${CD_REF}"); fi
  if [[ "${MODE}" == control ]]; then SERVE_ENV+=(VLLM_LOOPED_CONTROL_T1=1 VLLM_LOOPED_NUM_PASSES=1); else SERVE_ENV+=(VLLM_LOOPED_NUM_PASSES="${PASSES}"); fi
  HF_OVR='"architectures":["LoopedQwen4MoeForCausalLM"]'
fi
QSA_N=""
if [[ "${PLE}" == off ]]; then SERVE_ENV+=(VLLM_QWEN4_ABLATE_PLE=1); fi
if [[ -n "${QSA_BUDGET}" ]]; then
  QSA_N="${QSA_BUDGET}"; [[ "${QSA_BUDGET}" == dense ]] && QSA_N=$(( (MAX_MODEL_LEN + 3) / 4 * 4 ))
  SERVE_ENV+=(VLLM_QWEN4_QSA_BUDGET="${QSA_N}")
  HF_OVR+="${HF_OVR:+,}\"text_config\":{\"indexer_budget\":${QSA_N}}"
fi
if [[ -n "${HF_OVR}" ]]; then SERVE_ARGS+=(--hf-overrides "{${HF_OVR}}"); fi

log "arm ${TAG} (${MODE}, passes=${PASSES}, ckpt=${CKPT}, loopcd omega=${CD_OMEGA}${CD_REF:+ ref=${CD_REF}}, ple=${PLE}, qsa_budget=${QSA_N:-default}, base=${BASE}) on GPU ${GPU}, port ${PORT}, max_model_len ${MAX_MODEL_LEN}; serve log ${SERVE_LOG}"
[[ -n "${VLLM_API_KEY:-}" ]] && log "VLLM_API_KEY is set: the server requires a bearer token" || log "WARNING: VLLM_API_KEY is not set -- the server accepts unauthenticated requests"
setsid env "${SERVE_ENV[@]}" "${VLLM_SERVE}" "${SERVE_ARGS[@]}" > "${SERVE_LOG}" 2>&1 < /dev/null &
SERVER_PID=$!
echo "${SERVER_PID}" > "${PIDF}"
printf '{"tag": "%s", "arm": "%s", "gpu": %s, "port": %s, "pid": %s, "model": "%s", "base": "%s", "max_model_len": %s, "cd_omega": %s, "cd_ref": "%s", "ple": "%s", "qsa_budget": %s, "auth": "%s", "started_utc": "%s"}\n' \
  "${TAG}" "${ARM}" "${GPU}" "${PORT}" "${SERVER_PID}" "${MODEL}" "${BASE}" "${MAX_MODEL_LEN}" "${CD_OMEGA}" "${CD_REF:-none}" "${PLE}" "${QSA_N:-null}" "$([[ -n "${VLLM_API_KEY:-}" ]] && echo bearer || echo none)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${META}"

deadline=$(( SECONDS + READY_TIMEOUT ))
until curl -sf -H "Authorization: Bearer ${VLLM_API_KEY:-none}" "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "\"${TAG}\""; do
  kill -0 "${SERVER_PID}" 2>/dev/null || { tail -n 40 "${SERVE_LOG}" >&2; rm -f "${PIDF}"; die "server exited during startup (see ${SERVE_LOG})"; }
  (( SECONDS < deadline )) || die "server not ready after ${READY_TIMEOUT}s (see ${SERVE_LOG})"
  sleep 10
done
log "server ready ($(grep -c 'engine ready\|Application startup complete' "${SERVE_LOG}" || true) startup markers)"
# ---- verification of the serve log, verbatim from bench/automationbench.sh ----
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
if [[ "${BASE}" == fp8 ]]; then
  grep -q "quantization=fp8" "${SERVE_LOG}" || die "base=fp8 but the engine did not report quantization=fp8 (see ${SERVE_LOG})"
  grep -q "model='${MODEL}'" "${SERVE_LOG}" || die "base=fp8 but the engine did not report model='${MODEL}' (see ${SERVE_LOG})"
else
  grep -q "quantization=fp8" "${SERVE_LOG}" && die "the engine reports quantization=fp8 although the arm serves the BF16 snapshot (see ${SERVE_LOG})"
fi
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/v1/models" || true)"
  [[ "${code}" == 401 ]] || die "VLLM_API_KEY is set but an unauthenticated request got HTTP ${code}, not 401"
fi
log "server verified: ${TAG} on 127.0.0.1:${PORT} (pid ${SERVER_PID})"
