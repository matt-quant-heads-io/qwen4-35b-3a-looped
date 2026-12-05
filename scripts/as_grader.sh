#!/bin/bash
# Run a command as the unprivileged `grader` user with sandbox limits for generated code.
#
# Model-generated code is executed during trace distillation (rejection sampling) and during
# benchmark grading. There is no container sandbox on this instance, so those processes run as a
# system account with no sudo, no home directory on disk and a nologin shell, and every child
# interpreter that runs generated code is capped by scripts/sandbox_sitecustomize.py (address
# space, CPU time, file size, process count), which only activates under LOOPED_SANDBOX_LIMITS=1.
#
# The command keeps the caller's PATH / PYTHONPATH / CUDA_VISIBLE_DEVICES / HF_HOME and gets a
# writable HOME and cache directory under /tmp. Nothing else from the caller's environment (in
# particular no HF_TOKEN) is passed through.
#
# The home must live on an exec-capable filesystem: Triton and torch.compile write JIT-compiled
# shared objects under $HOME/.triton and $HOME/.cache/vllm, and /dev/shm is mounted noexec on
# this instance (dlopen fails with "failed to map segment from shared object").
#
#   scripts/as_grader.sh /opt/vllm/bin/vllm-python some_script.py ...
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if ! id grader >/dev/null 2>&1; then
  useradd --system --no-create-home --shell /usr/sbin/nologin grader
fi
GRADER_HOME=/tmp/grader
mkdir -p "${GRADER_HOME}/.cache" "${GRADER_HOME}/.triton"
chown -R grader:grader "${GRADER_HOME}"

SITE_PKGS="$(/opt/vllm/bin/python -c 'import site; print(site.getsitepackages()[0])')"
if [ ! -e "${SITE_PKGS}/sitecustomize.py" ]; then
  ln -s "${ROOT}/scripts/sandbox_sitecustomize.py" "${SITE_PKGS}/sitecustomize.py"
fi

# Pipeline knobs read by the vendored scripts (LOOPED_ROLLOUT_GPUS, LOOPED_ENGRAM_DISK_OFFLOAD,
# LOOPED_VLLM_CACHE_BASE, LOOPED_ROLLOUT_MAX_NUM_SEQS, ...) are passed through when the caller
# exported them; the two sandbox variables below are always set here and never inherited.
PASSTHRU=()
for k in $(compgen -e); do
  case "${k}" in
    LOOPED_SANDBOX_LIMITS|LOOPED_SANDBOX_TRUSTED) ;;
    LOOPED_*) PASSTHRU+=("${k}=${!k}") ;;
  esac
done

# RLIMIT_NPROC (`ulimit -u`) is checked at clone() against ALL tasks (threads included) of the grader
# uid. A vLLM engine holds ~630 threads, so the former 4096 cap failed ("libgomp: Thread creation
# failed: Resource temporarily unavailable") once six rollout shards, two benchmark engines and the
# teacher were alive at once; 16384 keeps a fork-bomb cap (the container allows 62,720 pids) with
# room for the study's concurrent engines. scripts/sandbox_sitecustomize.py caps generated code at
# the same number.
exec runuser -u grader -- env -i \
  "${PASSTHRU[@]}" \
  HOME="${GRADER_HOME}" \
  XDG_CACHE_HOME="${GRADER_HOME}/.cache" \
  TRITON_CACHE_DIR="${GRADER_HOME}/.triton" \
  TMPDIR="${TMPDIR:-/tmp}" \
  PATH="${PATH}" \
  PYTHONPATH="${PYTHONPATH:-}" \
  PYTHONUNBUFFERED=1 \
  HF_HOME="${HF_HOME:-/dev/shm/hf}" \
  HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}" \
  VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}" \
  LOOPED_SANDBOX_LIMITS=1 \
  LOOPED_SANDBOX_TRUSTED="${ROOT}" \
  bash -c 'ulimit -u 16384 -c 0; exec "$@"' -- "$@"
