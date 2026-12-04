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
# writable HOME and cache directory on /dev/shm. Nothing else from the caller's environment (in
# particular no HF_TOKEN) is passed through.
#
#   scripts/as_grader.sh /opt/vllm/bin/vllm-python some_script.py ...
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if ! id grader >/dev/null 2>&1; then
  useradd --system --no-create-home --shell /usr/sbin/nologin grader
fi
GRADER_HOME=/dev/shm/grader
mkdir -p "${GRADER_HOME}/.cache"
chown -R grader:grader "${GRADER_HOME}"

SITE_PKGS="$(/opt/vllm/bin/python -c 'import site; print(site.getsitepackages()[0])')"
if [ ! -e "${SITE_PKGS}/sitecustomize.py" ]; then
  ln -s "${ROOT}/scripts/sandbox_sitecustomize.py" "${SITE_PKGS}/sitecustomize.py"
fi

exec runuser -u grader -- env -i \
  HOME="${GRADER_HOME}" \
  XDG_CACHE_HOME="${GRADER_HOME}/.cache" \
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
  bash -c 'ulimit -u 4096 -c 0; exec "$@"' -- "$@"
