#!/usr/bin/env bash
# Source this file (`. scripts/hf_env.sh`). It exports ONLY `HF_TOKEN` from the repo's
# `.env`; nothing else in that file is read or exported. It also sets the cache locations
# every stage uses on this instance (the 32 GB root disk cannot hold model weights, so the
# Hugging Face cache lives on the RAM-backed tmpfs at /dev/shm).

_hf_env_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_hf_env_file="${_hf_env_root}/.env"
if [ -r "${_hf_env_file}" ]; then
  _hf_env_tok="$(sed -n 's/^HF_TOKEN=//p' "${_hf_env_file}" | head -n 1 | tr -d '"'"'"' \r')"
  if [ -n "${_hf_env_tok}" ]; then
    export HF_TOKEN="${_hf_env_tok}"
  fi
  unset _hf_env_tok
fi
unset _hf_env_root _hf_env_file

# Forced, not defaulted: the instance pre-sets HF_HOME=/workspace/.hf_home, which is the 32 GB root disk.
export HF_HOME=/dev/shm/hf
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_DISABLE_TELEMETRY=1
