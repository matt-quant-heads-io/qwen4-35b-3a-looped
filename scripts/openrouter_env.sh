#!/usr/bin/env bash
# Source this file (`. scripts/openrouter_env.sh`). It exports ONLY `OPENROUTER_API_KEY` from the
# repo's `.env` (same pattern as scripts/hf_env.sh); nothing else in that file is read or exported.
_or_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_or_file="${_or_root}/.env"
if [ -r "${_or_file}" ]; then
  _or_key="$(sed -n 's/^OPENROUTER_API_KEY=//p' "${_or_file}" | head -n 1 | tr -d '"'"'"' \r')"
  if [ -n "${_or_key}" ]; then
    export OPENROUTER_API_KEY="${_or_key}"
  fi
  unset _or_key
fi
unset _or_root _or_file
