#!/usr/bin/env bash
# Source this file (`. scripts/openai_env.sh`). It exports ONLY `OPENAI_API_KEY` from the repo's `.env`
# (same pattern as scripts/hf_env.sh and scripts/openrouter_env.sh); nothing else in that file is read or
# exported. The only consumer is bench/automationbench.sh: the AutomationBench harness's in-world tools
# (its simulated ChatGPT tool and the Salesforce SOQL/SOSL fallbacks) call the real OpenAI API, as the
# upstream README assumes. No grader and no model under test ever sees this key.
_oa_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_oa_file="${_oa_root}/.env"
if [ -r "${_oa_file}" ]; then
  _oa_key="$(sed -n 's/^OPENAI_API_KEY=//p' "${_oa_file}" | head -n 1 | tr -d '"'"'"' \r')"
  if [ -n "${_oa_key}" ]; then
    export OPENAI_API_KEY="${_oa_key}"
  fi
  unset _oa_key
fi
unset _oa_root _oa_file
