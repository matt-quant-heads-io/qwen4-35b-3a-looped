#!/usr/bin/env bash
# Publish the open-channel loop adapters and the study results to the Hugging Face model repo.
#
#   DRY_RUN=1 scripts/study/publish_hf.sh        # stage everything, write the card, list what WOULD be uploaded
#   scripts/study/publish_hf.sh                  # stage + upload (one commit on the Hub)
#   REPO=org/name scripts/study/publish_hf.sh    # another repo (default Msip/Looped-Qwen4-35B-A3B)
#
# Layout on the Hub:  README.md (model card) · loop_t2/ · loop_t3/ (ckpt_best in both formats, sidecars, metrics.jsonl,
# launch_command.txt) · results/ (RESULTS.md, chart.png + .svg, chart_full_protocol.png + .svg, PROTOCOL_adapter_study.md, raw/).
# Only HF_TOKEN is read from .env (via scripts/hf_env.sh); the token is never printed.  The repo's visibility is not changed.
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/hf_env.sh
[ -n "${HF_TOKEN:-}" ] || { echo "[publish] HF_TOKEN not set (scripts/hf_env.sh reads it from .env)" >&2; exit 2; }

REPO="${REPO:-Msip/Looped-Qwen4-35B-A3B}"
RUNS="${RUNS:-/dev/shm/runs/adapter_study}"
PUB=results/adapters_study            # gitignored (results/adapters_*/): adapters never enter git
STAGE="${PUB}/_hf_stage"
PY=/opt/vllm/bin/python

for T in 2 3; do
  src="${RUNS}/loop_t${T}"; dst="${PUB}/loop_t${T}"
  mkdir -p "${dst}"
  for f in ckpt_best_alesha_v3.safetensors ckpt_best_alesha_v3.json ckpt_best.safetensors ckpt_best.json launch_command.txt metrics.jsonl; do
    [ -f "${src}/${f}" ] || { echo "[publish] missing ${src}/${f}" >&2; exit 3; }
    cp -f "${src}/${f}" "${dst}/${f}"
  done
done
for f in results/RESULTS.md results/chart.png results/chart.svg results/chart_full_protocol.png results/chart_full_protocol.svg results/PROTOCOL_adapter_study.md; do
  [ -f "${f}" ] || { echo "[publish] missing ${f} (run scripts/make_results.py / fill_protocol.py first)" >&2; exit 3; }
done

rm -rf "${STAGE}"; mkdir -p "${STAGE}/results"
for T in 2 3; do cp -r "${PUB}/loop_t${T}" "${STAGE}/loop_t${T}"; done
cp -f results/RESULTS.md results/chart.png results/chart.svg results/chart_full_protocol.png results/chart_full_protocol.svg results/PROTOCOL_adapter_study.md "${STAGE}/results/"
[ -d results/raw ] && cp -r results/raw "${STAGE}/results/raw"
# the card's chart path is results/chart.png inside the repo, which the staging layout reproduces
"${PY}" -I scripts/study/hf_model_card.py --stage "${STAGE}" --results results/RESULTS.md --protocol results/PROTOCOL_adapter_study.md --repo "${REPO}"
( cd "${STAGE}" && find . -type f | sort | xargs sha256sum > ../SHA256SUMS.txt )
echo "[publish] staged $(find "${STAGE}" -type f | wc -l) files, $(du -sh "${STAGE}" | cut -f1) under ${STAGE}; checksums in ${PUB}/SHA256SUMS.txt"

if [ "${DRY_RUN:-0}" = "1" ]; then
  ( cd "${STAGE}" && find . -type f -printf '%10s  %p\n' | sort -k2 )
  echo "[publish] DRY RUN: nothing uploaded to ${REPO}"
  exit 0
fi

REV="$(git rev-parse --short HEAD)"
"${PY}" - "${STAGE}" "${REPO}" "${REV}" <<'PY'
import sys
from huggingface_hub import HfApi
stage, repo, rev = sys.argv[1:4]
api = HfApi()  # token from HF_TOKEN in the environment; never printed
who = api.whoami().get("name")
info = api.repo_info(repo, repo_type="model")
print(f"[publish] uploading to {repo} as {who} (private={info.private})")
url = api.upload_folder(folder_path=stage, repo_id=repo, repo_type="model",
                        commit_message=f"Open-channel loop adapters (T=2, T=3) and study results at commit {rev}")
print(f"[publish] done: {url}")
PY
