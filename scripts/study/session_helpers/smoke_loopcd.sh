#!/bin/bash
# Scratchpad smoke (not in git): the LoopCD arm spec through gpqa (2 items) and ref (1 item of a direct + a thinking suite)
# on GPU 2 from the MAIN checkout, to verify the plugin reports cd_omega=0.150 / ref first and the per-batch omega toggle.
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
export HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
S=/dev/shm/bench/_smoke_loopcd; rm -rf "$S"; mkdir -p "$S/gpqa" "$S/ref/_cache"
cp /dev/shm/bench/adapter_study/stock/ref_suites/_cache/*.parquet "$S/ref/_cache/" && chown -R grader "$S/ref"
CK=/dev/shm/runs/adapter_study/loop_t3/ckpt_best_alesha_v3.safetensors
ARM="loopcd_t3|looped|3|$CK|cd_omega=0.15,cd_ref=first"
ts() { date -u +%FT%TZ; }
echo "[$(ts)] smoke A: gpqa --limit 2 with '$ARM'"
CUDA_VISIBLE_DEVICES=2 /opt/vllm/bin/python -u bench/gpqa_diamond.py --arms "$ARM" --limit 2 --out "$S/gpqa" > "$S/gpqa.log" 2>&1; echo "[$(ts)] smoke A exit $?"
grep -h -E 'Loaded [A-Za-z0-9_]* adapters|LoopCD omega=|engine reports|^\[gpqa\]|\[bench\] generated|Traceback|Error' "$S/gpqa.log" | cut -c1-400 | head -n 20
echo "[$(ts)] smoke B: ref --limit 1 humaneval_plus_direct,aime_2025_official (two batches: omega 0 then 0.15)"
CUDA_VISIBLE_DEVICES=2 scripts/as_grader.sh /opt/vllm/bin/python -u bench/ref_suites.py --arms "$ARM" --out "$S/ref" --limit 1 --suites humaneval_plus_direct,aime_2025_official > "$S/ref.log" 2>&1; echo "[$(ts)] smoke B exit $?"
grep -h -E 'Loaded [A-Za-z0-9_]* adapters|LoopCD omega=|engine reports|^\[ref\]|Traceback|Error' "$S/ref.log" | cut -c1-400 | head -n 30
echo "[$(ts)] SMOKE DONE"
