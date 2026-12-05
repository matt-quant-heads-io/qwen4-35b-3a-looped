#!/bin/bash
# Serving sanity check of the moved plugin pin (upstream 33bc0da): load the RELEASED 4-mixer adapter
# (sliderforthewin/Looped-Qwen4-35B-A3B ckpt_best_alesha_v3, mixers on L15/19/23/27 only) through the benchmark
# engine builder at T=3 exactly as the sweeps do, greedy-decode two short prompts, and show the plugin's adapter-load
# lines. Runs from the MAIN checkout. Usage: GPU=5 ref_adapter_serve_check.sh
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
GPU=${GPU:?set GPU=<index>}; L=/dev/shm/logs/adapter_study; mkdir -p "$L"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' '); (( used < 1000 )) || { echo "GPU $GPU busy (${used} MiB)"; exit 3; }
CKPT=/dev/shm/hf/ref_adapter/ckpt_best_alesha_v3.safetensors
[[ -f "$CKPT" && -f "${CKPT%.safetensors}.json" ]] || { echo "reference adapter + sidecar missing"; exit 3; }
CUDA_VISIBLE_DEVICES=$GPU HF_HOME=/dev/shm/hf /opt/vllm/bin/python -u "/tmp/claude-0/-workspace-qwen4-35b-3a-looped--claude-worktrees-sharp-goldberg-27fd28/d15cc302-a230-4a15-8780-27477815cbf5/scratchpad/ref_adapter_serve_check.py" "$CKPT" > "$L/ref_adapter_serve_check.log" 2>&1
rc=$?
echo "== plugin / adapter lines =="; grep -i -E 'looped|adapter|mixer|core_steps|passes|identity' "$L/ref_adapter_serve_check.log" | grep -v -E 'WARNING.*deprecat|Unknown vLLM environment' | head -n 14 | cut -c1-220
echo "== answers =="; grep -E '^\[serve-check\]|Traceback|Error' "$L/ref_adapter_serve_check.log" | tail -n 6 | cut -c1-220
echo "rc=$rc"; exit $rc
