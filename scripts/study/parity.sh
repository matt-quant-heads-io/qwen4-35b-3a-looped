#!/bin/bash
# Trainer / serving parity for one adapter: the PyTorch trainer's held-out NLL (from the stored anchors and with the
# prelude run live) against the vLLM serving plugin's teacher-forced NLL on identical token ids, plus the causality
# test. Three runs on one GPU, one after the other (each builds its own model / engine):
#   1. bench/parity_probe_torch.py   (trainer venv)  -> $P/torch_<adapter>.json
#   2. bench/parity_probe_vllm.py    stock topology  -> $P/vllm_stock_<adapter>.json   (plugin-free engine, T=1)
#   3. bench/parity_probe_vllm.py    looped topology -> $P/vllm_<adapter>.json         (plugin, adapter at its depth)
#   4. bench/parity_summary.py                        -> $P/summary_<adapter>.json     (table read by the results)
# Runs from the MAIN checkout.   Usage: GPU=<i> ADAPTER=<ref|loop_t2|loop_t3|glm_t2> [BASE=fp8] scripts/study/parity.sh
# BASE=fp8 (the FP8 serving pass): steps 2-3 serve the official FP8 checkpoint (arm option base=fp8) and write *_<adapter>_fp8.json;
# step 1 (the trainer, BF16 base: what the adapter was trained against) is reused from torch_<adapter>.json when it exists.
set -euo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
GPU=${GPU:?set GPU=<index>}; ADAPTER=${ADAPTER:?set ADAPTER=ref|loop_t2|loop_t3|glm_t2}; BASE=${BASE:-bf16}
case "$BASE" in bf16) OPT=""; SUF="" ;; fp8) OPT="|base=fp8"; SUF="_fp8" ;; *) echo "BASE must be bf16 or fp8"; exit 2 ;; esac
P=/dev/shm/bench/parity; L=/dev/shm/logs/adapter_study; A=/dev/shm/data/anchors_b12
PY_TRAIN=/dev/shm/venv/looptrain/bin/python; PY_VLLM=/opt/vllm/bin/python
export PYTHONPATH=/workspace/qwen4-35b-3a-looped/third_party/loopedqwen_next/src HF_HOME=/dev/shm/hf HF_HUB_OFFLINE=1
case "$ADAPTER" in
  ref)     CK=/dev/shm/hf/ref_adapter/ckpt_best_alesha_v3.safetensors; T=3; TAG=ref_t3 ;;
  loop_t2) CK=/dev/shm/runs/adapter_study/loop_t2/ckpt_best_alesha_v3.safetensors; T=2; TAG=loop_t2 ;;
  loop_t3) CK=/dev/shm/runs/adapter_study/loop_t3/ckpt_best_alesha_v3.safetensors; T=3; TAG=loop_t3 ;;
  glm_t2)  CK=/dev/shm/runs/adapter_study/glm_t2/ckpt_best_alesha_v3.safetensors; T=2; TAG=glm_t2 ;;   # GLM-style residual_refine arm
  *) echo "unknown ADAPTER $ADAPTER"; exit 2 ;;
esac
[[ -f "$CK" && -f "${CK%.safetensors}.json" ]] || { echo "adapter + sidecar missing: $CK"; exit 3; }
[[ -d "$A/val" || -d "$A" ]] || { echo "anchor store $A missing (run scripts/study/build_rows_and_anchors.sh first)"; exit 3; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' '); (( used < 1000 )) || { echo "GPU $GPU busy (${used} MiB)"; exit 3; }
mkdir -p "$P" "$L"
ts() { date -u +%FT%TZ; }
echo "[$(ts)] parity for $ADAPTER ($CK, T=$T) on GPU $GPU; base $BASE; main HEAD $(git rev-parse --short HEAD)"
if [[ "$BASE" == fp8 && -f "$P/torch_$ADAPTER.json" ]]; then
  echo "[$(ts)] 1/4 trainer probe: reusing $P/torch_$ADAPTER.json (the trainer side is the BF16 base the adapter was trained against)"
else
echo "[$(ts)] 1/4 trainer probe"
CUDA_VISIBLE_DEVICES=$GPU "$PY_TRAIN" -u bench/parity_probe_torch.py --ckpt "$CK" --anchor-store "$A" --core-start 12 --depths 1,2,3 \
  --out "$P/torch_$ADAPTER.json" > "$L/parity_torch_$ADAPTER.log" 2>&1
fi
grep -E 'token-weighted|causality item' "$L/parity_torch_$ADAPTER.log" | cut -c1-300
echo "[$(ts)] 2/4 vLLM stock topology"
CUDA_VISIBLE_DEVICES=$GPU "$PY_VLLM" -u bench/parity_probe_vllm.py --items "$P/torch_$ADAPTER.json" --arms "stock$SUF|stock|1|none$OPT" \
  --out "$P/vllm_stock_$ADAPTER$SUF.json" > "$L/parity_vllm_stock_$ADAPTER$SUF.log" 2>&1
grep -E '^\[parity-vllm\]|\[bench\] base' "$L/parity_vllm_stock_$ADAPTER$SUF.log" | cut -c1-200
echo "[$(ts)] 3/4 vLLM looped topology"
CUDA_VISIBLE_DEVICES=$GPU "$PY_VLLM" -u bench/parity_probe_vllm.py --items "$P/torch_$ADAPTER.json" --arms "$TAG$SUF|looped|$T|$CK$OPT" \
  --out "$P/vllm_$ADAPTER$SUF.json" > "$L/parity_vllm_$ADAPTER$SUF.log" 2>&1
grep -E '^\[parity-vllm\]|Loaded .* adapters|\[bench\] base' "$L/parity_vllm_$ADAPTER$SUF.log" | cut -c1-240
echo "[$(ts)] 4/4 summary"
"$PY_VLLM" -I bench/parity_summary.py --torch "$P/torch_$ADAPTER.json" --vllm "$P/vllm_stock_$ADAPTER$SUF.json" "$P/vllm_$ADAPTER$SUF.json" --out "$P/summary_$ADAPTER$SUF.json"
echo "[$(ts)] PARITY DONE $ADAPTER (base $BASE)"
