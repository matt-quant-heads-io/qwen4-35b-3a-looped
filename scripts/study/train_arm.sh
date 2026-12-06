#!/bin/bash
# Train ONE isolated loop arm with the recipe recorded in the vendored code (third_party/loopedqwen/scripts/
# runpod_qwen4_35b_smart.py @ upstream 33bc0da -> loopedqwen_next/scripts/train_fp8_sft.py), one trained depth per
# arm. Differences from the recorded command, identical for both arms: --train-passes T (one depth), --select-depth T
# (ckpt_best and budget guard on the arm's own depth; local trainer patch), --freeze-lora-steps = --steps (LoRA frozen
# for the whole run: Open-Channel Phase A only, so the adapter is entry + four mixers and the zero LoRA tensors are
# inert), and a BF16 base snapshot instead of the FP8 repo. Runs from the MAIN checkout on one GPU.
#   T=2 GPU=0 train_arm.sh          # full arm -> /dev/shm/runs/adapter_study/loop_t2
#   SMOKE=1 T=3 GPU=6 train_arm.sh  # 2-step smoke -> /dev/shm/runs/_smoke/trainer_smoke_t3 (eval every step, guard off)
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
T=${T:?set T=2 or T=3}; GPU=${GPU:?set GPU=<index>}
[[ "$T" == 2 || "$T" == 3 ]] || { echo "T must be 2 or 3"; exit 3; }
SNAP=/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920
A=/dev/shm/data/anchors_b12; L=/dev/shm/logs/adapter_study; PY=/dev/shm/venv/looptrain/bin/python
export PYTHONPATH=/workspace/qwen4-35b-3a-looped/third_party/loopedqwen_next/src
if [[ "${SMOKE:-0}" == 1 ]]; then
  OUT=/dev/shm/runs/_smoke/trainer_smoke_t$T; STEPS=2; LOG=$L/trainer_smoke_t$T.log
  EXTRA=(--eval-every 1 --abort-check-step 1 --abort-min-loop-gain -1)
else
  OUT=/dev/shm/runs/adapter_study/loop_t$T; STEPS=240; LOG=$L/train_loop_t$T.log
  EXTRA=(--eval-every 40 --abort-check-step 60 --abort-min-loop-gain 0.001)
fi
ts() { date -u +%FT%TZ; }
[[ -d "$A/entries" || -f "$A/index.jsonl" || -d "$A" ]] || { echo "anchor store missing: $A"; exit 3; }
[[ -e "$OUT" ]] && { echo "$OUT already exists; refusing to overwrite"; exit 3; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' '); (( used < 1000 )) || { echo "GPU $GPU busy (${used} MiB)"; exit 3; }
pgrep -f "train_fp8_sft.py.*loop_t$T\b" >/dev/null && { echo "an arm T=$T trainer is already running"; exit 3; }
mkdir -p "$OUT" "$L"
cat > "$OUT/launch_command.txt" <<CMD
# $(ts) main HEAD $(git rev-parse HEAD) GPU $GPU trainer blob $(git hash-object third_party/loopedqwen_next/scripts/train_fp8_sft.py)
CUDA_VISIBLE_DEVICES=$GPU $PY -u third_party/loopedqwen_next/scripts/train_fp8_sft.py \
  --model-path $SNAP --anchor-store $A --out-dir $OUT \
  --core-start 12 --core-end 28 --mixer-layers 15,19,23,27 --mixer-source core_exit \
  --coda-lora-layers 8 --gate-lora-rank 16 --delta-rms-match --freeze-lora-steps $STEPS --steps $STEPS \
  --pack-len 8192 --grad-accum 4 --lr 1.0e-4 --lora-lr 2.5e-5 --gate-lr-mult 12.0 --warmup-steps 15 \
  --anchor-dropout 0.20 --lam-kl 0.18 --lam-stop 0.04 --ret-frac 0.22 --train-passes $T --select-depth $T --pin-layers all \
  --seed 42 ${EXTRA[*]}
CMD
CUDA_VISIBLE_DEVICES=$GPU setsid nohup "$PY" -u third_party/loopedqwen_next/scripts/train_fp8_sft.py \
  --model-path "$SNAP" --anchor-store "$A" --out-dir "$OUT" \
  --core-start 12 --core-end 28 --mixer-layers 15,19,23,27 --mixer-source core_exit \
  --coda-lora-layers 8 --gate-lora-rank 16 --delta-rms-match --freeze-lora-steps "$STEPS" --steps "$STEPS" \
  --pack-len 8192 --grad-accum 4 --lr 1.0e-4 --lora-lr 2.5e-5 --gate-lr-mult 12.0 --warmup-steps 15 \
  --anchor-dropout 0.20 --lam-kl 0.18 --lam-stop 0.04 --ret-frac 0.22 --train-passes "$T" --select-depth "$T" --pin-layers all \
  --seed 42 "${EXTRA[@]}" > "$LOG" 2>&1 < /dev/null &
sleep 2
echo "[$(ts)] arm T=$T launched on GPU $GPU (pid $(pgrep -f "train_fp8_sft.py.*$OUT" | head -n 1)); out $OUT; log $LOG"
