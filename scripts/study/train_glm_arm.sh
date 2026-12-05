#!/bin/bash
# Train the GLM-5.4-style arm of the adapter study (author's instruction of 2026-12-05 12:56 UTC: "implement glm 5.4's
# looping mechanism"): the same core block (L12..27) run T=2 times as plain recurrence -- pass 2 starts from pass 1's output,
# no workspace entry, no cross-pass mixers -- with GLM's "damp gate" modelled as one zero-initialised gate vector per extra
# pass over the 4-stream residual, s_2 = s_1 + g * (F(s_1) - s_1), and the recipe's LoRA set (core extra-pass LoRA rank 16
# incl. router rank 16, coda LoRA rank 16 on 8 layers) trained from step 1 as the frozen-base surrogate of GLM's continued
# training of the shared block. Trainer mode `--loop-mode residual_refine` (vendored trainer, local patch; served by the
# vllm_looped_qwen38 plugin's existing `residual_refine` mode). Everything else is the study recipe of train_arm.sh:
# same data, 240 steps x 4 x 8192, lr 1e-4 (gate group x12), lora-lr 2.5e-5, warmup 15, lam-kl 0.18, lam-stop 0.04,
# ret-frac 0.22, seed 42, eval every 40, budget guard loop_gain_t2 >= 0.001 at step 60. Differences, all forced by the
# mechanism: --loop-mode residual_refine, --mixer-layers '' (no mixers), --anchor-dropout 0 (an entry mechanism),
# --freeze-lora-steps 0 (the LoRA IS the weight adaptation here). Runs from the MAIN checkout on one GPU.
#   GPU=0 train_glm_arm.sh            # full arm -> /dev/shm/runs/adapter_study/glm_t2
#   SMOKE=1 GPU=6 train_glm_arm.sh    # 2-step smoke -> /dev/shm/runs/_smoke/trainer_smoke_glm_t2 (eval every step, guard off)
set -uo pipefail
cd /workspace/qwen4-35b-3a-looped || exit 2
GPU=${GPU:?set GPU=<index>}; T=${T:-2}
[[ "$T" == 2 || "$T" == 3 ]] || { echo "T must be 2 or 3"; exit 3; }
SNAP=/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920
A=/dev/shm/data/anchors_b12; L=/dev/shm/logs/adapter_study; PY=/dev/shm/venv/looptrain/bin/python
export PYTHONPATH=/workspace/qwen4-35b-3a-looped/third_party/loopedqwen_next/src
if [[ "${SMOKE:-0}" == 1 ]]; then
  OUT=/dev/shm/runs/_smoke/trainer_smoke_glm_t$T; STEPS=2; LOG=$L/trainer_smoke_glm_t$T.log
  EXTRA=(--eval-every 1 --abort-check-step 1 --abort-min-loop-gain -1)
else
  OUT=/dev/shm/runs/adapter_study/glm_t$T; STEPS=240; LOG=$L/train_glm_t$T.log
  EXTRA=(--eval-every 40 --abort-check-step 60 --abort-min-loop-gain 0.001)
fi
ts() { date -u +%FT%TZ; }
[[ -d "$A" ]] || { echo "anchor store missing: $A"; exit 3; }
[[ -e "$OUT" ]] && { echo "$OUT already exists; refusing to overwrite"; exit 3; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' '); (( used < 1000 )) || { echo "GPU $GPU busy (${used} MiB)"; exit 3; }
pgrep -f "train_fp8_sft.py.*glm_t$T\b" >/dev/null && { echo "a glm_t$T trainer is already running"; exit 3; }
mkdir -p "$OUT" "$L"
cat > "$OUT/launch_command.txt" <<CMD
# $(ts) main HEAD $(git rev-parse HEAD) GPU $GPU trainer blob $(git hash-object third_party/loopedqwen_next/scripts/train_fp8_sft.py) model blob $(git hash-object third_party/loopedqwen_next/src/looped_qwen_next/model.py)
CUDA_VISIBLE_DEVICES=$GPU $PY -u third_party/loopedqwen_next/scripts/train_fp8_sft.py \
  --model-path $SNAP --anchor-store $A --out-dir $OUT \
  --loop-mode residual_refine --core-start 12 --core-end 28 --mixer-layers '' --mixer-source core_exit \
  --coda-lora-layers 8 --gate-lora-rank 16 --delta-rms-match --freeze-lora-steps 0 --steps $STEPS \
  --pack-len 8192 --grad-accum 4 --lr 1.0e-4 --lora-lr 2.5e-5 --gate-lr-mult 12.0 --warmup-steps 15 \
  --anchor-dropout 0 --lam-kl 0.18 --lam-stop 0.04 --ret-frac 0.22 --train-passes $T --select-depth $T --pin-layers all \
  --seed 42 ${EXTRA[*]}
CMD
CUDA_VISIBLE_DEVICES=$GPU setsid nohup "$PY" -u third_party/loopedqwen_next/scripts/train_fp8_sft.py \
  --model-path "$SNAP" --anchor-store "$A" --out-dir "$OUT" \
  --loop-mode residual_refine --core-start 12 --core-end 28 --mixer-layers '' --mixer-source core_exit \
  --coda-lora-layers 8 --gate-lora-rank 16 --delta-rms-match --freeze-lora-steps 0 --steps "$STEPS" \
  --pack-len 8192 --grad-accum 4 --lr 1.0e-4 --lora-lr 2.5e-5 --gate-lr-mult 12.0 --warmup-steps 15 \
  --anchor-dropout 0 --lam-kl 0.18 --lam-stop 0.04 --ret-frac 0.22 --train-passes "$T" --select-depth "$T" --pin-layers all \
  --seed 42 "${EXTRA[@]}" > "$LOG" 2>&1 < /dev/null &
sleep 2
echo "[$(ts)] glm_t$T ${SMOKE:+smoke }launched on GPU $GPU (pid $(pgrep -f "train_fp8_sft.py.*$OUT" | head -n 1)); out $OUT; log $LOG"
