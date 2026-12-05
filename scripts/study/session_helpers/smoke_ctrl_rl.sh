#!/usr/bin/env bash
# Smoke: control-policy RL path (d=1 rollouts + Kimi judge, then 2 GSPO steps through forward_control_t1) on GPU 0.
set -uo pipefail
ROOT=/workspace/qwen4-35b-3a-looped
VENDOR=$ROOT/third_party/loopedqwen
MODEL_HF=/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920
MODEL_MLX=/dev/shm/qwen4_35b_mlx_bf16
CTRL=/dev/shm/runs/_obsolete_qwen4_teacher/v3_recipe/control_t1_4k/ckpt_600.safetensors
POOL=/dev/shm/data/v3_bugopt/rlvr_pool.jsonl
OUT=/dev/shm/runs/_smoke/ctrl_rl
mkdir -p "$OUT"; chown -R grader:grader "$OUT"
cd "$ROOT" && . scripts/openrouter_env.sh
( cd "$VENDOR" && printf '%s\n' "$OPENROUTER_API_KEY" | env -u OPENROUTER_API_KEY \
  HF_HOME=/dev/shm/hf CUDA_VISIBLE_DEVICES=0 LOOPED_ROLLOUT_GPUS=0 LOOPED_ENGRAM_DISK_OFFLOAD=1 LOOPED_VLLM_CACHE_BASE=/tmp/grader LOOPED_ROLLOUT_MAX_NUM_SEQS=48 \
  "$ROOT/scripts/as_grader.sh" /opt/vllm/bin/python -u scripts/train_v3_rlvr.py --phase rollouts \
    --model "$MODEL_HF" --resume "$CTRL" --rlvr-pool "$POOL" \
    --num-prompts 6 --group-size 2 --thinking-mix 0.75 --t2-prob 0.70 --seq-len 4096 --seed 42 --recipe v3 \
    --policy-control-t1 --judge kimi --judge-workers 16 --api-key-stdin --overwrite-rollouts --out "$OUT" ) > /dev/shm/logs/smoke_ctrl_rl_rollouts.log 2>&1
rc=$?; echo "rollouts exit $rc"; unset OPENROUTER_API_KEY
grep -n "rlvr-rollouts\]" /dev/shm/logs/smoke_ctrl_rl_rollouts.log | tail -n 25
[ $rc -eq 0 ] || exit $rc
( cd "$VENDOR" && CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 /opt/mlx/bin/python -u scripts/train_v3_rlvr.py --phase update \
    --model "$MODEL_HF" --mlx-model "$MODEL_MLX" --resume "$CTRL" --mtp-weights "$MODEL_MLX/model-mtp.safetensors" \
    --rlvr-pool "$POOL" --cot-ret /dev/shm/data/gsm8k_train.parquet \
    --num-prompts 6 --group-size 2 --steps 2 --grad-accum 2 --seq-len 4096 --delta-chunk-size 128 \
    --kl-window 256 --lr 1.2e-5 --lora-lr 4e-6 --eps-clip 0.20 --beta-ref 0.04 \
    --lam-kl 0.20 --lam-mtp 0.12 --ret-frac 0.20 --recipe v3 --memory-limit-gb 90 --ckpt-every 125 --seed 42 \
    --policy-control-t1 --out "$OUT" ) > /dev/shm/logs/smoke_ctrl_rl_update.log 2>&1
rc=$?; echo "update exit $rc"; tail -n 12 /dev/shm/logs/smoke_ctrl_rl_update.log
