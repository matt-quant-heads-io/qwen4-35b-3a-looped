#!/usr/bin/env bash
# Looped Qwen4-35B-A3B — the Looped-Qwen3.8-27B v3 / v3.1 training recipe, stage by stage.
#
# Mirrors third_party/loopedqwen/scripts/runpod_v3_train.py (Stage 1A/1B + MTP), runpod_v3_rlvr.py
# (Stage 2 GSPO RLVR) and the documented v3.1 stop-guard continuation, with the hyperparameters of
# the reference run and the trainer that supports the 40-layer `qwen4_moe` trunk
# (third_party/loopedqwen/scripts/train_flash_loop.py). Flags that restore the v3 semantics in that
# trainer (whose defaults are the later v4.1 "open-channel" recipe) are passed explicitly:
#   --no-delta-rms-match --anchor-dropout 0 --freeze-lora-steps 0 --lam-margin 0 --lam-prog 0
#   --elide-think-prob 0 --no-multi-coda-ds --kl-window 256 --kl-topk 128 --gate-lr == --lr
#   --optim-recipe v3 (v3 AdamW groups + global grad clip) --dflash-loss cos (v3 tap loss)
#   and, for Stage 2, --recipe v3 (+0.30 depth-contrastive bonus, 1.15 all-pass advantage,
#   v3 optimizer groups and global clipping in the GSPO update).
#
# Documented adaptations (see results/RESULTS.md):
#   * no private v2 seed adapter (ckpt_600) exists for Qwen4 -> Stage 1A starts from the zero-init
#     adapter, exactly like the Looped-Qwen3.8-Flash-Next replication of the same framework;
#   * the stock Qwen4-35B-A3B MTP head replaces the v2-calibrated Qwen3.8 head as the frozen
#     LoopMTP teacher (`--lam-mtp 0.15`, head frozen);
#   * the SFT stages run 2-way data parallel (NCCL, one micro-batch per rank, gradients averaged
#     across ranks) instead of grad-accum 2 on one GPU: identical effective batch (2), per-step LR
#     schedule and step counts.  The looped arm and the matched d=1 control arm run concurrently
#     (GPUS=0,1 and GPUS=2,3), leaving GPUs 4-7 for the stock-arm benchmarks.
#   * --lam-dflash 0.02 instantiates the 3 DFlash2 residual-tap bridges, so the trainable count
#     is 55,433,856 (54,641,280 without them).
#
# Usage: [GPUS=0,1,2,3] [NCCL_PORT_BASE=29500] scripts/run_v3_recipe.sh <stage1a|stage1b|rlvr-rollouts|rlvr-update|stopguard|control|control-2k|control-4k|mtp>
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR="${ROOT}/third_party/loopedqwen"
MLX_PY="${MLX_PY:-/opt/mlx/bin/python}"
VLLM_PY="${VLLM_PY:-/opt/vllm/bin/python}"
MODEL_MLX="${MODEL_MLX:-/dev/shm/qwen4_35b_mlx_bf16}"
MODEL_HF="${MODEL_HF:-/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920}"
DATA="${DATA:-/dev/shm/data/v3_bugopt}"
GSM8K="${GSM8K:-/dev/shm/data/gsm8k_train.parquet}"
RUNS="${RUNS:-/dev/shm/runs/v3_recipe}"
LOGS="${LOGS:-/dev/shm/logs}"
GPUS="${GPUS:-0,1}"
MEM_GB="${MEM_GB:-90}"
NCCL_PORT_BASE="${NCCL_PORT_BASE:-29500}"
mkdir -p "${RUNS}" "${LOGS}"

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
WORLD="${#GPU_ARR[@]}"

# Per-adapter overrides for the three-adapter Kimi study (scripts/run_kimi_study.sh): whitespace-separated
# flags appended AFTER the recipe's own flags of every SFT-style stage (stage1a/1b, control, stopguard), of
# the rollouts and of the update -- argparse keeps the last occurrence, so the shared hyperparameters above
# remain the single source and only the named flags differ between adapters (e.g. RECIPE_EXTRA_SFT="--force-passes 2",
# RECIPE_EXTRA_ROLLOUTS="--t2-prob 1.0 --judge kimi --api-key-stdin", RECIPE_EXTRA_UPDATE="--policy-control-t1").
read -r -a EXTRA_SFT <<< "${RECIPE_EXTRA_SFT:-}"
read -r -a EXTRA_ROLLOUTS <<< "${RECIPE_EXTRA_ROLLOUTS:-}"
read -r -a EXTRA_UPDATE <<< "${RECIPE_EXTRA_UPDATE:-}"

# v3 architecture / loss semantics shared by every SFT-style stage
V3_COMMON=(
  --model "${MODEL_MLX}"
  --mtp-weights "${MODEL_MLX}/model-mtp.safetensors" --mtp-lora-rank 0
  --cot-ret "${GSM8K}" --cot-ret-n 300
  --no-delta-rms-match --anchor-dropout 0.0 --freeze-lora-steps 0
  --lam-margin 0.0 --lam-prog 0.0 --elide-think-prob 0.0 --no-multi-coda-ds
  --kl-window 256 --kl-topk 128
  --optim-recipe v3 --dflash-loss cos
  --lora-targets routing_and_out --mixer-rank 128 --lora-rank 16
  --thinking-mix 0.80 --ret-frac 0.25 --max-train-passes 4
  --memory-limit-gb "${MEM_GB}" --val-every 150 --val-n 20 --auto-resume
)

# Launch train_flash_loop.py as WORLD NCCL ranks (one GPU each). Rank 0 owns logs/checkpoints.
launch_sft() {
  local name="$1"; shift
  local out="${RUNS}/${name}"
  mkdir -p "${out}"
  local port=$(( NCCL_PORT_BASE + (RANDOM % 1000) ))
  echo "[recipe] ${name}: ${WORLD} ranks on GPUs ${GPUS} (NCCL port ${port}) -> ${out}"
  local pids=()
  for r in $(seq 0 $(( WORLD - 1 ))); do
    local log="${LOGS}/${name}_r${r}.log"
    (
      cd "${VENDOR}"
      NCCL_HOST_IP=127.0.0.1 NCCL_PORT="${port}" MLX_WORLD_SIZE="${WORLD}" MLX_RANK="${r}" \
      CUDA_VISIBLE_DEVICES="${GPU_ARR[$r]}" HF_HUB_OFFLINE=1 \
      exec "${MLX_PY}" -u scripts/train_flash_loop.py --distributed "$@" --out "${out}"
    ) > "${log}" 2>&1 &
    pids+=($!)
  done
  local rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=$?; done
  if [ "${rc}" -ne 0 ]; then echo "[recipe] ${name} FAILED (rc=${rc}); see ${LOGS}/${name}_r*.log"; return "${rc}"; fi
  echo "[recipe] ${name} done"
}

stage1a() {
  # Phase 1A (runpod_v3_train.py): seq 2048, 600 steps, LR 3e-5 / 1e-5, lam-kl 0.15 (--kl-on-direct),
  # lam-mtp 0.15, lam-dflash 0.02, ext-coding 0.85, n-coding 200, n-per-latent-task 200, t2-prob 0.45,
  # unbucketed reasoning effort (random low/high/xhigh; train_loop.py's --match-effort-to-len default is off).
  launch_sft stage1a_2k "${V3_COMMON[@]}" \
    --code-data "${DATA}/sft_train_2k.jsonl" \
    --ext-coding-frac 0.85 --drop-truncated --respect-item-thinking --kl-on-direct --no-match-effort-to-len \
    --n-coding 200 --n-per-latent-task 200 \
    --steps 600 --grad-accum 1 --seq-len 2048 --delta-chunk-size 64 \
    --lr 3e-5 --gate-lr 3e-5 --lora-lr 1e-5 \
    --lam-kl 0.15 --lam-mtp 0.15 --lam-dflash 0.02 --lam-stop 0.0 \
    --t2-prob 0.45 --ckpt-every 150 "${EXTRA_SFT[@]}"
}

stage1b() {
  # Phase 1B (curated 4k): seq 4096, 600 steps, LR 2e-5 / 7e-6, lam-kl 0.20 (--kl-on-all),
  # --match-effort-to-len (BPE buckets), t2-prob 0.65, ext-coding 0.95, n-coding 100, delta-chunk 128.
  launch_sft stage1b_4k "${V3_COMMON[@]}" \
    --resume "${RUNS}/stage1a_2k/ckpt_600.safetensors" \
    --code-data "${DATA}/sft_train_4k_curated.jsonl" \
    --ext-coding-frac 0.95 --drop-truncated --respect-item-thinking \
    --kl-on-all --match-effort-to-len --t2-prob 0.65 \
    --n-coding 100 --n-per-latent-task 100 \
    --steps 600 --grad-accum 1 --seq-len 4096 --delta-chunk-size 128 \
    --lr 2e-5 --gate-lr 2e-5 --lora-lr 7e-6 \
    --lam-kl 0.20 --lam-mtp 0.15 --lam-dflash 0.02 --lam-stop 0.0 \
    --ckpt-every 200 "${EXTRA_SFT[@]}"
}

control() { control_2k; control_4k; }
control_2k() {
  # Matched single-pass control: identical LoRA ranks / data / schedule, d=1 only (--train-control-t1),
  # Stage 1A + 1B budgets back to back (1,200 steps). `control-2k` / `control-4k` run one half (resumable chains).
  launch_sft control_t1_2k "${V3_COMMON[@]}" --train-control-t1 \
    --code-data "${DATA}/sft_train_2k.jsonl" \
    --ext-coding-frac 0.85 --drop-truncated --respect-item-thinking --kl-on-direct --no-match-effort-to-len \
    --n-coding 200 --n-per-latent-task 200 \
    --steps 600 --grad-accum 1 --seq-len 2048 --delta-chunk-size 64 \
    --lr 3e-5 --gate-lr 3e-5 --lora-lr 1e-5 \
    --lam-kl 0.15 --lam-mtp 0.15 --lam-dflash 0.02 --lam-stop 0.0 \
    --t2-prob 0.45 --ckpt-every 150 "${EXTRA_SFT[@]}"
}
control_4k() {
  launch_sft control_t1_4k "${V3_COMMON[@]}" --train-control-t1 \
    --resume "${RUNS}/control_t1_2k/ckpt_600.safetensors" \
    --code-data "${DATA}/sft_train_4k_curated.jsonl" \
    --ext-coding-frac 0.95 --drop-truncated --respect-item-thinking \
    --kl-on-all --match-effort-to-len --t2-prob 0.65 \
    --n-coding 100 --n-per-latent-task 100 \
    --steps 600 --grad-accum 1 --seq-len 4096 --delta-chunk-size 128 \
    --lr 2e-5 --gate-lr 2e-5 --lora-lr 7e-6 \
    --lam-kl 0.20 --lam-mtp 0.15 --lam-dflash 0.02 --lam-stop 0.0 \
    --ckpt-every 200 "${EXTRA_SFT[@]}"
}

rlvr_rollouts() {
  # Stage 2 phase 1 (runpod_v3_rlvr.py defaults): 480 prompts (25% bug-repair), G=6, 75% <think>,
  # 70% T=2 / 30% T=3, stock T=1 probe, unit-test grading in the unprivileged grader sandbox.
  local out="${RUNS}/stage2_rlvr"
  mkdir -p "${out}"; chown -R grader:grader "${out}"
  local ckpt="${1:-${RUNS}/stage1b_4k/ckpt_600.safetensors}"
  cp -f "${ckpt}" "${ckpt%.safetensors}.json" "${out}/" 2>/dev/null || true
  local pool="${RLVR_POOL:-${DATA}/rlvr_pool.jsonl}"
  (
    cd "${VENDOR}"
    LOOPED_ROLLOUT_GPUS="${GPUS}" LOOPED_ENGRAM_DISK_OFFLOAD=1 LOOPED_VLLM_CACHE_BASE=/tmp/grader \
    LOOPED_ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-48}" HF_HOME=/dev/shm/hf \
    exec "${ROOT}/scripts/as_grader.sh" "${VLLM_PY}" -u scripts/train_v3_rlvr.py --phase rollouts \
      --model "${MODEL_HF}" --resume "${ckpt}" --rlvr-pool "${pool}" \
      --num-prompts 480 --group-size 6 --thinking-mix 0.75 --t2-prob 0.70 --seq-len 4096 --seed 42 \
      --recipe v3 --out "${out}" "${EXTRA_ROLLOUTS[@]}"
  ) 2>&1 | tee "${LOGS}/stage2_rlvr_rollouts.log"
}

rlvr_update() {
  # Stage 2 phase 2: 250 GSPO steps (eps_clip 0.20, beta_ref 0.04, lam-kl 0.20, lam-mtp 0.12,
  # LR 1.2e-5 / 4e-6, 20% retention), warm-started from Stage 1B, single MLX process.
  local out="${RUNS}/stage2_rlvr"
  local ckpt="${1:-${RUNS}/stage1b_4k/ckpt_600.safetensors}"
  (
    cd "${VENDOR}"
    CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" HF_HUB_OFFLINE=1 \
    exec "${MLX_PY}" -u scripts/train_v3_rlvr.py --phase update \
      --model "${MODEL_HF}" --mlx-model "${MODEL_MLX}" --resume "${ckpt}" \
      --mtp-weights "${MODEL_MLX}/model-mtp.safetensors" \
      --rlvr-pool "${RLVR_POOL:-${DATA}/rlvr_pool.jsonl}" --cot-ret "${GSM8K}" \
      --num-prompts 480 --group-size 6 --steps 250 --grad-accum 2 --seq-len 4096 --delta-chunk-size 128 \
      --kl-window 256 --lr 1.2e-5 --lora-lr 4e-6 --eps-clip 0.20 --beta-ref 0.04 \
      --lam-kl 0.20 --lam-mtp 0.12 --ret-frac 0.20 --recipe v3 \
      --memory-limit-gb "${MEM_GB}" --ckpt-every 125 --seed 42 --out "${out}" "${EXTRA_UPDATE[@]}"
  ) 2>&1 | tee "${LOGS}/stage2_rlvr_update.log"
}

stopguard() {
  # v3.1: 200 further steps of the Stage 1B configuration with the one-sided </think> stop-guard
  # (--lam-stop 0.50) and BPE-token effort buckets, continued from the Stage 2 adapter.
  local ckpt="${1:-${RUNS}/stage2_rlvr/ckpt_final.safetensors}"
  launch_sft v31_stopguard "${V3_COMMON[@]}" \
    --resume "${ckpt}" \
    --code-data "${DATA}/sft_train_4k_curated.jsonl" \
    --ext-coding-frac 0.95 --drop-truncated --respect-item-thinking \
    --kl-on-all --match-effort-to-len --t2-prob 0.65 \
    --n-coding 100 --n-per-latent-task 100 \
    --steps 200 --grad-accum 1 --seq-len 4096 --delta-chunk-size 128 \
    --lr 2e-5 --gate-lr 2e-5 --lora-lr 7e-6 \
    --lam-kl 0.20 --lam-mtp 0.15 --lam-dflash 0.02 --lam-stop 0.50 \
    --ckpt-every 100 "${EXTRA_SFT[@]}"
}

mtp() {
  # Stage 3: native MTP head calibration against the frozen looped trunk at T=2
  # (train_drafter.py --mode mtp --depth 2 --steps 400 --seq-len 1536, CE + top-128 KL).
  local ckpt="${1:-${RUNS}/v31_stopguard/ckpt_200.safetensors}"
  local out="${RUNS}/drafter_final"
  mkdir -p "${out}"
  (
    cd "${VENDOR}"
    CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" HF_HUB_OFFLINE=1 \
    exec "${MLX_PY}" -u "${ROOT}/scripts/train_qwen4_drafter.py" \
      --model "${MODEL_MLX}" --checkpoint "${ckpt}" \
      --mtp-weights "${MODEL_MLX}/model-mtp.safetensors" \
      --code-data "${DATA}/sft_train_2k.jsonl" \
      --depth 2 --steps 400 --grad-accum 4 --seq-len 1536 --kl-topk 128 --lr 1e-4 --lora-rank 16 \
      --memory-limit-gb "${MEM_GB}" --out "${out}"
  ) 2>&1 | tee "${LOGS}/drafter_final.log"
}

case "${1:-}" in
  stage1a) stage1a ;;
  stage1b) stage1b ;;
  control) control ;;
  control-2k) control_2k ;;
  control-4k) control_4k ;;
  rlvr-rollouts) shift; rlvr_rollouts "$@" ;;
  rlvr-update) shift; rlvr_update "$@" ;;
  stopguard) shift; stopguard "$@" ;;
  mtp) shift; mtp "$@" ;;
  *) echo "usage: $0 <stage1a|stage1b|control|control-2k|control-4k|rlvr-rollouts|rlvr-update|stopguard|mtp> [ckpt]"; exit 2 ;;
esac
