#!/usr/bin/env bash
# Build the two Python environments the pipeline needs on this Vast.ai container (no Docker,
# 32 GB root disk, 8x RTX PRO 6000 Blackwell, CUDA 13.4 driver), then run the plan's gates:
#
#   /opt/mlx   MLX CUDA-13 training environment for the vendored reference trainer
#              (third_party/loopedqwen/scripts/train_flash_loop.py, prepare_qwen4_35b_mlx.py, ...).
#   /opt/vllm  vLLM with Qwen4 support. PyPI vLLM has no `qwen4_moe`; the official
#              `vllm/vllm-openai:qwen4` image is extracted layer-by-layer into a uv venv
#              (scripts/oci_overlay_vllm_qwen4.py) and the vendored loop plugin is installed on top.
#
# Gates (the script fails if either does not pass):
#   1. MLX executes a GPU matmul on a Blackwell card (`mx.cuda.is_available()` + real work).
#   2. /opt/vllm imports `vllm.model_executor.models.qwen4_moe` and registers
#      `LoopedQwen4MoeForCausalLM` through the `vllm.general_plugins` entry point.
#
# Idempotent: re-running skips finished steps. Weights never touch the root disk (see hf_env.sh).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR="${ROOT}/third_party/loopedqwen"
MLX_ENV="${MLX_ENV:-/opt/mlx}"
VLLM_ENV="${VLLM_ENV:-/opt/vllm}"
VLLM_PY="${VLLM_PY:-3.14}"          # CPython version inside vllm/vllm-openai:qwen4
MLX_PY="${MLX_PY:-3.12}"
MIN_FREE_GB="${MIN_FREE_GB:-6}"

export UV_LINK_MODE=copy
export UV_CACHE_DIR="${UV_CACHE_DIR:-/dev/shm/uv_cache}"   # keep the download cache off the root disk
export UV_HTTP_TIMEOUT=120

log() { echo "$(date '+%F %T') [setup_env] $*"; }

free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }

log "root disk free: $(free_gb) GB (need >= ${MIN_FREE_GB} GB before building envs)"
if [ "$(free_gb)" -lt "${MIN_FREE_GB}" ] && [ ! -f "${VLLM_ENV}/.overlay_complete" ]; then
  log "FATAL: not enough root-disk space for the environments"; exit 2
fi

# ---------------------------------------------------------------- 1. MLX CUDA-13 training env
if [ ! -x "${MLX_ENV}/bin/python" ]; then
  log "creating ${MLX_ENV} (python ${MLX_PY})"
  uv venv "${MLX_ENV}" --python "${MLX_PY}" --clear
fi
if ! "${MLX_ENV}/bin/python" -c "import mlx.core, mlx_lm, transformers, pyarrow, torch" >/dev/null 2>&1; then
  log "installing MLX CUDA-13 + reference trainer dependencies into ${MLX_ENV}"
  uv pip install --python "${MLX_ENV}/bin/python" \
    "mlx[cuda13]==0.32.5" "mlx-lm==0.32.2" \
    "transformers>=5.0.0" "huggingface_hub>=1.0.0" hf_xet safetensors pyarrow datasets numpy \
    tiktoken pytest
  # CPU-only torch: needed by the vendored unit tests and looped_head_optim.py, not for training.
  uv pip install --python "${MLX_ENV}/bin/python" torch --index-url https://download.pytorch.org/whl/cpu
fi

log "GATE 1: MLX on Blackwell"
"${MLX_ENV}/bin/python" - <<'PY'
import mlx.core as mx
assert hasattr(mx, "cuda") and mx.cuda.is_available(), "MLX CUDA backend not available"
mx.set_default_device(mx.gpu)
a = mx.random.normal((2048, 2048), dtype=mx.bfloat16)
y = (a @ a.T).astype(mx.float32).sum()
mx.eval(y)
assert y.item() == y.item(), "NaN from GPU matmul"
# the trainer relies on gated-delta scans, grouped rms_norm and quantized matmuls on the GPU
w = mx.random.normal((256, 512)); wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
out = mx.quantized_matmul(mx.random.normal((4, 512)), wq, sc, bi, group_size=64, bits=4)
n = mx.fast.rms_norm(mx.random.normal((4, 512)), mx.ones((512,)), 1e-6)
mx.eval(out, n)
print(f"[MLX-BLACKWELL-GATE PASS] mlx={mx.__version__} device={mx.default_device()} matmul_sum={y.item():.3f}")
PY

# ---------------------------------------------------------------- 2. vLLM Qwen4 overlay env
if [ ! -x "${VLLM_ENV}/bin/python" ]; then
  log "creating ${VLLM_ENV} (python ${VLLM_PY})"
  uv venv "${VLLM_ENV}" --python "${VLLM_PY}" --clear
fi
if [ ! -f "${VLLM_ENV}/.overlay_complete" ]; then
  log "overlaying vllm/vllm-openai:qwen4 site-packages into ${VLLM_ENV} (resume from layer ${OVERLAY_START_LAYER:-1})"
  # flashinfer's 7 GB of cubins are plain data read by cuModuleLoadData; they live on tmpfs.
  python3 -u "${ROOT}/scripts/oci_overlay_vllm_qwen4.py" \
    "${VLLM_ENV}/lib/python${VLLM_PY}/site-packages" "${VLLM_ENV}/cuda_lib64" --py "${VLLM_PY}" --tag qwen4 \
    --start-layer "${OVERLAY_START_LAYER:-1}" \
    --relocate "flashinfer_cubin/cubins=/dev/shm/vllm_data/flashinfer_cubin_cubins"
fi
mkdir -p "${VLLM_ENV}/cuda_lib64"
for cand in /usr/local/nvidia/lib64/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1; do
  if [ -e "${cand}" ]; then
    ln -sf "${cand}" "${VLLM_ENV}/cuda_lib64/libcuda.so"
    ln -sf "${cand}" "${VLLM_ENV}/cuda_lib64/libcuda.so.1"
    break
  fi
done
cat > "${VLLM_ENV}/bin/vllm-python" <<EOF
#!/usr/bin/env bash
# Run ${VLLM_ENV}'s python with the image's torch/NVIDIA libraries on the loader path.
NV_LIBS=\$(find ${VLLM_ENV}/lib/python${VLLM_PY}/site-packages/nvidia -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd: - || true)
export LD_LIBRARY_PATH="${VLLM_ENV}/lib/python${VLLM_PY}/site-packages/torch/lib:\${NV_LIBS}:${VLLM_ENV}/cuda_lib64:\${LD_LIBRARY_PATH:-}"
exec ${VLLM_ENV}/bin/python "\$@"
EOF
chmod +x "${VLLM_ENV}/bin/vllm-python"
cat > "${VLLM_ENV}/bin/vllm-serve" <<EOF
#!/usr/bin/env bash
exec ${VLLM_ENV}/bin/vllm-python -m vllm.entrypoints.cli.main serve "\$@"
EOF
chmod +x "${VLLM_ENV}/bin/vllm-serve"

for pkg_spec in "hf_transfer:hf_transfer" "hf_xet:hf_xet" "pyarrow:pyarrow" "tiktoken:tiktoken" "xgrammar:xgrammar" "openai:openai" "datasets:datasets"; do
  mod_name="${pkg_spec%%:*}"; whl_name="${pkg_spec##*:}"
  if ! "${VLLM_ENV}/bin/vllm-python" -c "import ${mod_name}" >/dev/null 2>&1; then
    log "installing ${whl_name} into ${VLLM_ENV}"
    uv pip install --python "${VLLM_ENV}/bin/python" --no-deps "${whl_name}" || log "WARN: ${whl_name} install failed"
  fi
done

log "installing the vendored loop plugin (vllm_looped_qwen38) into ${VLLM_ENV}"
uv pip install --python "${VLLM_ENV}/bin/python" --no-deps -e "${VENDOR}/vllm_looped_qwen38"  # editable: vendored patches are live

log "GATE 2: vLLM qwen4_moe + LoopedQwen4MoeForCausalLM"
"${VLLM_ENV}/bin/vllm-python" - <<'PY'
import torch
assert torch.cuda.is_available(), "torch.cuda not available in the vLLM env"
x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16) @ torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
import vllm
# the qwen4 image ships Qwen4 under vllm.models.qwen4_exp (nvidia/amd backends), not model_executor
import vllm.models.qwen4_exp.nvidia.model as vq4_nv  # noqa: F401  (compiled cp314 ABI check)
from vllm.plugins import load_general_plugins
from vllm import ModelRegistry
load_general_plugins()
archs = ModelRegistry.get_supported_archs()
assert "LoopedQwen4MoeForCausalLM" in archs, f"LoopedQwen4MoeForCausalLM missing from {sorted(archs)[:10]}..."
from vllm_looped_qwen38.modeling_looped_qwen4_exp import LoopedQwen4MoeForCausalLM  # binds onto vq4_nv
print(f"[QWEN4-VLLM-PLUGIN-GATE PASS] vllm={vllm.__version__} torch={torch.__version__} "
      f"cc={torch.cuda.get_device_capability(0)} {LoopedQwen4MoeForCausalLM.__name__} bound onto {vq4_nv.__name__}")
PY

log "root disk free after setup: $(free_gb) GB"
log "done"
