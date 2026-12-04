# Pre-baked RunPod CUDA 12.8 image for Looped Qwen3.8-27B v3 (mlx[cuda12])
# Built on top of RunPod's official PyTorch 2.8 / CUDA 12.8.1 base image so
# base layers are already cached on RunPod hosts for fast cold starts.
FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_HOME=/workspace/.cache/huggingface

# Lightweight CLI utilities for long training runs & fast file transfers
RUN apt-get update && apt-get install -y --no-install-recommends \
      tmux rsync htop git-lfs \
    && rm -rf /var/lib/apt/lists/*

# Pre-install MLX CUDA 12 + training/data dependencies so zero GPU time is spent on pip
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install \
      "mlx[cuda12]" \
      "mlx-lm>=0.31.0" \
      "transformers>=5.0.0" \
      "huggingface_hub>=1.0.0" \
      hf_transfer \
      safetensors \
      pyarrow \
      datasets \
      numpy

WORKDIR /workspace
