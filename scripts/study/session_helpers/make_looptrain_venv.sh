#!/bin/bash
# Trainer venv for third_party/loopedqwen_next: same CPython as /opt/vllm, sees /opt/vllm's site-packages through a .pth
# (torch 2.14 cu132, transformers with qwen4_exp, triton 3.8), plus the FLA Triton kernels installed --no-deps on top.
set -uo pipefail
BASE=/.uv/python_install/cpython-3.14-linux-x86_64-gnu/bin/python3.14
V=/dev/shm/venv/looptrain
[[ -x "$BASE" ]] || { echo "base python missing: $BASE"; exit 2; }
rm -rf "$V"; mkdir -p /dev/shm/venv
uv venv -q "$V" --python "$BASE" || exit 3
echo /opt/vllm/lib/python3.14/site-packages > "$V/lib/python3.14/site-packages/zz_opt_vllm_site.pth"
uv pip install -q --python "$V/bin/python" --no-deps fla-core flash-linear-attention 2>&1 | tail -n 3
echo "== versions =="; uv pip list --python "$V/bin/python" 2>/dev/null | grep -i -E '^(fla|flash|torch |triton|transformers)' 
"$V/bin/python" - <<'PY'
import torch, transformers, triton, fla
print("torch", torch.__version__, "| transformers", transformers.__version__, "| triton", triton.__version__, "| fla", getattr(fla, "__version__", "?"), "from", fla.__file__)
PY
echo "== GPU kernel check (GPU 6): transformers qwen4_exp chunk_gated_delta_rule =="
CUDA_VISIBLE_DEVICES=6 "$V/bin/python" - <<'PY'
import time, torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import torch_chunk_gated_delta_rule
q=torch.randn(1,64,2,16,device='cuda',dtype=torch.bfloat16); k=torch.randn(1,64,2,16,device='cuda',dtype=torch.bfloat16)
v=torch.randn(1,64,4,16,device='cuda',dtype=torch.bfloat16); g=torch.randn(1,64,4,device='cuda',dtype=torch.float32)*-0.1
b=torch.sigmoid(torch.randn(1,64,4,device='cuda',dtype=torch.bfloat16))
t0=time.time(); out,_=torch_chunk_gated_delta_rule(q,k,v,g=g,beta=b); torch.cuda.synchronize()
print('[FLA-KERNEL-CHECK] chunk_gated_delta_rule OK:', tuple(out.shape), f'{time.time()-t0:.1f}s', torch.cuda.get_device_name(0))
import fla.ops.gated_delta_rule as gdr; print("fla gated_delta_rule module:", gdr.__file__)
PY
echo "venv done rc=$?"
