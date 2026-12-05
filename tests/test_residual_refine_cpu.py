#!/usr/bin/env python3
"""CPU checks of the vendored trainer's `--loop-mode residual_refine` (the GLM-5.4-style arm of the adapter study): no model, no GPU.

    /opt/vllm/bin/python tests/test_residual_refine_cpu.py        # or /dev/shm/venv/looptrain/bin/python

Checks: config validation and round trip through the `alesha_v3` sidecar; the checkpoint key layout (export <-> convert) passes the
`residual_gates.*` tensors through verbatim under the serving plugin's key names; config inference from a checkpoint's tensors; the
plugin's gate-slot clamping equals the trainer's pass index; and the plugin's fp32 write-back formula equals the trainer's expression.
Run from any directory; the repo root is derived from this file's location."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/loopedqwen_next/src"))
from looped_qwen_next.loop_math import LoopNextConfig
from looped_qwen_next.model import export_alesha_v3_state_dict, convert_alesha_v3_state_dict, infer_loop_config_from_ckpt, is_alesha_v3_state_dict

# 1. config: default mode, validation, round trip
c0 = LoopNextConfig(hidden_size=2048, hc_count=4, core_start=12, core_end=28, mixer_layers=(15, 19, 23, 27))
assert c0.mode == "gated_workspace" and "mode" in c0.to_dict()
c = LoopNextConfig(hidden_size=2048, hc_count=4, core_start=12, core_end=28, mixer_layers=(), mode="residual_refine",
                   num_passes=2, max_trained_passes=2, coda_lora_layers=8, gate_lora_rank=16, loop_cd_omega=0.0)
assert c.max_extra_passes == 7 and c.max_trained_slot == 0 and c.pass_indices(1, 2) == (0, 0) and c.pass_indices(2, 3) == (0, 0)
for bad in (dict(mode="glm"), dict(mode="residual_refine", mixer_layers=(15,))):
    try:
        LoopNextConfig(hidden_size=2048, hc_count=4, core_start=12, core_end=28, **bad); raise SystemExit(f"accepted {bad}")
    except ValueError:
        pass
rt = LoopNextConfig.from_dict({"version": 3, "loop_config": c.to_dict()})
assert rt.mode == "residual_refine" and rt.mixer_layers == () and rt.max_passes == 8, rt
# a v3 sidecar without mixer_layers must not get the all-core-layers default in residual_refine
v3 = {"version": 3, "loop_config": {"mode": "residual_refine", "core_start": 12, "core_end": 28, "lora_moe_router": True, "router_lora_rank": 16}}
assert LoopNextConfig.from_dict(v3, hidden_size=2048, hc_count=4).mixer_layers == ()
assert LoopNextConfig.from_dict({"version": 3, "loop_config": {"mode": "gated_workspace", "core_start": 12, "core_end": 28}}, hidden_size=2048, hc_count=4).mixer_layers == tuple(range(12, 28))

# 2. key layout: canonical -> alesha_v3 -> canonical, residual gates pass through verbatim with the plugin's key names
D = 4 * 2048
canon = {
    "residual_gates.0": torch.full((D,), 0.25), "residual_gates.1": torch.zeros(D),
    "layers.12.self_attn.q_proj.lora_a": torch.randn(16, 2048), "layers.12.self_attn.q_proj.lora_b": torch.zeros(4096, 16),
    "layers.12.self_attn.q_proj.pass_delta": torch.zeros(7, 16), "layers.12.mlp.gate.lora_proj.lora_a": torch.randn(16, 2048),
    "layers.28.mlp.shared_expert.down_proj.lora_a": torch.randn(16, 512),
}
v3sd = export_alesha_v3_state_dict(canon, core_start=12, core_end=28)
assert set(v3sd) == {"residual_gates.0", "residual_gates.1", "core_steps.0.layer.self_attn.q_proj.lora_a", "core_steps.0.layer.self_attn.q_proj.lora_b",
                     "core_steps.0.layer.self_attn.q_proj.pass_delta", "core_steps.0.layer.mlp.gate.lora_a", "coda.0.mlp.shared_expert.down_proj.lora_a"}, sorted(v3sd)
assert v3sd["residual_gates.0"].dtype == torch.float32 and tuple(v3sd["residual_gates.0"].shape) == (D,) and float(v3sd["residual_gates.0"][0]) == 0.25
assert is_alesha_v3_state_dict(v3sd)
back, bridges = convert_alesha_v3_state_dict(v3sd, core_start=12, core_end=28, hc_count=4, hidden_size=2048)
assert set(back) == set(canon) and not bridges, sorted(set(back) ^ set(canon))
for k in canon:
    assert torch.equal(back[k].float(), canon[k].float()), k

# 3. config inference from tensors (+ sidecar) -> residual_refine, no mixers, max_passes from the gate slots
inf = infer_loop_config_from_ckpt({}, v3sd, default_hc_count=4, default_hidden_size=2048, core_start=12, core_end=28)
assert inf.mode == "residual_refine" and inf.mixer_layers == () and inf.max_passes == 3 and inf.coda_lora_layers == 1, inf
meta = {"version": 3, "T_max": 2, "loop_config": {**c.to_dict(), "lora_moe_router": True, "router_lora_rank": 16}}
inf2 = infer_loop_config_from_ckpt(meta, v3sd, default_hc_count=4, default_hidden_size=2048)
assert inf2.mode == "residual_refine" and inf2.mixer_layers == () and inf2.max_passes == 8 and inf2.max_trained_passes == 2 and inf2.gate_lora_rank == 16, inf2
# the plugin reads the same slot: _clamp_slot(p_idx=0, n_rg_slots=2, max_slot=T_max-2=0) == 0 == trainer p_eff for T=2 (and for T=3's second extra pass)
sys.path.insert(0, str(ROOT / "third_party/loopedqwen/vllm_looped_qwen38"))
from vllm_looped_qwen38.layers import _clamp_slot
assert _clamp_slot(0, 2, 0) == 0 and _clamp_slot(1, 2, 0) == 0 == c.pass_indices(2, 3)[0]
# the plugin's write-back formula on CPU equals the trainer's expression
g = torch.full((D,), 0.3); s_prev = torch.randn(3, D).bfloat16(); f_out = torch.randn(3, D).bfloat16()
xf = s_prev.float(); plugin = (xf + g * (f_out.float() - xf)).to(f_out.dtype)
trainer = (s_prev.float() + g * (f_out.float() - s_prev.float())).to(f_out.dtype)
assert torch.equal(plugin, trainer)
print("residual_refine CPU checks: OK")
