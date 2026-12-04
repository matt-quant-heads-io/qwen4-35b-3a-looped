"""vLLM general plugin registering Looped Qwen3.8-27B (`qwen3_5`), Looped
Qwen3.8-Flash-Next (`qwen4_exp`), and Looped Qwen4-35B-A3B (`qwen4_moe`).
"""
from __future__ import annotations


def register() -> None:
    """Register Looped Qwen3.8-27B (`qwen3_5`), Looped Qwen3.8-Flash-Next
    (`qwen4_exp`), and Looped Qwen4-35B-A3B (`qwen4_moe`) architectures using
    lazy string imports so parent processes never initialize CUDA early.
    """
    import importlib.util
    import os
    import sys
    from vllm import ModelRegistry

    # Isolate vLLM AOT/Inductor compile cache per `(num_passes, control_t1)` topology
    # so single-pass `control_t1` (`d=1`) and looped (`T=2`, `T=3`) never collide on cached AOT graphs.
    ctrl = os.environ.get("VLLM_LOOPED_CONTROL_T1", "0").strip().lower() in ("1", "true", "yes")
    num_p = "1" if ctrl else os.environ.get("VLLM_LOOPED_NUM_PASSES", "auto").strip()
    topo_tag = f"loop_T{num_p}_ctrl{int(ctrl)}"
    base_cache = os.path.expanduser(os.environ.get("VLLM_CACHE_ROOT", "~/.cache/vllm"))
    if topo_tag not in base_cache:
        os.environ["VLLM_CACHE_ROOT"] = os.path.join(base_cache, topo_tag)

    ModelRegistry.register_model(
        "LoopedQwen3_5ForCausalLM",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedQwen3_5ForConditionalGeneration",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForConditionalGeneration",
    )

    def _has_vllm_model_mod(mod_name: str) -> bool:
        for full in (f"vllm.models.{mod_name}", f"vllm.model_executor.models.{mod_name}"):
            try:
                if full in sys.modules or importlib.util.find_spec(full) is not None:
                    return True
            except (ModuleNotFoundError, ValueError):
                if full in sys.modules:
                    return True
        return False

    has_qwen4_exp = _has_vllm_model_mod("qwen4_exp")
    has_qwen4_moe = _has_vllm_model_mod("qwen4_moe")

    if has_qwen4_exp:
        ModelRegistry.register_model(
            "LoopedQwen4ExpForCausalLM",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForCausalLM",
        )
        ModelRegistry.register_model(
            "LoopedQwen4ExpForConditionalGeneration",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForConditionalGeneration",
        )
    if has_qwen4_moe or has_qwen4_exp:
        ModelRegistry.register_model(
            "LoopedQwen4MoeForCausalLM",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4MoeForCausalLM",
        )
        ModelRegistry.register_model(
            "LoopedQwen4MoeForConditionalGeneration",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4MoeForConditionalGeneration",
        )
