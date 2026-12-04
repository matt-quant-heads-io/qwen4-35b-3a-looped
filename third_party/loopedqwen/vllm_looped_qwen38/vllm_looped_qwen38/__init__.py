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
    if has_qwen4_exp:
        _alias_qwen4_engine_defaults(
            (
                "LoopedQwen4ExpForCausalLM",
                "LoopedQwen4ExpForConditionalGeneration",
                "LoopedQwen4MoeForCausalLM",
                "LoopedQwen4MoeForConditionalGeneration",
            )
        )


def _alias_qwen4_engine_defaults(arch_names) -> None:
    """Give the looped Qwen4 architectures the engine contract of the stock ones.

    vLLM keys several engine-level defaults on the *architecture name* rather than on the
    model class, so a subclass registered under a new name silently loses them:

    * `MODELS_CONFIG_MAP`: `Qwen4ExpForConditionalGenerationConfig.verify_and_update_config`
      sets `cache_config.mamba_ssm_cache_dtype` from the checkpoint's `mamba_ssm_dtype`
      (`float32` for Qwen4-35B-A3B). Without it the looped model ran its Gated-DeltaNet
      recurrent state in bf16: prefill was bit-identical to stock, but every decode step
      diverged (the state is re-read from the cache each step), so `T=1` was not the stock
      model and the looped arms carried a precision handicap stock did not have.
    * `_NGRAM_LAYER_FIELDS`: makes `EngramConfig` (PLE n-gram table placement) resolve and
      validate for the looped names exactly as for the stock names.

    Both tables are plain dicts; on vLLM builds without them this is a no-op.
    """
    try:
        from vllm.model_executor.models import config as _models_config

        base = _models_config.MODELS_CONFIG_MAP.get("Qwen4ExpForConditionalGeneration")
        if base is not None:
            for name in arch_names:
                _models_config.MODELS_CONFIG_MAP.setdefault(name, base)
    except Exception:  # pragma: no cover - older vLLM layouts
        pass
    try:
        from vllm.config import engram as _engram

        field = _engram._NGRAM_LAYER_FIELDS.get("Qwen4ExpForConditionalGeneration")
        if field is not None:
            for name in arch_names:
                _engram._NGRAM_LAYER_FIELDS.setdefault(name, field)
    except Exception:  # pragma: no cover
        pass
