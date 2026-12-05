"""Inference-time ablation switches for vLLM's Qwen4 (`qwen4_exp`) implementation -- the adapter study's Rapid-MLX
ablation (author's instruction of 2026-12-05: the post at x.com/rapidmlx/status/2128922602962104701 attributes Qwen4's
local slowness to its 4-lane Hyper-Connections, the PLE n-gram table and the QSA sparse attention; the study knocks out
what can be knocked out without retraining and profiles the rest).

`register()` calls `install_from_env()` in every vLLM process (API server, engine core, workers). With no variable set it
returns at once: nothing is imported, nothing is patched, the served model is bit-for-bit the stock implementation.

  VLLM_QWEN4_ABLATE_PLE=1     Knock out the PLE n-gram layer's contribution. `Qwen4ExpPLELayer.forward` still runs in
                              full (n-gram lookup, gate, short convolution, prefetch bookkeeping, conv-state update), so
                              the engine's memory and timing are those of the stock model, but the layer returns the
                              multi-stream state it received instead of state + PLE(x). This is a lesion of the trained
                              network, not a model trained without the table.
  VLLM_QWEN4_QSA_BUDGET=<N>   Expectation check for the QSA indexer budget. The harness changes the budget itself through
                              vLLM's config override (`hf_overrides={"text_config": {"indexer_budget": N}}`, which every
                              reader of the budget sees); this variable makes the first `QSAIndexer` built in the process
                              log the budget in effect and raise if it is not N, so a run can never silently serve the
                              checkpoint's budget (2048) under an ablation tag. N = the engine's context length makes the
                              selection cover every position: dense attention through the sparse kernel, indexer cost kept.

Both lines are logged through the `vllm.` logger namespace so they reach the engine / serve logs the benchmark drivers
check (bench/common.py, bench/automationbench.sh).
"""
from __future__ import annotations

import os
from typing import Callable, Dict, Mapping, Optional

from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)

ENV_ABLATE_PLE = "VLLM_QWEN4_ABLATE_PLE"
ENV_QSA_BUDGET = "VLLM_QWEN4_QSA_BUDGET"
_TRUE = ("1", "true", "yes", "on")
PLE_PATCH_MARK = "ple_identity"


def ablate_ple_requested(env: Mapping[str, str] = os.environ) -> bool:
    return env.get(ENV_ABLATE_PLE, "").strip().lower() in _TRUE


def qsa_budget_expected(env: Mapping[str, str] = os.environ) -> Optional[int]:
    raw = env.get(ENV_QSA_BUDGET, "").strip()
    if not raw:
        return None
    try:
        n = int(raw)
    except ValueError as e:
        raise ValueError(f"{ENV_QSA_BUDGET} must be a positive integer, got {raw!r}") from e
    if n <= 0:
        raise ValueError(f"{ENV_QSA_BUDGET} must be a positive integer, got {raw!r}")
    return n


def make_ple_identity_forward(orig: Callable) -> Callable:
    """Wrap `Qwen4ExpPLELayer.forward`: run it unchanged, return the input stream (the layer's output is discarded)."""

    def forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
        # The layer writes its result into a fresh tensor (the gated k/v output, into which the short convolution and the
        # outer residual are added); the input is not modified in place.  The copy makes the identity hold regardless.
        keep = hidden_states.clone()
        orig(self, hidden_states, input_ids, query_start_loc, ngram_context)
        return keep

    forward.__wrapped__ = orig  # type: ignore[attr-defined]
    forward._qwen4_ablation = PLE_PATCH_MARK  # type: ignore[attr-defined]
    forward.__name__ = getattr(orig, "__name__", "forward")
    forward.__doc__ = f"[qwen4_ablation: {PLE_PATCH_MARK}] " + (getattr(orig, "__doc__", None) or "")
    return forward


def ple_ablation_installed(cls) -> bool:
    return getattr(getattr(cls, "forward", None), "_qwen4_ablation", None) == PLE_PATCH_MARK


def install_ple_ablation(cls) -> bool:
    """Patch the class in place; returns False when it was already patched (idempotent)."""
    if ple_ablation_installed(cls):
        return False
    cls.forward = make_ple_identity_forward(cls.forward)
    return True


def make_indexer_init_check(orig_init: Callable, expected: int) -> Callable:
    """Wrap `QSAIndexer.__init__`: after construction the budget in effect must equal `expected`; the first indexer of
    the process logs it."""

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        got = int(self.token_topk)
        ratio = int(self.compress_ratio)
        if got != expected:
            raise RuntimeError(
                f"[qwen4_ablation] QSA indexer built with indexer_budget={got} but {ENV_QSA_BUDGET}={expected}: "
                "the harness must pass hf_overrides={'text_config': {'indexer_budget': N}} with the same N"
            )
        cls = type(self)
        if not getattr(cls, "_qwen4_ablation_budget_logged", False):
            cls._qwen4_ablation_budget_logged = True
            logger.info(
                "[qwen4_ablation] QSA indexer budget %d tokens in effect (block_topk %d blocks of %d tokens) at layer %s "
                "(%s=%d verified)", got, got // ratio, ratio, getattr(self, "layer_id", "?"), ENV_QSA_BUDGET, expected)

    __init__.__wrapped__ = orig_init  # type: ignore[attr-defined]
    __init__._qwen4_ablation = f"qsa_budget_check:{expected}"  # type: ignore[attr-defined]
    return __init__


def install_qsa_budget_check(cls, expected: int) -> bool:
    mark = getattr(getattr(cls, "__init__", None), "_qwen4_ablation", None)
    if mark is not None:
        if mark != f"qsa_budget_check:{expected}":
            raise RuntimeError(f"[qwen4_ablation] QSA budget check already installed as {mark!r}; cannot change it to {expected}")
        return False
    cls.__init__ = make_indexer_init_check(cls.__init__, expected)
    return True


def install_from_env(env: Mapping[str, str] = os.environ) -> Dict[str, object]:
    """Install whatever the environment asks for. Returns what was done (empty dict = nothing requested)."""
    done: Dict[str, object] = {}
    if ablate_ple_requested(env):
        from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer

        done["ple"] = install_ple_ablation(Qwen4ExpPLELayer)
        logger.info("[qwen4_ablation] PLE n-gram contribution ablated: Qwen4ExpPLELayer.forward runs in full and returns its "
                    "input stream (%s=%s; patch %s)", ENV_ABLATE_PLE, env.get(ENV_ABLATE_PLE), "installed" if done["ple"] else "already present")
    expected = qsa_budget_expected(env)
    if expected is not None:
        from vllm.models.qwen4_exp.nvidia.qsa_indexer import QSAIndexer

        done["qsa_budget"] = install_qsa_budget_check(QSAIndexer, expected)
        logger.info("[qwen4_ablation] QSA indexer budget expected %d tokens (%s; set through hf_overrides text_config.indexer_budget, "
                    "verified when the indexers are built)", expected, ENV_QSA_BUDGET)
    return done


# ----------------------------------------------------------------------------- read-backs for the harness (string-named RPCs)
def inspect_model(model) -> dict:
    """What the harness reads back from every worker through the plugin's worker extension (`qwen4_ablation_state`): how many
    `Qwen4ExpPLELayer` modules the model holds and whether each carries the knock-out patch, and the token budget / block top-k
    of every `QSAIndexer`.  Pure inspection; the result is JSON-serialisable."""
    model = getattr(model, "_orig_mod", model)
    ple_layers = [m for m in model.modules() if type(m).__name__ == "Qwen4ExpPLELayer"]
    indexers = [m for m in model.modules() if type(m).__name__ == "QSAIndexer"]
    return {
        "ple_layers": len(ple_layers),
        "ple_patched": [getattr(type(m).forward, "_qwen4_ablation", None) == PLE_PATCH_MARK for m in ple_layers],
        "indexers": len(indexers),
        "indexer_budgets": sorted({int(m.token_topk) for m in indexers}),
        "indexer_block_topk": sorted({int(m.block_topk) for m in indexers}),
    }


def tensor_inventory(model) -> dict:
    """Every distinct parameter / buffer of the model as [name, device type, bytes, dtype], plus this worker's CUDA memory
    counters (`qwen4_tensor_inventory`); the harness categorises the names client-side (bench/decode_profile.py)."""
    import torch

    model = getattr(model, "_orig_mod", model)
    seen, rows = set(), []
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        rows.append([name, t.device.type, int(t.numel() * t.element_size()), str(t.dtype).replace("torch.", "")])
    out = {"tensors": rows}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out.update({"device": torch.cuda.get_device_name(), "allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 3),
                    "max_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 3),
                    "free_gib": round(free / 2**30, 3), "total_gib": round(total / 2**30, 3)})
    return out
