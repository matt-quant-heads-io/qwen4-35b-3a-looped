"""vLLM V1 WorkerExtension for zero-restart in-place hot-swapping of
LoopedQwen3.8 adapters (`0.2s`) and `LoopCD-Hidden` `omega` (`0.001s`).

Preserves all buffer `data_ptr()`s so captured CUDA Graphs and `torch.compile`
artifacts remain 100% valid across swaps without engine restarts.
"""
from __future__ import annotations

import math


class LoopedWorkerExtension:
    """Mixin attached to vLLM GPUWorker via `worker_extension_cls`."""

    def _unwrap_causal_lm(self):
        mr = getattr(self, "model_runner", None)
        model = getattr(mr, "model", None) if mr is not None else getattr(self, "model", None)
        model = getattr(model, "_orig_mod", model)
        if hasattr(model, "reload_loop_adapters"):
            return model
        if hasattr(model, "language_model") and hasattr(model.language_model, "reload_loop_adapters"):
            return model.language_model
        raise RuntimeError(f"Could not locate LoopedQwen3_5ForCausalLM on {type(model)}")

    def reload_loop_adapters(self, ckpt_path: str) -> str:
        lm = self._unwrap_causal_lm()
        return lm.reload_loop_adapters(ckpt_path)

    def set_loop_cd_omega(self, omega: float) -> float:
        val = float(omega)
        if not math.isfinite(val):
            raise ValueError(f"omega must be finite, got {omega!r}")
        lm = self._unwrap_causal_lm()
        return lm.set_loop_cd_omega(val)

    def set_loop_cd_thinking(self, thinking: bool) -> bool:
        """Engine-wide global toggle gating `LoopCD-Hidden` for homogeneous thinking vs direct batches."""
        lm = self._unwrap_causal_lm()
        return lm.set_loop_cd_thinking(bool(thinking))

    # --- read-backs for the adapter study's harness (bench/common.py, bench/decode_profile.py).  vLLM serialises RPC methods by
    # name (a Python callable would need pickle, which stays disabled), so every read-back is a method here; the extension is
    # attached to every engine of the study, the stock one included (methods only; nothing here changes a computation).
    def _model_module(self):
        mr = getattr(self, "model_runner", None)
        model = getattr(mr, "model", None) if mr is not None else getattr(self, "model", None)
        return getattr(model, "_orig_mod", model)

    def qwen4_ablation_state(self) -> dict:
        """PLE knock-out patch presence and QSA indexer budgets of this worker's model (qwen4_ablation.inspect_model)."""
        from .qwen4_ablation import inspect_model

        return inspect_model(self._model_module())

    def qwen4_tensor_inventory(self) -> dict:
        """Every parameter / buffer with device and size, plus CUDA memory counters (qwen4_ablation.tensor_inventory)."""
        from .qwen4_ablation import tensor_inventory

        return tensor_inventory(self._model_module())

    def loop_cd_state(self) -> dict:
        """The plugin's effective loop / LoopCD configuration (passes, mode, omega, reference pass, thinking gate) for the logs."""
        lm = self._unwrap_causal_lm()
        model = getattr(lm, "model", lm)
        cfg = getattr(model, "loop_cfg", None)
        out = {}
        for k in ("num_passes", "mode", "loop_cd_omega", "loop_cd_ref", "loop_cd_rms_match", "loop_cd_thinking",
                  "loop_cd_outlier_thresh", "think_start_token_id", "think_end_token_id"):
            if cfg is not None and hasattr(cfg, k):
                v = getattr(cfg, k)
                out[k] = v if isinstance(v, (int, float, str, bool, type(None))) else str(v)
        for b in ("cd_omega_buf", "cd_thinking_buf"):
            t = getattr(model, b, None)
            if t is not None:
                out[b] = float(t.float().item())
        return out


LoopedAdapterHotSwapExtension = LoopedWorkerExtension
