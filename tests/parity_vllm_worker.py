#!/usr/bin/env python3
"""One vLLM engine, one configuration: dump teacher-forced log-probs and greedy continuations.

Run under `/opt/vllm/bin/vllm-python` (a vLLM engine owns its GPU for the life of the process,
so `tests/test_real_model_parity.py` spawns one of these per configuration, one per GPU):

    vllm-python tests/parity_vllm_worker.py --mode stock                         --out stock.json
    vllm-python tests/parity_vllm_worker.py --mode stock  --hc-unfused           --out stock_unfused.json
    vllm-python tests/parity_vllm_worker.py --mode looped --passes 2             --out looped_T2.json
    vllm-python tests/parity_vllm_worker.py --mode looped --passes 2 --hc-unfused --out looped_T2_unfused.json
    vllm-python tests/parity_vllm_worker.py --mode control                       --out control.json
    vllm-python tests/parity_vllm_worker.py --mode looped --passes 3 --ckpt runs/.../ckpt.safetensors

Modes:
  stock    plain `Qwen4ExpForConditionalGeneration` from vLLM (no plugin architecture override)
  looped   `LoopedQwen4MoeForCausalLM` (vendored plugin) at T=--passes; `--ckpt none` keeps the
           adapter zero-initialised
  control  the single-pass `control_t1` topology (d=1 LoRA control) with the same checkpoint rule

Engine settings are pinned identically for every mode so that any difference between two dumps
comes from the model code, not from the engine (see ENGINE_SETTINGS below for the reasons):
  * the engine runs in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0), so the --hc-unfused
    monkeypatch below is visible to the model and to CUDA-graph capture;
  * breakable CUDA graphs are off for every architecture (vLLM auto-enables them only for the
    stock architecture name, which also moves the PLE n-gram table to pinned host memory);
  * the PLE n-gram table placement is the same for every architecture (--ple-host; a BF16
    checkpoint keeps the 41 GB table in pinned host memory, an FP8 one on the device);
  * FlashInfer timing-based autotune is off (the tactic it picks differs run to run and changes
    FP8 numerics, so two stock engines would not even agree with each other);
  * GDN prefill backend is pinned to triton; seed 0; prefix caching off.

--hc-unfused replaces vLLM's fused hyper-connection `combine_and_mix` (combine + RMSNorm in one
kernel, norm taken from the fp32 combined state) by `mix(combine(...))` (norm taken from the
bf16-materialised state). The looped plugin must materialise the residual stream between
passes to apply the cross-pass mixers, so its extra passes necessarily take the unfused path;
running both the stock model and the plugin unfused puts them on identical numerics, which is
what makes a bit-exact zero-init identity test possible.

Output JSON: per prompt, the prompt token ids, the log-prob of every prompt token after the
first (teacher-forced), the greedy continuation token ids + log-probs, and engine metadata.
With --trace-core (looped mode, T>=2) it also records, for the first prompt, per core layer the
max |pass-2 - pass-1| of the materialised layer input, the attention block input and the layer
output, so a wiring fault can be localised to a layer and a sub-block.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party" / "loopedqwen"

ENGINE_SETTINGS = dict(
    trust_remote_code=True,
    dtype="auto",
    max_num_seqs=16,
    enable_prefix_caching=False,
    seed=0,
    compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    additional_config={"gdn_prefill_backend": "triton"},
    enable_flashinfer_autotune=False,
    attention_config={"indexer_kv_dtype": "fp8"},
)

# Fixed probe texts. Mixed domains so every layer type and the MoE router see varied input;
# the chat-formatted ones go through the Qwen4 chat template with thinking on and off.
PLAIN_TEXTS = [
    "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n"
    "        return n\n    a, b = 0, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return b\n\n"
    "def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n"
    "        if n % d == 0:\n            return False\n    return True\n",
    "The Riemann zeta function is defined for complex numbers s with real part greater than 1 by the "
    "absolutely convergent series zeta(s) = sum over n >= 1 of n^(-s), and it extends by analytic continuation "
    "to a meromorphic function on the whole complex plane with a single simple pole at s = 1. Its non-trivial "
    "zeros lie in the critical strip 0 < Re(s) < 1, and the Riemann hypothesis asserts that they all have real "
    "part exactly one half. Euler's product formula connects the zeta function to the prime numbers.",
    "Patient is a 54-year-old male presenting with a three-day history of productive cough, fever of 38.9 C, "
    "and right-sided pleuritic chest pain. Respiratory rate is 24, oxygen saturation 93% on room air, blood "
    "pressure 128/82. Chest radiograph shows a right lower lobe consolidation. Laboratory results: white cell "
    "count 14.2, CRP 186, creatinine 1.1, sodium 134. The differential diagnosis includes community-acquired "
    "pneumonia, and the CURB-65 score should be calculated to guide the decision between outpatient and inpatient care.",
    "In the year 1620, a small ship left the port of Plymouth carrying one hundred and two passengers. The voyage "
    "lasted sixty-six days, during which the vessel was battered by storms that cracked a main beam. When land "
    "was finally sighted, it was not the intended destination near the Hudson River but the hook of Cape Cod. "
    "Before going ashore, the men aboard drafted and signed a compact that bound them to a civil body politic.",
]
CHAT_PROMPTS = [
    ("Write a Python function that merges two sorted lists into one sorted list without using sorted().", False),
    ("What is the sum of all positive integers n <= 100 such that n is divisible by 3 or 5? Think step by step.", True),
    ("Explain in two sentences why the sky is blue.", False),
    ("A train leaves at 3:15 pm and arrives at 7:42 pm. How long is the journey in minutes?", True),
]


def build_inputs(tok):
    sys.path.insert(0, str(VENDOR))
    from qwen4_chat_utils import render_chat_ids  # vendored helper handles the Qwen4 template variants

    inputs = []
    for t in PLAIN_TEXTS:
        ids = tok.encode(t, add_special_tokens=False)
        inputs.append({"kind": "plain", "text": t[:60], "prompt_token_ids": [int(x) for x in ids]})
    for text, think in CHAT_PROMPTS:
        ids = render_chat_ids(
            tok,
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            enable_thinking=think,
            reasoning_effort="high" if think else None,
        )
        inputs.append({"kind": f"chat_think={int(think)}", "text": text[:60], "prompt_token_ids": ids})
    return inputs


def patch_hc_unfused():
    """Make every hyper-connection transition materialise the residual stream in bf16."""
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        return self.mix(self.combine(hidden_states, prev_block_output, prev_injection))

    hc.GatedResidual.combine_and_mix = combine_and_mix


def install_core_trace(model, rec: dict, active: dict):
    """Hooks on core layer pass 1 and pass 2 twins (looped T>=2 only)."""
    import torch

    core = model.model if hasattr(model, "model") else model.language_model
    cs, ce = core.loop_cfg.core_start, core.loop_cfg.core_end

    def mat(layer, h, bo, inj):
        return h if bo is None else layer.attn_hyper_connection.combine(h, bo, inj)

    def layer_pre(tag):
        def hook(mod, args, kwargs):
            if active["on"]:
                rec.setdefault(tag, {})["in"] = mat(
                    mod, kwargs["hidden_states"], kwargs.get("prev_block_output"), kwargs.get("prev_injection")
                ).detach().float()
        return hook

    def layer_post(tag):
        def hook(mod, args, kwargs, out):
            if active["on"]:
                h, bo, inj = out
                rec.setdefault(tag, {})["out"] = mod.mlp_hyper_connection.combine(h, bo, inj).detach().float()
        return hook

    def attn_pre(tag):
        def hook(mod, args, kwargs):
            if active["on"]:
                x = kwargs.get("hidden_states", args[0] if args else None)
                rec.setdefault(tag, {})["attn_in"] = x.detach().float()
        return hook

    for i in range(ce - cs):
        lid = cs + i
        for tag, layer in ((f"p1.{lid}", core.layers[lid]), (f"p2.{lid}", core.loop_pass_layers[0][i])):
            layer.register_forward_pre_hook(layer_pre(tag), with_kwargs=True)
            layer.register_forward_hook(layer_post(tag), with_kwargs=True)
            attn = getattr(layer, "linear_attn", None) or layer.self_attn
            attn.register_forward_pre_hook(attn_pre(tag), with_kwargs=True)

    def we_post(mod, args, kwargs, out):
        if active["on"]:
            rec["we"] = {"anchor": args[0].detach().float(), "m_prev": args[1].detach().float(), "out": out.detach().float()}

    core.workspace_entries[0].register_forward_hook(we_post, with_kwargs=True)
    return cs, ce


def summarize_core_trace(rec: dict, cs: int, ce: int, n: int) -> dict:
    we = rec["we"]
    out = {
        "entry_gate_out_minus_anchor_max": float((we["out"][:n] - we["anchor"][:n]).abs().max()),
        "pass1_out_minus_anchor_max": float((we["m_prev"][:n] - we["anchor"][:n]).abs().max()),
        "layers": {},
    }
    for lid in range(cs, ce):
        a, b = rec[f"p1.{lid}"], rec[f"p2.{lid}"]
        out["layers"][str(lid)] = {
            k: float((a[k][:n] - b[k][:n]).abs().max()) for k in ("in", "attn_in", "out")
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--mode", choices=["stock", "looped", "control"], required=True)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--ckpt", default="none", help="adapter safetensors path or 'none' (zero-init)")
    ap.add_argument("--cd-omega", type=float, default=None, help="LoopCD omega; default 0 for zero-init")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--hc-unfused", action="store_true", help="unfused hyper-connection numerics (see module doc)")
    ap.add_argument("--trace-core", action="store_true", help="looped T>=2: per-layer pass-1 vs pass-2 trace")
    ap.add_argument(
        "--ple-host",
        choices=("auto", "on", "off", "disk"),
        default="auto",
        help="PLE n-gram table in pinned host memory (on), on the device (off), or read per step from "
        "the checkpoint files (disk; page cache shared between co-located engines); auto = on for a "
        "BF16 checkpoint (41 GB table + 66 GB trunk exceed one 96 GB card), off for FP8",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if args.mode in ("looped", "control"):
        os.environ["VLLM_LOOPED_CKPT"] = args.ckpt
        os.environ["VLLM_LOOPED_NO_AUTO_DOWNLOAD"] = "1"
        if args.mode == "control":
            os.environ["VLLM_LOOPED_CONTROL_T1"] = "1"
            os.environ["VLLM_LOOPED_NUM_PASSES"] = "1"
            os.environ["VLLM_LOOPED_CD_OMEGA"] = "0.0"
        else:
            os.environ.pop("VLLM_LOOPED_CONTROL_T1", None)
            os.environ["VLLM_LOOPED_NUM_PASSES"] = str(args.passes)
            omega = args.cd_omega
            if omega is None:
                omega = 0.0 if args.ckpt.lower() == "none" else (0.15 if args.passes >= 3 else 0.0)
            os.environ["VLLM_LOOPED_CD_OMEGA"] = str(omega)
    else:
        # make sure a stale environment cannot turn the stock run into a looped one
        for k in list(os.environ):
            if k.startswith("VLLM_LOOPED_"):
                del os.environ[k]

    import torch
    from vllm import LLM, SamplingParams

    if args.hc_unfused:
        patch_hc_unfused()

    sys.path.insert(0, str(VENDOR))
    from qwen4_chat_utils import load_tokenizer_safe

    tok = load_tokenizer_safe(args.model, local_files_only=True)
    inputs = build_inputs(tok)

    if args.ple_host == "auto":
        cfg_path = Path(args.model) / "config.json"
        if not cfg_path.is_file():
            from huggingface_hub import hf_hub_download

            cfg_path = Path(hf_hub_download(args.model, "config.json", local_files_only=True))
        hf_cfg = json.loads(cfg_path.read_text())
        ple_host = hf_cfg.get("quantization_config") is None  # BF16 checkpoint -> host
    else:
        ple_host = args.ple_host in ("on", "disk")
    ple_disk = args.ple_host == "disk"

    llm_kw = dict(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        # The same PLE n-gram table placement for every arm (the plugin registers its architecture
        # names into vLLM's engram table, so stock and looped resolve the same engram defaults).
        engram_config={"cpu_offload": ple_host, "disk_offload": ple_disk, "dp_shared_memory": False},
        **ENGINE_SETTINGS,
    )
    if args.mode in ("looped", "control"):
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        assert "LoopedQwen4MoeForCausalLM" in ModelRegistry.get_supported_archs()
        llm_kw["hf_overrides"] = {"architectures": ["LoopedQwen4MoeForCausalLM"]}
        llm_kw["worker_extension_cls"] = "vllm_looped_qwen38.worker_ext.LoopedWorkerExtension"

    t0 = time.time()
    llm = LLM(**llm_kw)
    load_s = time.time() - t0

    def engine_facts(model):
        ple = None
        for name, mod in model.named_modules():
            if name.endswith("ple_embedding.ngram_embedding"):
                ple = f"{type(mod).__name__}@{mod.weight.device}"
                break
        return {"model_cls": type(model).__name__, "ple_embedding": ple}

    facts = llm.apply_model(engine_facts)[0]
    vcfg = llm.llm_engine.vllm_config
    comp = vcfg.compilation_config
    facts["use_breakable_cudagraph"] = bool(comp.use_breakable_cudagraph)
    facts["cudagraph_mode"] = str(comp.cudagraph_mode).split(".")[-1]
    facts["mamba_ssm_cache_dtype"] = str(vcfg.cache_config.mamba_ssm_cache_dtype)
    facts["mamba_cache_dtype"] = str(vcfg.cache_config.mamba_cache_dtype)
    facts["block_size"] = int(vcfg.cache_config.block_size or 0)

    trace_rec: dict = {}
    trace_active = {"on": False}
    trace_bounds = None
    if args.trace_core:
        assert args.mode == "looped" and args.passes >= 2, "--trace-core needs looped mode with T>=2"
        trace_bounds = llm.apply_model(lambda m: install_core_trace(m, trace_rec, trace_active))[0]

    # 1. Teacher-forced log-probs of every prompt token (prompt_logprobs=0 -> only the realised token).
    sp_tf = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0, logprobs=0)
    if args.trace_core:
        trace_active["on"] = True
        llm.generate([{"prompt_token_ids": inputs[0]["prompt_token_ids"]}], sp_tf, use_tqdm=False)
        trace_active["on"] = False
    outs_tf = llm.generate([{"prompt_token_ids": x["prompt_token_ids"]} for x in inputs], sp_tf, use_tqdm=False)
    # 2. Greedy continuations.
    sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_new, logprobs=0)
    outs_gen = llm.generate([{"prompt_token_ids": x["prompt_token_ids"]} for x in inputs], sp_gen, use_tqdm=False)

    records = []
    for x, o_tf, o_gen in zip(inputs, outs_tf, outs_gen):
        ids = x["prompt_token_ids"]
        plps = o_tf.prompt_logprobs or []
        tf = []
        for pos in range(1, len(ids)):
            d = plps[pos] if pos < len(plps) else None
            if d is None:
                tf.append(None)
            else:
                lp = d.get(ids[pos])
                tf.append(None if lp is None else float(lp.logprob))
        gen = o_gen.outputs[0]
        gen_lp = [float(next(iter(d.values())).logprob) if d else None for d in (gen.logprobs or [])]
        records.append(
            {
                "kind": x["kind"],
                "text": x["text"],
                "prompt_token_ids": ids,
                "teacher_forced_logprobs": tf,
                "greedy_token_ids": [int(t) for t in gen.token_ids],
                "greedy_logprobs": gen_lp,
                "greedy_text": gen.text,
            }
        )

    meta = {
        "mode": args.mode,
        "passes": 1 if args.mode != "looped" else args.passes,
        "ckpt": args.ckpt,
        "cd_omega": os.environ.get("VLLM_LOOPED_CD_OMEGA"),
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0),
        "load_seconds": round(load_s, 1),
        "hc_unfused": bool(args.hc_unfused),
        "ple_host": bool(ple_host),
        "ple_disk": bool(ple_disk),
        "engine": facts,
        "engine_settings": {k: v for k, v in ENGINE_SETTINGS.items() if k not in ("trust_remote_code", "dtype")},
        "vllm_env": {k: v for k, v in os.environ.items() if k.startswith("VLLM_LOOPED_")},
    }
    payload = {"meta": meta, "records": records}
    if args.trace_core:
        cs, ce = trace_bounds
        payload["core_trace"] = summarize_core_trace(trace_rec, cs, ce, len(inputs[0]["prompt_token_ids"]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1))
    print(f"[parity-worker] wrote {args.out} ({len(records)} prompts, engine load {load_s:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
