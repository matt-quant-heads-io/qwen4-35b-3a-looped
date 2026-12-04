#!/usr/bin/env python3
"""One vLLM engine, one configuration: dump teacher-forced log-probs and greedy continuations.

Run under `/opt/vllm/bin/vllm-python` (a vLLM engine owns its GPU for the life of the process,
so `tests/test_real_model_parity.py` spawns one of these per configuration):

    vllm-python tests/parity_vllm_worker.py --mode stock       --out stock_a.json
    vllm-python tests/parity_vllm_worker.py --mode looped --passes 2 --out looped_T2.json
    vllm-python tests/parity_vllm_worker.py --mode control     --out control.json
    vllm-python tests/parity_vllm_worker.py --mode looped --passes 3 --ckpt runs/.../ckpt.safetensors

Modes:
  stock    plain `Qwen4MoeForCausalLM` from vLLM (no plugin architecture override)
  looped   `LoopedQwen4MoeForCausalLM` (vendored plugin) at T=--passes; `--ckpt none` keeps the
           adapter zero-initialised, which must reproduce stock exactly
  control  the single-pass `control_t1` topology (d=1 LoRA control) with the same checkpoint rule

Output JSON: per prompt, the prompt token ids, the log-prob of every prompt token after the
first (teacher-forced), the greedy continuation token ids, and engine metadata.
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
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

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

    sys.path.insert(0, str(VENDOR))
    from qwen4_chat_utils import load_tokenizer_safe

    tok = load_tokenizer_safe(args.model, local_files_only=True)
    inputs = build_inputs(tok)

    llm_kw = dict(
        model=args.model,
        trust_remote_code=True,
        dtype="auto",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        max_num_seqs=16,
        enable_prefix_caching=False,
        seed=0,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
        additional_config={"gdn_prefill_backend": "triton"},
    )
    if args.mode in ("looped", "control"):
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        assert "LoopedQwen4MoeForCausalLM" in ModelRegistry.get_supported_archs()
        llm_kw["hf_overrides"] = {"architectures": ["LoopedQwen4MoeForCausalLM"]}
        llm_kw["worker_extension_cls"] = "vllm_looped_qwen38.worker_ext.LoopedWorkerExtension"

    t0 = time.time()
    try:
        llm = LLM(**llm_kw, attention_config={"indexer_kv_dtype": "fp8"})
    except TypeError:
        llm = LLM(**llm_kw)
    load_s = time.time() - t0

    # 1. Teacher-forced log-probs of every prompt token (prompt_logprobs=0 -> only the realised token).
    sp_tf = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0, logprobs=0)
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
        "vllm_env": {k: v for k, v in os.environ.items() if k.startswith("VLLM_LOOPED_")},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"meta": meta, "records": records}, indent=1))
    print(f"[parity-worker] wrote {args.out} ({len(records)} prompts, engine load {load_s:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
