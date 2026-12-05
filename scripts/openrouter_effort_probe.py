#!/usr/bin/env python3
"""Verify the pinned grader model's reasoning-effort knob with repeated samples before pinning it (written for the Qwen3.8-Max 0902 pin;
the DeepSeek V4.1 Flash pin of 2026-12-05 was probed on two prompts x five spellings x two samples, see the protocol).

For each effort spelling (low / high / max / xhigh, the values OpenRouter accepts for reasoning_effort) the probe sends N independent
samples of the same prompts (one pool-style olympiad math item with a known integer answer, one unit-tested
coding item) and records reasoning tokens, cost, latency and execution-verified correctness per call.  The
pinned level for the study must be the one with the highest mean reasoning tokens; a single-sample comparison
cannot establish that because the endpoint samples at its default temperature.

  . scripts/openrouter_env.sh
  printf '%s\\n' "$OPENROUTER_API_KEY" | scripts/as_grader.sh /opt/vllm/bin/python -u scripts/openrouter_effort_probe.py \\
      --api-key-stdin --out /dev/shm/data/teacher_traces/effort_probe.json --n 5
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party" / "loopedqwen"
for p in (ROOT / "scripts", VENDOR, VENDOR / "scripts"):
    sys.path.insert(0, str(p))

from openrouter_client import JUDGE_MODEL, JUDGE_PROVIDER, OpenRouterClient, result_summary, stable_seed  # noqa: E402
from train_v3_rlvr import build_verified_math_rlvr_items, verify_rlvr_item  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5, help="samples per (effort, prompt)")
    ap.add_argument("--efforts", default="low,high,max,xhigh")
    ap.add_argument("--code-pool", default="/dev/shm/data/v3_bugopt/rlvr_pool.jsonl")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--provider", default=JUDGE_PROVIDER)
    ap.add_argument("--api-key-stdin", action="store_true")
    args = ap.parse_args()

    key = OpenRouterClient.key_from_stdin() if args.api_key_stdin else OpenRouterClient.key_from_env()

    # Probe prompts: a math item from the SAME generator family as the pool but a different seed (not a
    # training prompt), and the first unit-tested KodCode item of the code pool.
    math_item = build_verified_math_rlvr_items(1, seed=777)[0]
    code_item = next(json.loads(ln) for ln in open(args.code_pool) if ln.strip() and '"kodcode"' in ln)
    prompts = {"math_boxed": math_item, "kodcode": code_item}

    out = {"model": args.model, "provider": args.provider, "n_per_cell": args.n, "max_tokens": args.max_tokens, "prompts": {k: v["prompt"][:400] for k, v in prompts.items()}, "cells": {}, "calls": []}
    t0 = time.time()
    for effort in [e.strip() for e in args.efforts.split(",") if e.strip()]:
        client = OpenRouterClient(key, model=args.model, provider=args.provider, effort=effort, timeout_read=900.0)
        jobs = [
            {"messages": [{"role": "user", "content": it["prompt"]}], "max_tokens": args.max_tokens, "seed": stable_seed("effort_probe", effort, name, i), "tag": f"{effort}::{name}::{i}"}
            for name, it in prompts.items()
            for i in range(args.n)
        ]
        results = client.complete_many(jobs, workers=args.workers)
        for job, res in zip(jobs, results):
            name = job["tag"].split("::")[1]
            it = prompts[name]
            raw = f"<think>\n{res.reasoning}\n</think>\n\n{res.content}"
            ok, why = verify_rlvr_item(it, raw, thinking=True, timeout_s=4.0) if res.ok else (False, "api_error")
            out["calls"].append({"effort": effort, "prompt": name, "tag": job["tag"], "correct": bool(ok), "verify_reason": why, "reasoning_chars": len(res.reasoning), "answer_chars": len(res.content), **result_summary(res), "error": res.error})
        for name in prompts:
            cell = [c for c in out["calls"] if c["effort"] == effort and c["prompt"] == name]
            rt = [int((c["usage"] or {}).get("completion_tokens_details", {}).get("reasoning_tokens") or 0) for c in cell if c["finish_reason"]]
            out["cells"][f"{effort}/{name}"] = {
                "n": len(cell), "ok_calls": sum(1 for c in cell if c["finish_reason"] is not None), "correct": sum(c["correct"] for c in cell),
                "reasoning_tokens_mean": round(statistics.mean(rt), 1) if rt else None, "reasoning_tokens_sd": round(statistics.pstdev(rt), 1) if len(rt) > 1 else None,
                "reasoning_tokens_all": sorted(rt), "cost_usd_total": round(sum(float(c["cost_usd"] or 0) for c in cell), 4),
                "latency_s_mean": round(statistics.mean(c["latency_s"] for c in cell), 1), "providers": sorted({str(c["provider"]) for c in cell}),
            }
            print(f"[effort_probe] {effort:>5} {name:>10}: {json.dumps(out['cells'][f'{effort}/{name}'])}", flush=True)
        out["cost_so_far_usd"] = round(sum(float(c["cost_usd"] or 0) for c in out["calls"]), 4)
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    out["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"[effort_probe] wrote {args.out} | total cost ${out['cost_so_far_usd']:.3f} | {out['elapsed_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
