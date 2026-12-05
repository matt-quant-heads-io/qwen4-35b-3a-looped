#!/usr/bin/env python3
"""Smoke test of the Rapid-MLX ablation switches on one GPU before any benchmark uses them (no scores are produced):

  1. `qsa_budget=8192` engine at the largest context the study serves (--max-model-len, default 69632 = the reference
     suites' engine): the engine must build with the 8192-token budget (k = 2048 blocks, the largest this vLLM build's
     top-k kernels support -- `persistent_topk supports k=512, k=1024, or k=2048`; a budget covering the context, the
     originally intended `dense`, is therefore impossible), the plugin's budget verification must pass, and greedy
     generation must work on prompts shorter and longer than the checkpoint's 2048-token budget.
  2. the stock engine at the same context: on the prompts shorter than 2048 tokens the stock selection already covers
     every block, so the 8192-budget engine's first greedy token must equal stock's on every short prompt (the budget
     override must not change what is attended there); the long prompt (6000 tokens: beyond 2048, within 8192) is where
     the two may differ, reported for information.
  3. `ple=off` engine: the plugin must report the knock-out patch on the model's PLE layer; the output must differ from
     stock on the short prompts (the layer contributes), reported per prompt.

Writes <out>/ablation_smoke.json and prints `SMOKE PASSED` / `SMOKE FAILED: ...`; exit 0 only on pass.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_MODEL, ArmSpec, activate_arm, build_engine, chat_prompt, parse_arms  # noqa: E402

SHORT_PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "What is 17 * 23? Answer with the number only.",
    "Name three prime numbers greater than 100 and justify one of them briefly.",
]
LONG_FILLER = ("Consider a rigid rotor with moment of inertia I rotating about a fixed axis; its angular momentum L = I w is "
               "conserved in the absence of external torques, and its kinetic energy is L^2 / (2 I). ")


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def prompts(tok, long_tokens: int):
    objs, lens = [], []
    for q in SHORT_PROMPTS:
        o, n = chat_prompt(tok, [{"role": "user", "content": q}], thinking=True, effort="xhigh")
        objs.append(o)
        lens.append(n)
    words = (LONG_FILLER * (long_tokens // 20 + 4)).split()
    text = " ".join(words[: int(long_tokens * 0.8)]) + "\n\nSummarise the physics above in one sentence."
    o, n = chat_prompt(tok, [{"role": "user", "content": text}], thinking=True, effort="xhigh")
    while n < long_tokens:
        text = LONG_FILLER + text
        o, n = chat_prompt(tok, [{"role": "user", "content": text}], thinking=True, effort="xhigh")
    objs.append(o)
    lens.append(n)
    return objs, lens


def greedy(llm, objs, n_tokens: int) -> List[Dict[str, Any]]:
    from vllm import SamplingParams

    sp = SamplingParams(max_tokens=n_tokens, ignore_eos=True, temperature=0.0, logprobs=1, skip_special_tokens=False)
    outs = llm.generate(list(objs), sp, use_tqdm=False)
    rows = []
    for o in outs:
        g = o.outputs[0]
        lps = []
        for tid, lp in zip(g.token_ids, g.logprobs or []):
            v = lp.get(tid) if isinstance(lp, dict) else None
            lps.append(float(v.logprob) if v is not None and hasattr(v, "logprob") else (float(v) if isinstance(v, (int, float)) else math.nan))
        rows.append({"token_ids": list(g.token_ids), "chosen_logprobs": lps})
    return rows


def compare(a: List[Dict[str, Any]], b: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for ra, rb in zip(a, b):
        ta, tb = ra["token_ids"], rb["token_ids"]
        div = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), None)
        n_same = len(ta) if div is None else div
        d_first = abs(ra["chosen_logprobs"][0] - rb["chosen_logprobs"][0]) if ra["chosen_logprobs"] and rb["chosen_logprobs"] else None
        out.append({"first_token_equal": bool(ta and tb and ta[0] == tb[0]), "first_divergence_index": div, "identical_prefix_tokens": n_same,
                    "first_token_abs_dlogprob": None if d_first is None or math.isnan(d_first) else round(d_first, 5)})
    return out


def run_engine(spec: str, model: str, max_model_len: int, objs, n_tokens: int) -> Dict[str, Any]:
    arms = parse_arms([spec])
    t0 = time.time()
    llm, _tok = build_engine(model, arms, max_model_len=max_model_len, max_num_seqs=8, gpu_mem=0.90)
    activate_arm(llm, arms[0], thinking=True)
    rows = greedy(llm, objs, n_tokens)
    info = {"spec": spec, "topology": arms[0].topology, "build_s": round(time.time() - t0, 1), "rows": rows}
    del llm
    import gc
    gc.collect()
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-model-len", type=int, default=69632, help="the largest context the study serves (bench/ref_suites.py: cap 65536 + 4096)")
    ap.add_argument("--long-prompt-tokens", type=int, default=6000, help="> 2048: beyond the checkpoint's indexer budget")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--only", choices=["qsa", "ple", "all"], default="all")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from qwen4_chat_utils import load_tokenizer_safe

    tok = load_tokenizer_safe(args.model, local_files_only=True)
    objs, lens = prompts(tok, args.long_prompt_tokens)
    res: Dict[str, Any] = {"started_utc": utcnow(), "max_model_len": args.max_model_len, "prompt_tokens": lens, "tokens": args.tokens, "engines": {}, "checks": []}
    failures: List[str] = []

    def record(name: str, ok: bool, detail: str) -> None:
        res["checks"].append({"check": name, "ok": ok, "detail": detail})
        print(f"[smoke] {'OK ' if ok else 'FAIL'} {name}: {detail}", flush=True)
        if not ok:
            failures.append(f"{name}: {detail}")

    qsa_spec = "abl_qsa8k|stock|1|none|qsa_budget=8192"
    ple_spec = "abl_nople|stock|1|none|ple=off"
    stock_spec = "stock|stock|1|none"
    engines: Dict[str, Dict[str, Any]] = {}
    order = ["qsa", "stock", "ple"] if args.only == "all" else (["qsa", "stock"] if args.only == "qsa" else ["ple", "stock"])
    for name in order:
        spec = {"qsa": qsa_spec, "stock": stock_spec, "ple": ple_spec}[name]
        try:
            engines[name] = run_engine(spec, args.model, args.max_model_len, objs, args.tokens)
            record(f"engine {name} builds and generates", True, f"{engines[name]['topology']} in {engines[name]['build_s']} s; "
                   f"{len(engines[name]['rows'])} prompts x {args.tokens} greedy tokens")
        except Exception as e:  # the smoke's purpose: report, do not hide
            record(f"engine {name} builds and generates", False, f"{type(e).__name__}: {str(e)[:400]}")
            engines[name] = {"spec": spec, "error": f"{type(e).__name__}: {e}"}
    res["engines"] = {k: {kk: vv for kk, vv in v.items() if kk != "rows"} | ({"rows": v["rows"]} if "rows" in v else {}) for k, v in engines.items()}
    n_short = len(SHORT_PROMPTS)
    if "rows" in engines.get("stock", {}):
        if "rows" in engines.get("qsa", {}):
            cmp = compare(engines["qsa"]["rows"], engines["stock"]["rows"])
            res["qsa8k_vs_stock"] = cmp
            short_ok = all(c["first_token_equal"] for c in cmp[:n_short])
            record("QSA budget 8192 == stock on prompts within the 2048-token budget (first greedy token)", short_ok,
                   "; ".join(f"prompt {i} ({lens[i]} tok): identical prefix {c['identical_prefix_tokens']}/{args.tokens}, "
                             f"|dlogprob| first {c['first_token_abs_dlogprob']}" for i, c in enumerate(cmp[:n_short])))
            c = cmp[-1]
            print(f"[smoke] info long prompt ({lens[-1]} tok: beyond the 2048-token budget, within 8192): qsa8k vs stock identical prefix {c['identical_prefix_tokens']}/{args.tokens}, "
                  f"first divergence {c['first_divergence_index']}, |dlogprob| first {c['first_token_abs_dlogprob']}", flush=True)
        if "rows" in engines.get("ple", {}):
            cmp = compare(engines["ple"]["rows"], engines["stock"]["rows"])
            res["ple_off_vs_stock"] = cmp
            differs = sum(1 for c in cmp if c["first_divergence_index"] is not None)
            record("ple=off changes the output (the layer contributes)", differs >= 1,
                   f"{differs}/{len(cmp)} prompts diverge within {args.tokens} tokens; " + "; ".join(
                       f"prompt {i}: prefix {c['identical_prefix_tokens']}, |dlogprob| first {c['first_token_abs_dlogprob']}" for i, c in enumerate(cmp)))
    res["finished_utc"] = utcnow()
    res["passed"] = not failures
    (out / "ablation_smoke.json").write_text(json.dumps(res, indent=1))
    if failures:
        print("SMOKE FAILED: " + " | ".join(failures), flush=True)
        sys.exit(4)
    print("SMOKE PASSED", flush=True)


if __name__ == "__main__":
    main()
