#!/usr/bin/env python3
"""Reference suites of the Looped-Qwen3.8-27B release, on Qwen4-35B-A3B arms.

Runs the `full-external` protocol of the vendored evaluator
(`third_party/loopedqwen/scripts/vllm_eval_uncapped.py`: the protocol behind the published v3 / v3.1
numbers) with that script's own suite definitions, prompt builders and graders, unchanged:

    humaneval_plus_direct (164, greedy)      mbpp_plus_direct (378, greedy)
    humaneval_plus_think  (164, xhigh)       mbpp_plus_think  (378, xhigh)
    humanevalfix_think    (164, xhigh)       mmlu_pro_500     (500, xhigh, 14 categories x 36)
    livecodebench_v6_full (175, xhigh)       aime_2024_official (30) / aime_2025_official (30)
    gpqa_diamond_full     (198, xhigh; skipped by default -- bench/gpqa_diamond.py is the chart run)

Thinking suites use the Qwen4 thinking-mode sampling of that protocol (temperature 1.0, top_p 0.95,
top_k 20, reasoning effort xhigh). New-token caps are the protocol's own: humaneval_plus_think,
mbpp_plus_think, humanevalfix_think and mmlu_pro_500 are capped at 32,768 tokens by the suite table;
livecodebench_v6_full, aime_2024/2025_official (and gpqa_diamond_full) take `--cap-tokens` (default
65,536 = the "64k" column of the reference tables). Direct suites are greedy at 2,048 tokens. Every
summary records its own `max_tokens`. All suites of an arm are submitted to vLLM together so long
stragglers overlap with short completions, as in the vendored worker.

The vendored worker itself is not reused because it renders prompts through
`AutoTokenizer.apply_chat_template` and `LoopedQwen3_5ForCausalLM`; this harness goes through
`bench/common.py` (Qwen4 tokenizer helpers, `LoopedQwen4MoeForCausalLM`, adapter hot-swap).
Generated code is executed by the vendored graders in subprocesses -- run under scripts/as_grader.sh.

    scripts/as_grader.sh /opt/vllm/bin/python bench/ref_suites.py --arms "stock|stock|1|none" --out <dir>

Writes `<out>/<suite>_<tag>.jsonl` (one row per item: verdict, token counts and the decoded completion) and
`<out>/<suite>_<tag>.summary.json` per suite and arm.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_MODEL,
    VENDOR,
    activate_arm,
    build_engine,
    chat_prompt,
    parse_arms,
    write_jsonl,
)

if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
from scripts.vllm_eval_grid import build_prompt_for, grade_item_for  # noqa: E402
from scripts.vllm_eval_uncapped import load_suites_for_mode  # noqa: E402

DEFAULT_SKIP = ("gpqa_diamond_full",)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--arms", nargs="+", required=True, help="tag|mode|passes|ckpt (one topology per run)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap-tokens", type=int, default=65536,
                    help="New-token cap of livecodebench_v6_full / aime_* / gpqa_diamond_full (the other thinking suites are fixed at 32,768 by the protocol)")
    ap.add_argument("--aime-trials", type=int, default=1)
    ap.add_argument("--suites", default="", help="Comma-separated subset (default: all but --skip-suites)")
    ap.add_argument("--skip-suites", default=",".join(DEFAULT_SKIP))
    ap.add_argument("--max-model-len", type=int, default=0, help="Default: cap + 4096")
    ap.add_argument("--max-num-seqs", type=int, default=24)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--limit", type=int, default=0, help="Per-suite item cap (smoke tests)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    arms = parse_arms(args.arms)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    max_model_len = args.max_model_len or (args.cap_tokens + 4096)

    suites = load_suites_for_mode("full-external", cache_dir, cap_tokens=args.cap_tokens, aime_trials=args.aime_trials)
    keep = {s.strip() for s in args.suites.split(",") if s.strip()}
    skip = {s.strip() for s in args.skip_suites.split(",") if s.strip()}
    suites = {k: v for k, v in suites.items() if (not keep or k in keep) and k not in skip}
    if args.limit > 0:
        for v in suites.values():
            v["items"] = v["items"][: args.limit]
    print(f"[ref] suites: " + ", ".join(f"{k}({len(v['items'])})" for k, v in suites.items()), flush=True)

    pending = {a.tag: [s for s in suites if not (out / f"{s}_{a.tag}.summary.json").exists()] for a in arms}
    if not any(pending.values()):
        print("[ref] all arms already scored", flush=True)
        return

    llm, tok = build_engine(args.model, arms, max_model_len=max_model_len, max_num_seqs=args.max_num_seqs, gpu_mem=args.gpu_mem)
    from vllm import SamplingParams

    from qwen4_chat_utils import decode_tokens_keep_think

    # Render every suite's prompts once (identical across arms of the topology).
    rendered: Dict[str, List[Tuple[dict, int]]] = {}
    for sname, cfg in suites.items():
        rows = []
        for it in cfg["items"]:
            p, n = chat_prompt(tok, [{"role": "user", "content": build_prompt_for(sname, it)}], thinking=bool(cfg["thinking"]), effort=cfg.get("effort"))
            rows.append((p, n))
        rendered[sname] = rows

    for arm in arms:
        todo = pending[arm.tag]
        if not todo:
            print(f"[ref] {arm.tag}: already scored", flush=True)
            continue
        # A LoopCD arm's omega applies to thinking generation only and is engine-wide, so its thinking and its
        # direct suites are generated as two batches (the reference harness did the same, suite by suite); arms
        # without LoopCD keep the single batch over all pending suites, exactly as before.
        if arm.loopcd:
            groups = [[s for s in todo if bool(suites[s]["thinking"])], [s for s in todo if not bool(suites[s]["thinking"])]]
            groups = [g for g in groups if g]
        else:
            groups = [todo]
        jobs: List[Tuple[str, int]] = []
        outs: List[Any] = []
        for group in groups:
            g_thinking = bool(suites[group[0]]["thinking"])
            activate_arm(llm, arm, thinking=g_thinking)
            g_jobs: List[Tuple[str, int]] = []
            prompts: List[dict] = []
            sps: List[SamplingParams] = []
            for sname in group:
                cfg = suites[sname]
                for idx, (p, plen) in enumerate(rendered[sname]):
                    req_max = max(256, min(int(cfg["max_tokens"]), max_model_len - plen - 64))
                    kw: Dict[str, Any] = {"max_tokens": req_max, "skip_special_tokens": False, "temperature": float(cfg["temp"]), "top_p": float(cfg["top_p"])}
                    if int(cfg["top_k"]) > 0:
                        kw["top_k"] = int(cfg["top_k"])
                    if float(cfg["temp"]) > 0.0:
                        kw["seed"] = args.seed + idx
                    g_jobs.append((sname, idx))
                    prompts.append(p)
                    sps.append(SamplingParams(**kw))
            extra = f" (thinking={g_thinking}, LoopCD omega={arm.cd_omega if g_thinking else 0.0:g})" if arm.loopcd else ""
            print(f"[ref] {arm.tag}: generating {len(prompts)} completions across {len(group)} suites{extra}", flush=True)
            t0 = time.perf_counter()
            g_outs = llm.generate(prompts, sps)
            wall = time.perf_counter() - t0
            tot = sum(len(o.outputs[0].token_ids) for o in g_outs)
            print(f"[ref] {arm.tag}: {tot:,} tokens in {wall:.0f}s ({tot / max(wall, 1e-6):,.0f} tok/s)", flush=True)
            jobs.extend(g_jobs)
            outs.extend(g_outs)

        per_suite: Dict[str, List[dict]] = {s: [] for s in todo}
        for (sname, idx), o in zip(jobs, outs):
            cfg = suites[sname]
            it = cfg["items"][idx]
            g = o.outputs[0]
            thinking = bool(cfg["thinking"])
            raw = decode_tokens_keep_think(tok, g.token_ids, g.text)
            if thinking and not raw.lstrip().startswith("<think>"):
                raw = "<think>\n" + raw
            fin = str(g.finish_reason or "stop")
            ok = bool(grade_item_for(sname, it, raw, thinking))
            qid = str(it.get("question_id") or it.get("task_id") or it.get("id") or idx)
            # The decoded completion is stored with the verdict so an item can be re-graded (or audited) without
            # regenerating it; prompt_tokens is the rendered prompt length the request's max_tokens was derived from.
            per_suite[sname].append({"i": idx, "question_id": qid, "passed": ok, "tokens": len(g.token_ids), "finish": fin,
                                     "prompt_tokens": rendered[sname][idx][1], "raw": raw})

        for sname in todo:
            cfg = suites[sname]
            recs = per_suite[sname]
            n = len(recs)
            n_pass = sum(int(r["passed"]) for r in recs)
            n_trunc = sum(int(r["finish"] == "length") for r in recs)
            write_jsonl(out / f"{sname}_{arm.tag}.jsonl", recs)
            summary = {
                "suite": sname, "arm": arm.tag, "mode": arm.mode, "passes": arm.passes, "ckpt": arm.ckpt,
                "cd_omega": arm.cd_omega if bool(cfg["thinking"]) else 0.0, "cd_ref": arm.cd_ref if arm.loopcd else None,
                "ple": arm.ple, "qsa_budget": arm.qsa_budget_for(max_model_len), "base": arm.base, "kv_cache_dtype": arm.kv, "model_dir": arm.model_dir,
                "n": n, "passed": n_pass, "acc_pct": round(100.0 * n_pass / max(1, n), 2),
                "mean_tokens": round(sum(r["tokens"] for r in recs) / max(1, n), 1), "length_truncated": n_trunc,
                "thinking": bool(cfg["thinking"]), "effort": cfg.get("effort") if cfg["thinking"] else None,
                "max_tokens": int(cfg["max_tokens"]), "temp": float(cfg["temp"]), "top_p": float(cfg["top_p"]), "top_k": int(cfg["top_k"]),
                "protocol": "vllm_eval_uncapped full-external", "cap_tokens": args.cap_tokens, "max_model_len": max_model_len,
            }
            (out / f"{sname}_{arm.tag}.summary.json").write_text(json.dumps(summary, indent=1))
            print(f"[ref] {arm.tag} {sname}: {n_pass}/{n} = {summary['acc_pct']}% (trunc {n_trunc}, mean {summary['mean_tokens']} tok)", flush=True)


if __name__ == "__main__":
    main()
