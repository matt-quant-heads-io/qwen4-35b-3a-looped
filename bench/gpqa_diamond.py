#!/usr/bin/env python3
"""GPQA Diamond (198 questions) for one engine topology and one or more adapter arms.

Data: `/dev/shm/data/public_benchmarks/gpqa_diamond.jsonl`, staged from the ungated mirror
`hendrydong/gpqa_diamond_mc` (the original `Idavidrein/gpqa` is gated for this token). The mirror
fixes one option order per question and appends the instruction to answer as \\boxed{A..D}; the prompt
is used verbatim. Scoring: exact match of the last \\boxed{X} (fallback: last "answer is X" / final
standalone letter) against the key.

    /opt/vllm/bin/python bench/gpqa_diamond.py --arms "stock|stock|1|none" --out results/bench
    /opt/vllm/bin/python bench/gpqa_diamond.py --arms "loop_t2|looped|2|<ckpt>" --out results/bench

Writes `<out>/gpqa_diamond_<tag>.jsonl` (per question) and `<out>/gpqa_diamond_<tag>.summary.json`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_MODEL,
    activate_arm,
    build_engine,
    chat_prompt,
    generate,
    parse_arms,
    read_jsonl,
    split_think,
    write_jsonl,
)

BOXED_RE = re.compile(r"\\boxed\s*\{\s*\(?([A-Da-d])\)?\s*\}")
ANSWER_RE = re.compile(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?\**([A-D])\**\)?", re.IGNORECASE)
TRAIL_RE = re.compile(r"(?:^|[\s(\[*])([A-D])(?:[)\].*]|$)")


def extract_choice(answer_text: str) -> str:
    m = BOXED_RE.findall(answer_text)
    if m:
        return m[-1].upper()
    m = ANSWER_RE.findall(answer_text)
    if m:
        return m[-1].upper()
    tail = answer_text.strip()[-200:]
    m = TRAIL_RE.findall(tail)
    if m:
        return m[-1].upper()
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default="/dev/shm/data/public_benchmarks/gpqa_diamond.jsonl")
    ap.add_argument("--arms", nargs="+", required=True, help="tag|mode|passes|ckpt (one topology per run)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--effort", default="xhigh", choices=["low", "high", "xhigh"])
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--max-model-len", type=int, default=40960)
    ap.add_argument("--max-num-seqs", type=int, default=24)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    arms = parse_arms(args.arms)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(Path(args.data))
    if args.limit > 0:
        items = items[: args.limit]
    thinking = not args.no_thinking
    todo = [a for a in arms if not (out / f"gpqa_diamond_{a.tag}.summary.json").exists()]
    if not todo:
        print("[gpqa] all arms already scored", flush=True)
        return

    llm, tok = build_engine(args.model, arms, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs, gpu_mem=args.gpu_mem)
    prompt_objs, plens = [], []
    for it in items:
        p, n = chat_prompt(tok, [{"role": "user", "content": it["question"]}], thinking=thinking, effort=args.effort)
        prompt_objs.append(p)
        plens.append(n)

    for arm in todo:
        activate_arm(llm, arm, thinking=thinking)
        rows = generate(llm, tok, prompt_objs, plens, thinking=thinking, max_tokens=args.max_tokens, max_model_len=args.max_model_len, seed_base=args.seed)
        recs, n_ok, n_trunc, by_dom = [], 0, 0, Counter()
        dom_ok: Counter = Counter()
        for it, r in zip(items, rows):
            reasoning, answer = split_think(r["text"])
            pred = extract_choice(answer if answer else r["text"])
            ok = pred == it["answer"]
            n_ok += int(ok)
            n_trunc += int(r["finish"] == "length")
            by_dom[it["domain"]] += 1
            dom_ok[it["domain"]] += int(ok)
            recs.append({
                "id": it["id"], "domain": it["domain"], "gold": it["answer"], "pred": pred, "correct": ok,
                "tokens": r["tokens"], "finish": r["finish"], "think_chars": len(reasoning), "answer": answer[-600:],
                # full completion + the exact question shown, so an LLM answer-reader (bench/llm_answer_grade.py)
                # can re-read the final answer without regenerating
                "raw": r["text"], "question": it["question"],
            })
        write_jsonl(out / f"gpqa_diamond_{arm.tag}.jsonl", recs)
        summary = {
            "suite": "gpqa_diamond", "arm": arm.tag, "mode": arm.mode, "passes": arm.passes, "ckpt": arm.ckpt,
            "cd_omega": arm.cd_omega if thinking else 0.0, "cd_ref": arm.cd_ref if arm.loopcd else None,
            "ple": arm.ple, "qsa_budget": arm.qsa_budget_for(args.max_model_len), "base": arm.base, "kv_cache_dtype": arm.kv, "model_dir": arm.model_dir,
            "n": len(items), "correct": n_ok, "acc_pct": round(100.0 * n_ok / max(1, len(items)), 2),
            "by_domain": {d: {"n": by_dom[d], "correct": dom_ok[d], "acc_pct": round(100.0 * dom_ok[d] / by_dom[d], 2)} for d in sorted(by_dom)},
            "mean_tokens": round(sum(r["tokens"] for r in rows) / max(1, len(rows)), 1),
            "length_truncated": n_trunc,
            "thinking": thinking, "effort": args.effort if thinking else None, "max_tokens": args.max_tokens, "max_model_len": args.max_model_len,
            "data_source": items[0].get("source", ""),
        }
        (out / f"gpqa_diamond_{arm.tag}.summary.json").write_text(json.dumps(summary, indent=1))
        print(f"[gpqa] {arm.tag}: {n_ok}/{len(items)} = {summary['acc_pct']}% (trunc {n_trunc}, mean {summary['mean_tokens']} tok)", flush=True)


if __name__ == "__main__":
    main()
