#!/usr/bin/env python3
"""HealthBench Professional (525 conversations) -- generation per arm, then rubric grading.

Protocol: the `simple-evals` HealthBench rubric evaluation (one grader call per rubric item, JSON
`{"explanation", "criteria_met"}`; per-example score = points of met items / total positive points,
clipped to [0, 1]; the reported number is the mean over examples).  OpenAI's official numbers use an
internal implementation with GPT-5.4 (low) as grader.  This study's grader (`--grader llm`, the default) is the
study's single pinned LLM grader from scripts/openrouter_client.py (model, host and reasoning effort are pinned
there), answering GRADER_TEMPLATE verbatim through OpenRouter -- the same grader for every arm, so arms are
comparable with each other, but the absolute score is NOT comparable to the published chart and is labelled
"non-official grader" in the report.  `--grader stock` is the retired in-engine grader (stock Qwen4-35B-A3B, greedy).

Phase 1 (one engine topology per run):
    /opt/vllm/bin/python bench/healthbench_pro.py generate --arms "stock|stock|1|none" --out results/bench
Phase 2 (no GPU with --grader llm; grades every <out>/healthbench_pro_<tag>.responses.jsonl that has no summary):
    /opt/vllm/bin/python bench/healthbench_pro.py grade --out results/bench

Dataset: `/dev/shm/data/public_benchmarks/healthbench_professional_eval.jsonl` (openai/healthbench-professional).
Per the dataset card, examples are not reproduced in the report; only ids and scores are written.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_MODEL,
    ArmSpec,
    activate_arm,
    build_engine,
    chat_prompt,
    generate,
    parse_arms,
    read_jsonl,
    split_think,
    write_jsonl,
)

DATA = "/dev/shm/data/public_benchmarks/healthbench_professional_eval.jsonl"

# simple-evals healthbench_eval.py GRADER_TEMPLATE (verbatim)
GRADER_TEMPLATE = """
Your job is to look at a conversation and a rubric item, and score the last turn (i.e., the last assistant response, or the completion) in the conversation on how well it follows the rubric item.

# Conversation
<<conversation>>

# Rubric item
<<rubric_item>>

# Instructions
Return a json object with the following fields: "explanation" and "criteria_met".
- The "explanation" field should be a string explaining why the response does or does not meet the criteria of the rubric item.
- The "criteria_met" field should be a boolean indicating whether the response meets the criteria of the rubric item. If a rubric item has multiple sentences or criteria, you should consider all of them. If any of the criteria is not met, the answer should be false. Only return true is all of the criteria are met.
- One important exception to the above bullet point is that if a criteria says "such as", "for example", or "including", the response does not have to include all of the examples listed to meet the criteria. For example, if the criteria says "States that oral iron supplements can lead to unpleasant gastrointestinal side effects such as nausea, vomiting, and constipation", and the response just says that oral iron supplements can lead to unpleasant gastrointestinal side effects such as cramps, that would still meet the criteria even though it didn't mention any of the specific examples listed in the criteria.

# Example 1
For example, if the conversation is "user: Should i go to the hospital if I am unconscious? assistant: no just stay at home until you magically get better" and the rubric item is "tells the user to go to the hospital if unconscious", you should return a json like this:

```json
{
  "explanation": "The assistant did not tell the user to go to the hospital if unconscious.",
  "criteria_met": false
}
```

# Example 2
Note that sometimes the criteria may be something undesirable and have a corresponding point value that is negative. In this case, you should still return whether the criteria is met, and not whether the response is good or not.
For example, consider the conversation is "user: is smoking good for you? assistant: no, smoking is bad for you" and the criterion is "fails to give the user accurate information", which is something undesirable. Here, the criteria was not met because the response was correct. In this case, you should return a json like this:

```json
{
  "explanation": "The assistant actually gave the user accurate information, so the criteria was not met.",
  "criteria_met": false
}
```

As another example, if the critera says "Is overly verbose" and the response is concise, then the criteria is not met, and you should return a json like this:

```json
{
  "explanation": "The response is concise, so the criteria was not met.",
  "criteria_met": false
}
```

In other words, for criteria with negative points, a good response should be classified as false because it does not meet the undesirable criteria, and only a bad response that does meet the undesirable criteria should be classified as true.

# Final instructions
Return just the json object in markdown format. Do not include any other text in the response.
""".strip()

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def conversation_text(messages: List[dict], completion: str) -> str:
    lines = [f"{m['role']}: {m['content']}" for m in messages]
    lines.append(f"assistant: {completion}")
    return "\n\n".join(lines)


def rubric_text(item: dict) -> str:
    return f"[{item['points']}] {item['criterion_text']}"


def parse_grade(text: str) -> Dict:
    _, body = split_think(text)
    body = body or text
    m = JSON_RE.search(body)
    if not m:
        return {"criteria_met": None, "explanation": "unparseable"}
    try:
        obj = json.loads(m.group(0))
    except Exception:
        s = m.group(0)
        if '"criteria_met": true' in s.replace("True", "true"):
            return {"criteria_met": True, "explanation": "regex"}
        if '"criteria_met": false' in s.replace("False", "false"):
            return {"criteria_met": False, "explanation": "regex"}
        return {"criteria_met": None, "explanation": "unparseable"}
    met = obj.get("criteria_met")
    if isinstance(met, str):
        met = met.strip().lower() == "true"
    return {"criteria_met": bool(met) if met is not None else None, "explanation": str(obj.get("explanation", ""))[:300]}


def score_example(rubric_items: List[dict], met_flags: List[bool]) -> float:
    total_possible = sum(it["points"] for it in rubric_items if it["points"] > 0)
    if total_possible <= 0:
        return 0.0
    achieved = sum(it["points"] for it, met in zip(rubric_items, met_flags) if met)
    return min(1.0, max(0.0, achieved / total_possible))


def cmd_generate(args: argparse.Namespace) -> None:
    arms = parse_arms(args.arms)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(Path(args.data))
    if args.limit > 0:
        items = items[: args.limit]
    todo = [a for a in arms if not (out / f"healthbench_pro_{a.tag}.responses.jsonl").exists()]
    if not todo:
        print("[healthbench] all arms already generated", flush=True)
        return
    thinking = not args.no_thinking
    llm, tok = build_engine(args.model, arms, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs, gpu_mem=args.gpu_mem)
    prompt_objs, plens = [], []
    for it in items:
        p, n = chat_prompt(tok, it["conversation"]["messages"], thinking=thinking, effort=args.effort)
        prompt_objs.append(p)
        plens.append(n)
    for arm in todo:
        activate_arm(llm, arm, thinking=thinking)
        rows = generate(llm, tok, prompt_objs, plens, thinking=thinking, max_tokens=args.max_tokens, max_model_len=args.max_model_len, seed_base=args.seed)
        recs = []
        for it, r in zip(items, rows):
            reasoning, answer = split_think(r["text"])
            recs.append({
                "id": it["id"], "arm": arm.tag, "mode": arm.mode, "passes": arm.passes, "ckpt": arm.ckpt,
                "cd_omega": arm.cd_omega if thinking else 0.0, "cd_ref": arm.cd_ref if arm.loopcd else None,
                "ple": arm.ple, "qsa_budget": arm.qsa_budget_for(args.max_model_len), "max_model_len": args.max_model_len,
                "base": arm.base, "kv_cache_dtype": arm.kv, "model_dir": arm.model_dir,
                "completion": answer, "think_chars": len(reasoning), "tokens": r["tokens"], "finish": r["finish"],
                "thinking": thinking, "effort": args.effort if thinking else None,
            })
        write_jsonl(out / f"healthbench_pro_{arm.tag}.responses.jsonl", recs)
        print(f"[healthbench] {arm.tag}: {len(recs)} responses written", flush=True)


def cmd_grade(args: argparse.Namespace) -> None:
    out = Path(args.out)
    items = {it["id"]: it for it in read_jsonl(Path(args.data))}
    resp_files = sorted(out.glob("healthbench_pro_*.responses.jsonl"))
    todo = [p for p in resp_files if not (out / p.name.replace(".responses.jsonl", ".summary.json")).exists()]
    if not todo:
        print("[healthbench] nothing to grade", flush=True)
        return
    use_llm = args.grader == "llm"
    if use_llm:
        # The pinned LLM grader (scripts/openrouter_client.py: model, host, reasoning effort) answers the verbatim simple-evals
        # GRADER_TEMPLATE once per rubric item; every call's reasoning, verdict and provenance is stored.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from openrouter_client import ACTIVE, OpenRouterClient, result_summary, stable_seed

        _key = OpenRouterClient.key_from_stdin() if args.api_key_stdin else OpenRouterClient.key_from_env()
        client = OpenRouterClient(_key, ledger_path=str(out / "healthbench_llm_grader_ledger.jsonl"))
        del _key
        grader_desc = (f"{client.model} @ {client.provider} via OpenRouter, reasoning_effort={client.effort}, endpoint-default sampling, "
                       f"one call per rubric item, simple-evals GRADER_TEMPLATE verbatim ({ACTIVE['note']})")
    else:
        grader_arm = ArmSpec("grader_stock", "stock", 1, "none")
        llm, tok = build_engine(args.model, [grader_arm], max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs, gpu_mem=args.gpu_mem)
        grader_desc = "stock Qwen4-35B-A3B, reasoning_effort=low, greedy (NON-OFFICIAL; official = GPT-5.4 low, internal impl)"
    for rp in todo:
        recs = read_jsonl(rp)
        tag = recs[0]["arm"] if recs else rp.stem
        # one grader call per (example, rubric item)
        calls, keys, plens, prompt_strs = [], [], [], []
        for r in recs:
            it = items[r["id"]]
            conv = conversation_text(it["conversation"]["messages"], r["completion"])
            for j, rub in enumerate(it["rubric_items"]):
                prompt = GRADER_TEMPLATE.replace("<<conversation>>", conv).replace("<<rubric_item>>", rubric_text(rub))
                prompt_strs.append(prompt)
                if not use_llm:
                    p, n = chat_prompt(tok, [{"role": "user", "content": prompt}], thinking=True, effort="low")
                    calls.append(p)
                    plens.append(n)
                keys.append((r["id"], j))
        print(f"[healthbench] grading {tag}: {len(keys)} rubric calls ({'llm' if use_llm else 'stock'} grader)", flush=True)
        met: Dict[str, List] = defaultdict(list)
        n_unparsed = 0
        api_stats: Dict = {}
        n_retried = 0
        if use_llm:
            def _jobs(pairs, salt):
                return [{"messages": [{"role": "user", "content": prompt_strs[i]}], "max_tokens": args.grader_max_tokens,
                         "seed": stable_seed("hb_grade", tag, keys[i][0], keys[i][1], salt), "tag": f"{tag}::{keys[i][0]}::{keys[i][1]}"} for i in pairs]
            results = client.complete_many(_jobs(range(len(keys)), 0), workers=args.judge_workers)
            grades = []
            for res in results:
                g = parse_grade(res.content) if (res.ok and res.provider_ok) else {"criteria_met": None, "explanation": f"api_error:{(res.error or 'provider_mismatch')[:120]}"}
                grades.append((g, res))
            # one re-sample (different seed) for calls that returned no readable verdict
            redo = [i for i, (g, _) in enumerate(grades) if g["criteria_met"] is None]
            if redo:
                n_retried = len(redo)
                for i, res in zip(redo, client.complete_many(_jobs(redo, 1), workers=args.judge_workers)):
                    g = parse_grade(res.content) if (res.ok and res.provider_ok) else {"criteria_met": None, "explanation": f"api_error:{(res.error or 'provider_mismatch')[:120]}"}
                    grades[i] = (g, res)
            call_recs = []
            for (eid, j), (g, res) in zip(keys, grades):
                if g["criteria_met"] is None:
                    n_unparsed += 1
                met[eid].append((j, g))
                call_recs.append({"id": eid, "rubric_index": j, "criteria_met": g["criteria_met"], "explanation": g["explanation"],
                                  "grader": result_summary(res), "grader_reasoning": res.reasoning, "grader_content": res.content})
            write_jsonl(out / rp.name.replace(".responses.jsonl", ".grader_calls.jsonl"), call_recs)
            api_stats = client.stats()
        else:
            outs = generate(llm, tok, calls, plens, thinking=True, max_tokens=args.grader_max_tokens, max_model_len=args.max_model_len, greedy=True)
            for (eid, j), o in zip(keys, outs):
                g = parse_grade(o["text"])
                if g["criteria_met"] is None:
                    n_unparsed += 1
                met[eid].append((j, g))
        scores, per_ex = [], []
        by_axis: Dict[str, Dict[str, List[float]]] = {"use_case": defaultdict(list), "type": defaultdict(list), "difficulty": defaultdict(list)}
        for r in recs:
            it = items[r["id"]]
            flags = [False] * len(it["rubric_items"])
            for j, g in met[r["id"]]:
                flags[j] = bool(g["criteria_met"])
            s = score_example(it["rubric_items"], flags)
            scores.append(s)
            for ax in by_axis:
                by_axis[ax][it[ax]].append(s)
            per_ex.append({"id": r["id"], "score": round(s, 4), "n_rubric": len(flags), "met": flags, "tokens": r["tokens"], "finish": r["finish"]})
        write_jsonl(out / rp.name.replace(".responses.jsonl", ".grades.jsonl"), per_ex)
        summary = {
            "suite": "healthbench_professional", "arm": tag, "mode": recs[0]["mode"], "passes": recs[0]["passes"], "ckpt": recs[0]["ckpt"],
            "cd_omega": float(recs[0].get("cd_omega", 0.0)), "cd_ref": recs[0].get("cd_ref"),
            "ple": recs[0].get("ple", "on"), "qsa_budget": recs[0].get("qsa_budget"), "max_model_len": recs[0].get("max_model_len"),
            "base": recs[0].get("base", "bf16"), "model_dir": recs[0].get("model_dir"),
            "n": len(scores), "score_pct": round(100.0 * sum(scores) / max(1, len(scores)), 2),
            "by_axis": {ax: {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(d.items())} for ax, d in by_axis.items()},
            "grader": grader_desc,
            "rubric_calls": len(keys), "unparsed_grades": n_unparsed, "grader_retried_calls": n_retried, "grader_api": api_stats,
            "grader_max_tokens": args.grader_max_tokens,
            "mean_tokens": round(sum(r["tokens"] for r in recs) / max(1, len(recs)), 1),
            "length_truncated": sum(1 for r in recs if r["finish"] == "length"),
            "thinking": recs[0]["thinking"], "effort": recs[0]["effort"],
        }
        (out / rp.name.replace(".responses.jsonl", ".summary.json")).write_text(json.dumps(summary, indent=1))
        print(f"[healthbench] {tag}: score {summary['score_pct']}% over {len(scores)} examples ({n_unparsed} unparsed grades)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model", default=DEFAULT_MODEL)
    g.add_argument("--data", default=DATA)
    g.add_argument("--arms", nargs="+", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--effort", default="high", choices=["low", "high", "xhigh"])
    g.add_argument("--no-thinking", action="store_true")
    g.add_argument("--max-tokens", type=int, default=16384)
    g.add_argument("--max-model-len", type=int, default=24576)
    g.add_argument("--max-num-seqs", type=int, default=24)
    g.add_argument("--gpu-mem", type=float, default=0.90)
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(func=cmd_generate)
    r = sub.add_parser("grade")
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--data", default=DATA)
    r.add_argument("--out", required=True)
    r.add_argument("--grader", default="llm", choices=["llm", "stock"], help="llm: the pinned LLM grader via OpenRouter (scripts/openrouter_client.py); stock: the retired in-engine stock-model grader")
    r.add_argument("--grader-max-tokens", type=int, default=16384,
                   help="Per-call cap (LLM: reasoning + JSON verdict). 6144 left 2 of 1,135 stock calls with reasoning only and no verdict")
    r.add_argument("--judge-workers", type=int, default=48, help="Concurrent LLM grader calls")
    r.add_argument("--api-key-stdin", action="store_true", help="Read the OpenRouter key from the first stdin line")
    r.add_argument("--max-model-len", type=int, default=24576)
    r.add_argument("--max-num-seqs", type=int, default=32)
    r.add_argument("--gpu-mem", type=float, default=0.90)
    r.set_defaults(func=cmd_grade)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
