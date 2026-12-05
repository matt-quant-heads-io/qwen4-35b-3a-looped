#!/usr/bin/env python3
"""LLM final-answer extraction for the answer-matched suites (GPQA Diamond, MMLU-Pro, AIME) by the study's pinned grader.

These suites are scored by matching the model's final answer against the gold key. The programmatic scorer
reads the answer with regular expressions (\\boxed{}, "answer is", trailing letter / integer); this pass asks
the study's single LLM grader (scripts/openrouter_client.py pins model, host and reasoning effort) to EXTRACT the final answer the response commits to (never to solve
the problem), compares it with the gold key, and stores both verdicts side by side so the agreement between
the two readers is measured. The LLM-read accuracy is the reported number; the regex accuracy is kept next
to it. A thinking completion whose <think> block never closed has no final answer (as in the regex scorer).

  printf '%s\\n' "$OPENROUTER_API_KEY" | /opt/vllm/bin/python bench/llm_answer_grade.py --api-key-stdin \\
      --kind gpqa --rows /dev/shm/bench/stock/gpqa_diamond/gpqa_diamond_stock.jsonl
  ... --kind mmlu_pro --rows <ref_out>/mmlu_pro_500_<tag>.jsonl --cache-dir <ref_out>/_cache
  ... --kind aime --rows <ref_out>/aime_2024_official_<tag>.jsonl --cache-dir <ref_out>/_cache
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))
from common import VENDOR, write_jsonl  # noqa: E402
from openrouter_client import OpenRouterClient, result_summary, stable_seed  # noqa: E402

EXTRACT_SYSTEM = (
    "You are an answer-extraction assistant for an exam grader. You are shown the final section of a model's "
    "response to a question. Your ONLY job is to read off the final answer the response commits to. Do NOT solve "
    "the question, do NOT judge whether the answer is right, and do NOT infer an answer the response never states. "
    "If the response gives several different final answers or none, report null. Reply with a JSON object only."
)


def extraction_prompt(kind: str, question: str, body: str) -> str:
    if kind in ("gpqa", "mmlu_pro"):
        letters = "A, B, C or D" if kind == "gpqa" else "A through J"
        want = f'the single option letter ({letters}) the response finally chooses, as an upper-case letter'
    else:
        want = "the final integer answer the response commits to (AIME answers are integers from 0 to 999)"
    return (
        f"## Question (context only; do not solve it)\n{question}\n\n"
        f"## Final section of the response\n{body}\n\n"
        f'## Task\nReport {want}. Output exactly: {{"final_answer": "<value or null>", "evidence": "<the phrase you read it from>"}}'
    )


def normalise(kind: str, v) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.lower() in ("null", "none", ""):
        return None
    if kind in ("gpqa", "mmlu_pro"):
        m = re.search(r"[A-Ja-j]", s)
        return m.group(0).upper() if m else None
    m = re.search(r"-?\d+", s.replace(",", ""))
    return (m.group(0).lstrip("0") or "0") if m else None


def body_of(raw: str, thinking: bool) -> Optional[str]:
    if thinking and "</think>" not in raw:
        return None
    return raw.rpartition("</think>")[2] if "</think>" in raw else raw


def load_suite_items(kind: str, suite: str, cache_dir: Path, cap_tokens: int) -> List[dict]:
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    from scripts.vllm_eval_grid import build_prompt_for
    from scripts.vllm_eval_uncapped import load_suites_for_mode

    suites = load_suites_for_mode("full-external", cache_dir, cap_tokens=cap_tokens, aime_trials=1)
    items = suites[suite]["items"]
    return [{"question": build_prompt_for(suite, it), "gold": str(it["answer"]).strip()} for it in items]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=["gpqa", "mmlu_pro", "aime"])
    ap.add_argument("--rows", required=True, help="per-item rows written by bench/gpqa_diamond.py or bench/ref_suites.py")
    ap.add_argument("--cache-dir", default="", help="ref_suites <out>/_cache (mmlu_pro / aime: to recover the gold answers and questions)")
    ap.add_argument("--cap-tokens", type=int, default=65536, help="the ref_suites --cap-tokens the rows were produced with")
    ap.add_argument("--suite", default="", help="suite name for mmlu_pro / aime rows (default: from the file name)")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--tail-chars", type=int, default=6000, help="only the last N characters of the final section are shown to the extractor")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-thinking", action="store_true", help="the rows were generated without thinking (no <think> block expected)")
    ap.add_argument("--api-key-stdin", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-grade even if the summary exists")
    args = ap.parse_args()

    rows_path = Path(args.rows)
    out_rows = rows_path.with_name(rows_path.stem + ".llm_grades.jsonl")
    out_sum = rows_path.with_name(rows_path.stem + ".llm_summary.json")
    if out_sum.exists() and not args.force:
        print(f"[llm-grade] {out_sum} exists; skipping", flush=True)
        return
    rows = [json.loads(l) for l in rows_path.read_text().split("\n") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    key = OpenRouterClient.key_from_stdin() if args.api_key_stdin else OpenRouterClient.key_from_env()
    client = OpenRouterClient(key, ledger_path=str(rows_path.with_name(rows_path.stem + ".llm_ledger.jsonl")))
    del key

    # (question, gold, body, programmatic verdict) per row
    recs: List[dict] = []
    if args.kind == "gpqa":
        for r in rows:
            raw = r.get("raw")
            if raw is not None:  # current bench/gpqa_diamond.py rows: the full completion
                body = body_of(raw, thinking=not args.no_thinking)
            else:  # older rows: only the last 600 chars after </think> were kept (empty when the tag never came)
                body = (r.get("answer") or "") or None
            recs.append({"id": r["id"], "question": r.get("question") or f"(GPQA Diamond item {r['id']}; question text not stored in this row file)",
                         "gold": str(r["gold"]).strip().upper(), "body": body if (body and body.strip()) else None,
                         "prog_correct": bool(r["correct"]), "prog_pred": r.get("pred")})
    else:
        suite = args.suite or re.sub(r"_[A-Za-z0-9.-]+$", "", rows_path.stem)  # <suite>_<tag>
        items = load_suite_items(args.kind, suite, Path(args.cache_dir), args.cap_tokens)
        for r in rows:
            it = items[int(r["i"])]
            raw = r.get("raw")
            if raw is None:
                raise SystemExit(f"{rows_path} rows have no stored completion (`raw`); regenerate the suite with the current bench/ref_suites.py")
            recs.append({"id": r["question_id"], "question": it["question"], "gold": it["gold"].upper() if args.kind == "mmlu_pro" else (it["gold"].lstrip("0") or "0"),
                         "body": body_of(raw, thinking=True), "prog_correct": bool(r["passed"]), "prog_pred": None})

    jobs, job_idx = [], []
    for i, rec in enumerate(recs):
        if rec["body"] is None:
            continue
        body = rec["body"][-args.tail_chars :]
        jobs.append({"messages": [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": extraction_prompt(args.kind, rec["question"], body)}],
                     "max_tokens": args.max_tokens, "seed": stable_seed("answer_extract", args.kind, rows_path.stem, rec["id"]), "tag": f"{rows_path.stem}::{rec['id']}",
                     "response_format": {"type": "json_object"}})
        job_idx.append(i)
    print(f"[llm-grade] {rows_path.name}: {len(recs)} rows, {len(jobs)} extraction calls ({len(recs) - len(jobs)} without a final section)", flush=True)
    results = client.complete_many(jobs, workers=args.workers)
    n_unparsed = 0
    for i, res in zip(job_idx, results):
        rec = recs[i]
        extracted, evidence = None, None
        if res.ok and res.provider_ok:
            m = re.search(r"\{.*\}", res.content or "", flags=re.DOTALL)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    extracted = normalise(args.kind, obj.get("final_answer"))
                    evidence = str(obj.get("evidence", ""))[:200]
                except Exception:
                    n_unparsed += 1
            else:
                n_unparsed += 1
        else:
            n_unparsed += 1
        rec["llm_extracted"] = extracted
        rec["llm_evidence"] = evidence
        rec["llm"] = result_summary(res)
        rec["llm_error"] = res.error
    for rec in recs:
        rec.setdefault("llm_extracted", None)
        rec["llm_correct"] = (rec["llm_extracted"] is not None) and (rec["llm_extracted"] == rec["gold"])
        rec["agree"] = rec["llm_correct"] == rec["prog_correct"]
        rec.pop("body", None)
        rec.pop("question", None)
    n = len(recs)
    summary = {
        "kind": args.kind, "rows": str(rows_path), "n": n,
        "llm_correct": sum(r["llm_correct"] for r in recs), "llm_acc_pct": round(100.0 * sum(r["llm_correct"] for r in recs) / max(1, n), 2),
        "prog_correct": sum(r["prog_correct"] for r in recs), "prog_acc_pct": round(100.0 * sum(r["prog_correct"] for r in recs) / max(1, n), 2),
        "agreement": sum(r["agree"] for r in recs), "no_final_section": sum(1 for r in recs if r.get("llm") is None),
        "llm_no_answer": sum(1 for r in recs if r.get("llm") is not None and r["llm_extracted"] is None), "unparsed_or_failed_calls": n_unparsed,
        "grader": {"model": client.model, "provider": client.provider, "effort": client.effort, "role": "final-answer extraction only; gold comparison is exact match"},
        "api": client.stats(), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_jsonl(out_rows, recs)
    out_sum.write_text(json.dumps(summary, indent=1) + "\n")
    client.close()
    print(f"[llm-grade] {rows_path.name}: llm {summary['llm_acc_pct']}% vs regex {summary['prog_acc_pct']}% (agree {summary['agreement']}/{n}; no answer {summary['llm_no_answer']}; cost ${summary['api']['cost_usd']})", flush=True)


if __name__ == "__main__":
    main()
