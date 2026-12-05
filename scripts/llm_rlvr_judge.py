#!/usr/bin/env python3
"""Qwen3.8-Max (0902) as the RLVR reward judge (train_v3_rlvr.py --judge llm).

Every graded sample of the rollout phase (the stock T=1 probe and every group rollout) is judged by the LLM judge:
the judge sees the task, the grading key the execution verifier uses (unit tests / regression test /
reference integer / expected tool calls) and the candidate's final answer, and returns PASS or FAIL as a
JSON object.  The reward uses the judge's verdict.  The execution verdict is computed anyway and logged
next to it (judge_grades.jsonl), so the agreement between the two graders is measured, never assumed.

Rules that stay programmatic (format failures, identical to verify_rlvr_item): a thinking rollout whose
<think> block never closed, and an empty final answer, are FAIL without an API call.  If a judge call fails
after the client's retries, the execution verdict is used and the sample is flagged (`source: exec_fallback`);
the count is reported in judge_summary.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from openrouter_client import OpenRouterClient, OpenRouterResult, result_summary, stable_seed

JUDGE_SYSTEM = (
    "You are a strict, impartial grader inside an automated reinforcement-learning pipeline. You are shown a "
    "task, the grading key that an automatic verifier uses, and ONE candidate response. Decide whether the "
    "candidate's final answer fully solves the task according to the key. Be rigorous: trace the code against "
    "every test, check the arithmetic, compare JSON exactly. Give no credit for partially correct, incomplete, "
    "or differently formatted answers that the key would reject. Ignore the candidate's style and verbosity. "
    'Reply with a JSON object only: {"verdict": "PASS" or "FAIL", "reason": "<one or two sentences>"}.'
)

MAX_BODY_CHARS = 16000
MAX_KEY_CHARS = 12000
VERDICT_RE = re.compile(r"\b(PASS|FAIL)\b", re.IGNORECASE)


def _clip(s: str, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n] + f"\n... [truncated {len(s) - n} characters]"


def grading_key(problem: dict) -> str:
    """The exact criterion the execution verifier applies, rendered for the judge."""
    h = str(problem.get("harness") or "code")
    if h == "math_boxed":
        return (
            f"Harness math_boxed: the response must state the final answer as the integer {problem['answer']} inside "
            "\\boxed{...} (the verifier reads the LAST \\boxed{} integer; anything else is FAIL)."
        )
    if h == "invoice_tools":
        return (
            "Harness invoice_tools: the response must contain a ```json ... ``` block holding EXACTLY this array of "
            "actions, in this order, with identical `action` names and identical `params` keys and values:\n"
            + _clip(json.dumps(problem.get("expected_calls"), ensure_ascii=False, indent=1), MAX_KEY_CHARS)
        )
    if h == "bugfix":
        return (
            "Harness bugfix: the candidate's Python code (its longest ```python``` block) is written to a file, "
            "followed by this regression test code; the script must run without any failing assertion:\n```python\n"
            + _clip(problem.get("test_code", ""), MAX_KEY_CHARS)
            + "\n```"
        )
    if h == "leetcode":
        return (
            "Harness leetcode: this prefix is placed before the candidate's code (longest ```python``` block), then "
            f"the test code below, then `check({problem.get('entry_point')})` is called; it must run without errors:\n"
            "```python\n# prefix\n" + _clip(problem.get("prefix_code", ""), MAX_KEY_CHARS // 2)
            + "\n\n# tests\n" + _clip(problem.get("test_code", ""), MAX_KEY_CHARS) + "\n```"
        )
    if h == "mbpp":
        return (
            "Harness mbpp: this setup code is placed before the candidate's code (longest ```python``` block), then "
            "these asserts; the script must run without errors:\n```python\n# setup\n"
            + _clip(problem.get("prefix_code", ""), MAX_KEY_CHARS // 2)
            + "\n\n# tests\n" + _clip(problem.get("test_code", ""), MAX_KEY_CHARS) + "\n```"
        )
    # kodcode (default code harness)
    return (
        "Harness kodcode: the candidate's code (longest ```python``` block) is saved as solution.py and this test "
        "module is imported next to it; every test_* function must pass:\n```python\n"
        + _clip(problem.get("test_code", ""), MAX_KEY_CHARS)
        + "\n```"
    )


def judge_messages(problem: dict, body: str) -> List[dict]:
    user = (
        "## Task given to the candidate\n"
        + _clip(str(problem.get("prompt") or ""), MAX_BODY_CHARS)
        + "\n\n## Grading key\n"
        + grading_key(problem)
        + "\n\n## Candidate response (final answer section only)\n"
        + _clip(body, MAX_BODY_CHARS)
        + '\n\nReturn only the JSON object {"verdict": "PASS" | "FAIL", "reason": "..."}.'
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(content: str) -> Tuple[Optional[bool], str]:
    """(True/False, reason) from the judge's JSON; (None, reason) when no verdict can be read."""
    txt = (content or "").strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            v = str(obj.get("verdict", "")).strip().upper()
            if v in ("PASS", "FAIL"):
                return v == "PASS", str(obj.get("reason", ""))[:300]
        except Exception:
            pass
    hits = VERDICT_RE.findall(txt)
    if hits:
        return hits[-1].upper() == "PASS", "regex_fallback"
    return None, "unparsed_judge_output"


def split_body(txt: str, thinking: bool) -> Tuple[Optional[str], str]:
    """(body, precheck_reason): body is None when the sample fails a format rule without a judge call."""
    if thinking and "</think>" not in txt:
        return None, "unclosed_think"
    body = txt.rpartition("</think>")[2] if "</think>" in txt else txt
    if not body.strip():
        return None, "empty_answer"
    return body, ""


class LlmRlvrJudge:
    def __init__(self, client: OpenRouterClient, out_dir: Path, *, workers: int = 48, max_tokens: int = 8192) -> None:
        self.client = client
        self.workers = max(1, int(workers))
        self.max_tokens = int(max_tokens)
        self.out_dir = Path(out_dir)
        self._lock = threading.Lock()
        self._log = (self.out_dir / "judge_grades.jsonl").open("a")
        self.stats: Dict[str, Any] = {
            "graded": 0, "api_calls": 0, "precheck_fail": 0, "exec_fallback": 0, "unparsed": 0,
            "agree": 0, "judge_pass_exec_fail": 0, "judge_fail_exec_pass": 0, "by_tag": {},
        }

    def judge_many(self, jobs: Sequence[Tuple[Any, dict, str, bool, Tuple[bool, str]]], tag: str) -> Dict[Any, dict]:
        """jobs: (key, problem, full_text, thinking, (exec_ok, exec_reason)) -> {key: verdict_record}."""
        out: Dict[Any, dict] = {}
        api_jobs: List[Tuple[Any, dict, str, bool, Tuple[bool, str], str]] = []
        for key, prob, txt, thinking, ex in jobs:
            body, why = split_body(txt, thinking)
            if body is None:
                out[key] = self._record(tag, key, prob, ok=False, reason=why, source="precheck", ex=ex, res=None)
                continue
            api_jobs.append((key, prob, txt, thinking, ex, body))
        if api_jobs:
            results: List[Optional[OpenRouterResult]] = [None] * len(api_jobs)

            def _run(i: int) -> None:
                key, prob, txt, thinking, ex, body = api_jobs[i]
                seed = stable_seed("rlvr_judge", tag, str(key), hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16])
                results[i] = self.client.complete(
                    judge_messages(prob, body),
                    max_tokens=self.max_tokens,
                    seed=seed,
                    response_format={"type": "json_object"},
                    tag=f"{tag}::{key}",
                )

            with ThreadPoolExecutor(max_workers=self.workers) as ex_pool:
                list(ex_pool.map(_run, range(len(api_jobs))))
            for (key, prob, txt, thinking, ex, body), res in zip(api_jobs, results):
                assert res is not None
                if not res.ok or not res.provider_ok:
                    out[key] = self._record(tag, key, prob, ok=ex[0], reason=f"exec_fallback:{(res.error or 'provider_mismatch')[:80]}", source="exec_fallback", ex=ex, res=res)
                    continue
                verdict, reason = parse_verdict(res.content)
                if verdict is None:
                    out[key] = self._record(tag, key, prob, ok=ex[0], reason=f"exec_fallback:{reason}", source="exec_fallback", ex=ex, res=res, unparsed=True)
                    continue
                out[key] = self._record(tag, key, prob, ok=verdict, reason=reason, source="llm", ex=ex, res=res)
        return out

    def _record(self, tag: str, key: Any, prob: dict, *, ok: bool, reason: str, source: str, ex: Tuple[bool, str], res: Optional[OpenRouterResult], unparsed: bool = False) -> dict:
        rec = {
            "tag": tag, "key": key if isinstance(key, (int, str)) else str(key), "id": prob.get("id"), "harness": prob.get("harness", "code"),
            "ok": bool(ok), "reason": reason, "source": source, "exec_ok": bool(ex[0]), "exec_reason": str(ex[1])[:160],
            "agree": bool(ok) == bool(ex[0]), "judge": result_summary(res) if res is not None else None,
            "judge_reasoning": (res.reasoning if res is not None else ""), "judge_content": (res.content if res is not None else ""), "ts": time.time(),
        }
        with self._lock:
            st = self.stats
            st["graded"] += 1
            if source == "precheck":
                st["precheck_fail"] += 1
            if source == "exec_fallback":
                st["exec_fallback"] += 1
            if unparsed:
                st["unparsed"] += 1
            if res is not None:
                st["api_calls"] += 1
            if rec["agree"]:
                st["agree"] += 1
            elif ok:
                st["judge_pass_exec_fail"] += 1
            else:
                st["judge_fail_exec_pass"] += 1
            bt = st["by_tag"].setdefault(tag, {"graded": 0, "agree": 0, "judge_pass": 0, "exec_pass": 0})
            bt["graded"] += 1
            bt["agree"] += int(rec["agree"])
            bt["judge_pass"] += int(bool(ok))
            bt["exec_pass"] += int(bool(ex[0]))
            self._log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._log.flush()
        return rec

    def summary(self) -> dict:
        with self._lock:
            s = json.loads(json.dumps(self.stats))
        s["agreement_rate"] = round(s["agree"] / s["graded"], 4) if s["graded"] else None
        s["client"] = self.client.stats()
        s["model"], s["provider"], s["effort"] = self.client.model, self.client.provider, self.client.effort
        return s

    def close(self) -> None:
        (self.out_dir / "judge_summary.json").write_text(json.dumps(self.summary(), indent=1) + "\n")
        self._log.close()
