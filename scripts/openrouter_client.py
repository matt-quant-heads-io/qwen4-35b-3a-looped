#!/usr/bin/env python3
"""Shared OpenRouter client for the study's LLM grader (DeepSeek V4.1 Flash, 2026-10-17 snapshot).

Every LLM-judged artefact of the study (HealthBench rubric grades, GPQA / MMLU-Pro / AIME answer extraction) goes
through this module, so the model, the serving host and the reasoning effort are pinned in exactly one place and
every call is recorded. (The same module served the Qwen3.8-Max 0902 teacher / judge / grader of the earlier
segments; that pin was replaced on the author's instruction on 2026-12-05 -- results/PROTOCOL_adapter_study.md §7.)

Pinned settings (identical for every arm; never vary them between arms):
  model     ``deepseek/deepseek-v4.1-flash-1017`` (the dated snapshot; the undated id and ``deepseek-flash-latest``
            can move under a study)
  provider  ``Google`` (Vertex AI, global) with ``allow_fallbacks=false`` (OpenRouter never substitutes another host;
            a response whose ``provider`` field differs is reported with ``provider_ok=False``). DeepSeek's own
            endpoint is excluded by the account's "no paid-model training" guardrail, so a third-party host of the
            same snapshot is pinned; Google supports ``seed``, ``reasoning_effort`` and ``response_format`` and
            declares no quantisation to OpenRouter.
  effort    ``reasoning_effort="max"`` (this endpoint accepts low / medium / high / max / xhigh; "max" gave the highest
            mean reasoning-token count in the probe of 2026-12-05 and is the study's "highest level")
  sampling  no ``temperature`` / ``top_p`` / ``top_k`` is sent, so the endpoint's own defaults apply; a
            per-call ``seed`` is sent for best-effort reproducibility

Key handling: the key is read from ``OPENROUTER_API_KEY`` (exported only by ``. scripts/openrouter_env.sh``)
or from the first line of stdin (``OpenRouterClient.key_from_stdin()``, used under ``scripts/as_grader.sh`` so the
key never enters the sandbox's environment, argv or any child process that executes generated code).
The module never logs, stores or raises the key.

Transport: streaming SSE (``stream: true``) so that multi-minute max-effort generations are not cut by
idle-connection limits; the final chunk carries ``usage`` (with OpenRouter's ``cost``) and ``finish_reason``.
Retries: 429 / 5xx / transport errors are retried with exponential back-off; HTTP 402 (no credits) raises
``InsufficientCredits`` so a long job can pause, poll ``/credits`` and resume instead of failing.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import requests

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
JUDGE_MODEL = "deepseek/deepseek-v4.1-flash-1017"
JUDGE_PROVIDER = "Google"
JUDGE_EFFORT = "max"
JUDGE_LABEL = "DeepSeek V4.1 Flash (1017)"  # prose name of the pinned model (RESULTS.md, protocol)
JUDGE_SHORT = "DeepSeek V4.1 Flash"  # short form for the chart kicker / footer

# Grader profiles. The pinned study grader above is the primary one. The second profile exists because the author asked
# (2026-12-05 12:44 UTC: "Let's also run gpt 5.4 low reasoning as a grader too") for GPT-5.4 at low reasoning effort -- the
# judge model and effort behind the official HealthBench Professional numbers -- to grade everything the primary grader
# grades, as a second, separately reported grading. A grading process selects its profile with the environment variable
# STUDY_GRADER (default: the primary); scripts/study/grade_second_judge.sh runs the second profile into directories of its
# own, never over the primary's files. `note` is the parenthetical each HealthBench summary carries in its `grader` string.
GRADER_PROFILES = {
    "deepseek": {"model": JUDGE_MODEL, "provider": JUDGE_PROVIDER, "effort": JUDGE_EFFORT, "label": JUDGE_LABEL, "short": JUDGE_SHORT,
                 "note": "NON-OFFICIAL; official = GPT-5.4 low, internal impl"},
    "gpt54low": {"model": "openai/gpt-5.4", "provider": "OpenAI", "effort": "low", "label": "GPT-5.4 (low)", "short": "GPT-5.4 low",
                 "note": "second grader, profile gpt54low: the official judge model and effort over the public simple-evals "
                         "template, not OpenAI's internal implementation"},
}
ACTIVE_PROFILE = os.environ.get("STUDY_GRADER", "deepseek")
if ACTIVE_PROFILE not in GRADER_PROFILES:
    raise SystemExit(f"STUDY_GRADER={ACTIVE_PROFILE!r} is not a grader profile ({', '.join(GRADER_PROFILES)})")
ACTIVE = GRADER_PROFILES[ACTIVE_PROFILE]

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}


class InsufficientCredits(RuntimeError):
    """HTTP 402 from OpenRouter: the account has no credits left for this call."""


@dataclass
class OpenRouterResult:
    ok: bool
    content: str = ""
    reasoning: str = ""
    finish_reason: Optional[str] = None
    model: Optional[str] = None
    provider: Optional[str] = None
    response_id: Optional[str] = None
    usage: Dict[str, Any] = field(default_factory=dict)
    cost: Optional[float] = None
    latency_s: float = 0.0
    attempts: int = 0
    error: Optional[str] = None
    request_sha: str = ""
    seed: Optional[int] = None
    effort: str = JUDGE_EFFORT
    tag: Optional[str] = None
    pinned_provider: str = JUDGE_PROVIDER
    pinned_model: str = JUDGE_MODEL

    @property
    def provider_ok(self) -> bool:
        return self.ok and self.provider == self.pinned_provider and (self.model or "") == self.pinned_model

    @property
    def reasoning_tokens(self) -> Optional[int]:
        det = self.usage.get("completion_tokens_details") or {}
        v = det.get("reasoning_tokens")
        return int(v) if v is not None else None

    def to_record(self) -> dict:
        d = asdict(self)
        d["provider_ok"] = self.provider_ok
        d["reasoning_tokens"] = self.reasoning_tokens
        return d


def stable_seed(*parts: Any, bits: int = 31) -> int:
    """Deterministic per-call seed from identifying strings (so a re-run requests the same seed)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:16], 16) % (2**bits)


def stable_unit(*parts: Any) -> float:
    """Deterministic pseudo-uniform in [0, 1) from identifying strings (order-independent selection)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:12], 16) / float(16**12)


class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = ACTIVE["model"],
        provider: str = ACTIVE["provider"],
        effort: str = ACTIVE["effort"],
        stream: bool = True,
        timeout_connect: float = 30.0,
        timeout_read: float = 900.0,
        max_attempts: int = 8,
        ledger_path: Optional[str] = None,
        log: Callable[[str], None] = lambda s: print(s, flush=True),
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("empty OpenRouter API key")
        self._key = api_key.strip()
        self.model = model
        self.provider = provider
        self.effort = effort
        self.stream = stream
        self.timeout = (timeout_connect, timeout_read)
        self.max_attempts = max_attempts
        self.log = log
        self._local = threading.local()
        self._lock = threading.Lock()
        self._ledger = open(ledger_path, "a") if ledger_path else None
        self.total_calls = 0
        self.total_failed = 0
        self.total_cost = 0.0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_reasoning_tokens = 0

    # ------------------------------------------------------------------ key sources
    @staticmethod
    def key_from_env(scrub: bool = True) -> str:
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if scrub and "OPENROUTER_API_KEY" in os.environ:
            del os.environ["OPENROUTER_API_KEY"]
        if not key:
            raise SystemExit("OPENROUTER_API_KEY is not set (run `. scripts/openrouter_env.sh` first)")
        return key

    @staticmethod
    def key_from_stdin() -> str:
        key = sys.stdin.readline().strip()
        if not key:
            raise SystemExit("expected the OpenRouter API key on the first line of stdin")
        return key

    # ------------------------------------------------------------------ account
    def credits(self) -> dict:
        r = self._session().get(f"{OPENROUTER_BASE}/credits", headers=self._headers(), timeout=(15, 60))
        r.raise_for_status()
        d = r.json()["data"]
        d["remaining"] = float(d.get("total_credits", 0.0)) - float(d.get("total_usage", 0.0))
        return d

    def wait_for_credits(self, min_remaining: float = 2.0, poll_s: float = 120.0) -> dict:
        """Block until the account shows at least ``min_remaining`` USD of credits (polls /credits)."""
        while True:
            try:
                d = self.credits()
                if d["remaining"] >= min_remaining:
                    return d
                self.log(
                    f"[openrouter_client] credits remaining ${d['remaining']:.2f} < ${min_remaining:.2f}; "
                    f"waiting {poll_s:.0f}s for a top-up (total_usage ${float(d.get('total_usage', 0)):.2f})"
                )
            except Exception as exc:  # network blip while polling: keep waiting
                self.log(f"[openrouter_client] /credits poll failed ({type(exc).__name__}); retrying in {poll_s:.0f}s")
            time.sleep(poll_s)

    # ------------------------------------------------------------------ requests
    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            self._local.session = s
        return s

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json", "Accept": "application/json"}

    def build_body(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int,
        seed: Optional[int] = None,
        response_format: Optional[dict] = None,
        stream: Optional[bool] = None,
    ) -> dict:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "reasoning_effort": self.effort,
            "include_reasoning": True,
            "max_tokens": int(max_tokens),
            "provider": {"order": [self.provider], "allow_fallbacks": False},
            "usage": {"include": True},
            "stream": self.stream if stream is None else bool(stream),
        }
        if seed is not None:
            body["seed"] = int(seed)
        if response_format is not None:
            body["response_format"] = response_format
        return body

    def complete(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int,
        seed: Optional[int] = None,
        response_format: Optional[dict] = None,
        tag: Optional[str] = None,
    ) -> OpenRouterResult:
        body = self.build_body(messages, max_tokens=max_tokens, seed=seed, response_format=response_format)
        req_sha = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
        last_err = "no attempt made"
        t0 = time.time()
        for attempt in range(1, self.max_attempts + 1):
            try:
                res = self._one_attempt(body)
                res.attempts = attempt
                res.latency_s = round(time.time() - t0, 3)
                res.request_sha, res.seed, res.effort, res.tag = req_sha, seed, self.effort, tag
                res.pinned_provider, res.pinned_model = self.provider, self.model
                self._account(res)
                return res
            except InsufficientCredits:
                raise
            except _Retryable as exc:
                last_err = str(exc)
                delay = min(120.0, 4.0 * (2 ** (attempt - 1))) * (0.75 + 0.5 * random.random())
                self.log(f"[openrouter_client] attempt {attempt}/{self.max_attempts} failed ({last_err[:160]}); retry in {delay:.0f}s")
                time.sleep(delay)
            except _Fatal as exc:
                last_err = str(exc)
                break
        res = OpenRouterResult(ok=False, error=last_err[:500], attempts=min(attempt, self.max_attempts))
        res.latency_s = round(time.time() - t0, 3)
        res.request_sha, res.seed, res.effort, res.tag = req_sha, seed, self.effort, tag
        res.pinned_provider, res.pinned_model = self.provider, self.model
        self._account(res)
        return res

    def complete_many(self, jobs: Iterable[dict], workers: int = 16) -> List[OpenRouterResult]:
        """Run ``complete(**job)`` for every job in a thread pool; results keep the input order."""
        jobs = list(jobs)
        out: List[Optional[OpenRouterResult]] = [None] * len(jobs)

        def _run(i: int) -> None:
            out[i] = self.complete(**jobs[i])

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            list(ex.map(_run, range(len(jobs))))
        return [r for r in out if r is not None]

    # ------------------------------------------------------------------ internals
    def _one_attempt(self, body: dict) -> OpenRouterResult:
        try:
            r = self._session().post(
                f"{OPENROUTER_BASE}/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers=self._headers(),
                timeout=self.timeout,
                stream=bool(body.get("stream")),
            )
        except requests.RequestException as exc:
            raise _Retryable(f"transport: {type(exc).__name__}")
        with r:
            if r.status_code == 402:
                raise InsufficientCredits(_err_text(r))
            if r.status_code in RETRYABLE_STATUS:
                raise _Retryable(f"HTTP {r.status_code}: {_err_text(r)}")
            if r.status_code != 200:
                raise _Fatal(f"HTTP {r.status_code}: {_err_text(r)}")
            if body.get("stream"):
                return self._read_stream(r)
            return self._read_json(r.json())

    def _read_json(self, obj: dict) -> OpenRouterResult:
        if obj.get("error"):
            _raise_for_error_obj(obj["error"])
        ch = (obj.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        reasoning = msg.get("reasoning") or ""
        if not reasoning:
            reasoning = "".join(
                str(d.get("text") or "") for d in (msg.get("reasoning_details") or []) if isinstance(d, dict)
            )
        res = OpenRouterResult(
            ok=True,
            content=msg.get("content") or "",
            reasoning=reasoning,
            finish_reason=ch.get("finish_reason"),
            model=obj.get("model"),
            provider=obj.get("provider"),
            response_id=obj.get("id"),
            usage=obj.get("usage") or {},
        )
        res.cost = _cost_of(res.usage)
        return res

    def _read_stream(self, r: requests.Response) -> OpenRouterResult:
        content: List[str] = []
        reasoning: List[str] = []
        reasoning_details: List[str] = []
        finish: Optional[str] = None
        usage: Dict[str, Any] = {}
        provider = model = rid = None
        done = False
        # Lines are split on b"\n" ONLY. requests' default iter_lines() decodes first and uses str.splitlines(), which also
        # splits on U+2028 / U+2029 / U+0085 / form feed etc.; a JSON payload may legally contain those characters unescaped
        # (JSON.stringify leaves them), and a split in the middle of a payload fails to parse on every retry of the same
        # seeded request.  Per the SSE spec, consecutive `data:` lines of one event are joined with "\n" and the event
        # ends at a blank line; comments (":") and other fields are ignored.
        def _events(resp):
            buf: List[str] = []
            for raw in resp.iter_lines(delimiter=b"\n"):
                line = raw.decode("utf-8", "replace").rstrip("\r")
                if line == "":
                    if buf:
                        yield "\n".join(buf)
                        buf = []
                    continue
                if line.startswith(":"):
                    continue  # ": OPENROUTER PROCESSING" keep-alive comment
                if line.startswith("data:"):
                    buf.append(line[5:].lstrip(" "))
            if buf:
                yield "\n".join(buf)

        try:
            for data in _events(r):
                if data.strip() == "[DONE]":
                    done = True
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    raise _Retryable(f"malformed SSE chunk: {data[:80]!r} (len {len(data)})")
                if obj.get("error"):
                    _raise_for_error_obj(obj["error"])
                provider = obj.get("provider") or provider
                model = obj.get("model") or model
                rid = obj.get("id") or rid
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("reasoning"):
                        reasoning.append(str(delta["reasoning"]))
                    for d in delta.get("reasoning_details") or []:
                        if isinstance(d, dict) and d.get("text"):
                            reasoning_details.append(str(d["text"]))
                    if delta.get("content"):
                        content.append(str(delta["content"]))
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
        except requests.RequestException as exc:
            raise _Retryable(f"stream transport: {type(exc).__name__}")
        if not done and finish is None:
            raise _Retryable("stream ended without [DONE] or finish_reason")
        res = OpenRouterResult(
            ok=True,
            content="".join(content),
            reasoning="".join(reasoning) if reasoning else "".join(reasoning_details),
            finish_reason=finish,
            model=model,
            provider=provider,
            response_id=rid,
            usage=usage,
        )
        res.cost = _cost_of(usage)
        return res

    def _account(self, res: OpenRouterResult) -> None:
        with self._lock:
            self.total_calls += 1
            if not res.ok:
                self.total_failed += 1
            if res.cost:
                self.total_cost += float(res.cost)
            u = res.usage or {}
            self.total_prompt_tokens += int(u.get("prompt_tokens") or 0)
            self.total_completion_tokens += int(u.get("completion_tokens") or 0)
            self.total_reasoning_tokens += int(res.reasoning_tokens or 0)
            if self._ledger is not None:
                rec = res.to_record()
                rec.pop("content", None)  # texts are stored by the caller; the ledger is metadata + cost
                rec.pop("reasoning", None)
                rec["content_chars"] = len(res.content)
                rec["reasoning_chars"] = len(res.reasoning)
                rec["ts"] = time.time()
                self._ledger.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._ledger.flush()

    def stats(self) -> dict:
        with self._lock:
            return {
                "calls": self.total_calls,
                "failed": self.total_failed,
                "cost_usd": round(self.total_cost, 4),
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "reasoning_tokens": self.total_reasoning_tokens,
            }

    def close(self) -> None:
        if self._ledger is not None:
            self._ledger.close()
            self._ledger = None


class _Retryable(RuntimeError):
    pass


class _Fatal(RuntimeError):
    pass


def _err_text(r: requests.Response) -> str:
    try:
        return json.dumps(r.json().get("error", r.json()))[:300]
    except Exception:
        try:
            return (r.text or "")[:300]
        except Exception:
            return "<unreadable body>"


def _raise_for_error_obj(err: Any) -> None:
    code = None
    msg = str(err)[:300]
    if isinstance(err, dict):
        code = err.get("code")
        msg = f"{code}: {str(err.get('message'))[:300]}"
    try:
        code_i = int(code) if code is not None else None
    except (TypeError, ValueError):
        code_i = None
    if code_i == 402:
        raise InsufficientCredits(msg)
    if code_i in RETRYABLE_STATUS or code_i is None:
        raise _Retryable(f"api error {msg}")
    raise _Fatal(f"api error {msg}")


def _cost_of(usage: dict) -> Optional[float]:
    v = (usage or {}).get("cost")
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def result_summary(res: OpenRouterResult) -> dict:
    """Compact per-call provenance stored next to every kept teacher row / judge verdict."""
    return {
        "model": res.model,
        "provider": res.provider,
        "provider_ok": res.provider_ok,
        "effort": res.effort,
        "seed": res.seed,
        "response_id": res.response_id,
        "finish_reason": res.finish_reason,
        "usage": res.usage,
        "cost_usd": res.cost,
        "latency_s": res.latency_s,
        "attempts": res.attempts,
        "request_sha": res.request_sha,
    }
