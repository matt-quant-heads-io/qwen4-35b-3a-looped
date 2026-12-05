#!/usr/bin/env python3
"""Execution-verified SFT teacher traces from Qwen3.8-Max (0902, via OpenRouter) for the Looped Qwen4-35B-A3B study.

Replaces the self-distillation teacher of third_party/loopedqwen/scripts/distill_qwen4_35b_traces.py (stock
Qwen4-35B-A3B teaching itself) with an external teacher and keeps the rest of that pipeline unchanged:

  prompt pool   assemble_verified_prompt_pool(...) from the vendored distiller: the same code pool
                (rlvr_pool.jsonl), the same seeded bugfix / math / treasury-agent generators, the same
                zero-contamination gate against the evaluation suites, seed 42 -> 4,632 clean prompts
  think rows    K independent max-effort teacher samples per prompt; every candidate is execution-verified with
                verify_rlvr_item (unit tests / regression tests / exact \\boxed{} integer / tool-plan equality)
                inside the grader sandbox; the SHORTEST verified candidate (student tokens) is kept, as before
  direct rows   for a deterministic ~direct_frac subset of the solved prompts, K_direct further max-effort
                samples whose FINAL ANSWER ONLY is kept (reasoning discarded) as the no-think target; the
                shortest execution-verified answer is kept
  row schema    id / mode / domain / source_model / prompt / reasoning / answer / tokens exactly as before, plus
                `teacher` (model, provider, effort, seed, response id, usage, cost, latency) and the selection
                facts (k sampled / k verified / candidate index) so every row traces to one API response

Inherent differences from the stock teacher (all recorded in the protocol document):
  * the teacher's reasoning arrives as a separate `reasoning` field, not inside <think> tags; rows store it the
    same way the stock traces did (reasoning text + answer text)
  * sampling is the endpoint's default (no temperature / top_p / top_k are sent); a per-call `seed` is sent
  * `tokens` is the student-tokenizer length of "<think>\\n{reasoning}\\n</think>\\n\\n{answer}" (for the Qwen4
    teacher this was the number of generated tokens, i.e. the same quantity)

Everything is resumable and fully logged: kept rows -> --out, every candidate (kept or not, with text and
verification verdict) -> --candidates, every API call's metadata and cost -> --ledger, prompts without any
verified candidate -> --rejects, the pool and run configuration -> --manifest.  A re-run skips ids that were
already kept or rejected (unless --retry-rejects) and catches up direct rows owed to already-kept prompts.
On HTTP 402 (no OpenRouter credits) the run pauses, polls /credits and resumes after a top-up.

Run from the MAIN checkout, inside the grader sandbox, with the key on stdin (never in the environment):
  . scripts/openrouter_env.sh
  printf '%s\\n' "$OPENROUTER_API_KEY" | scripts/as_grader.sh /opt/vllm/bin/python -u \\
      scripts/distill_teacher_traces.py --api-key-stdin --out-dir /dev/shm/data/teacher_traces
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party" / "loopedqwen"
for p in (ROOT / "scripts", VENDOR, VENDOR / "scripts"):
    sys.path.insert(0, str(p))

from openrouter_client import (  # noqa: E402
    JUDGE_EFFORT,
    JUDGE_MODEL,
    JUDGE_PROVIDER,
    InsufficientCredits,
    OpenRouterClient,
    OpenRouterResult,
    result_summary,
    stable_seed,
    stable_unit,
)
from distill_qwen4_35b_traces import _verify_candidate_batch, assemble_verified_prompt_pool  # noqa: E402

THINK_FMT = "<think>\n{reasoning}\n</think>\n\n{answer}"
CONTROL_MARKERS = ("<think>", "</think>", "<|im_start|>", "<|im_end|>")
DEFAULT_STUDENT = "/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"


def log(msg: str) -> None:
    print(f"[distill_teacher] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().split("\n") if ln.strip()]


def run_jobs(client: OpenRouterClient, jobs: List[dict], workers: int, min_credits: float, poll_s: float) -> List[OpenRouterResult]:
    """complete() every job in a thread pool; on a 402 pause until credits are back and finish the rest."""
    results: List[Optional[OpenRouterResult]] = [None] * len(jobs)
    pending = list(range(len(jobs)))
    while pending:
        paused = threading.Event()

        def _run(i: int) -> None:
            if paused.is_set():
                return
            try:
                results[i] = client.complete(**jobs[i])
            except InsufficientCredits as exc:
                paused.set()
                log(f"OpenRouter reports no credits ({str(exc)[:120]}); pausing")

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            list(ex.map(_run, pending))
        pending = [i for i in pending if results[i] is None]
        if pending:
            d = client.wait_for_credits(min_remaining=min_credits, poll_s=poll_s)
            log(f"credits available again (${d['remaining']:.2f} remaining); resuming {len(pending)} calls")
    return [r for r in results if r is not None]


def precheck(res: OpenRouterResult, *, thinking: bool, min_think_chars: int) -> Optional[str]:
    """Reason to discard a candidate before execution verification (None = eligible)."""
    if not res.ok:
        return f"api_error:{(res.error or '')[:80]}"
    if not res.provider_ok:
        return f"provider_mismatch:{res.provider}/{res.model}"
    if res.finish_reason != "stop":
        return f"finish_{res.finish_reason}"
    if not res.content.strip():
        return "empty_answer"
    if any(m in res.content for m in CONTROL_MARKERS) or any(m in res.reasoning for m in CONTROL_MARKERS):
        return "control_marker_in_text"
    if thinking and len(res.reasoning.strip()) < min_think_chars:
        return "short_think"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="/dev/shm/data/teacher_traces", help="traces.jsonl, candidates.jsonl, ledger.jsonl, rejects.jsonl, manifest.json")
    ap.add_argument("--code-pool", default="/dev/shm/data/v3_bugopt/rlvr_pool.jsonl")
    ap.add_argument("--eval-cache", default="/dev/shm/data/eval_cache", help="benchmark cache for the zero-contamination gate")
    ap.add_argument("--student-tokenizer", default=DEFAULT_STUDENT, help="Qwen4-35B-A3B snapshot (student tokenizer for `tokens`)")
    ap.add_argument("--n-code", type=int, default=2200)
    ap.add_argument("--n-bugfix", type=int, default=1400)
    ap.add_argument("--n-math", type=int, default=1200)
    ap.add_argument("--n-agent", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42, help="pool seed (same as the stock distiller) and seed namespace for the API calls")
    ap.add_argument("--k-think", type=int, default=3, help="independent think samples per prompt; the shortest verified is kept")
    ap.add_argument("--k-direct", type=int, default=2, help="independent samples per direct prompt; the shortest verified answer is kept")
    ap.add_argument("--direct-frac", type=float, default=0.35, help="deterministic share of solved prompts that also get a direct row")
    ap.add_argument("--max-think-tokens", type=int, default=8192, help="max_tokens per call, teacher tokens (reasoning + answer; the stock distiller's cap); a capped response is rejected like a non-'stop' finish")
    ap.add_argument("--max-direct-tokens", type=int, default=8192, help="max_tokens per direct call (the teacher still reasons at full effort)")
    ap.add_argument("--min-think-chars", type=int, default=400)
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--provider", default=JUDGE_PROVIDER)
    ap.add_argument("--effort", default=JUDGE_EFFORT)
    ap.add_argument("--workers", type=int, default=48, help="concurrent API calls")
    ap.add_argument("--batch-size", type=int, default=32, help="prompts per wave (K calls each)")
    ap.add_argument("--timeout", type=float, default=900.0, help="read timeout per call (s)")
    ap.add_argument("--min-credits", type=float, default=2.0, help="resume threshold after a 402 pause (USD)")
    ap.add_argument("--credits-poll", type=float, default=120.0)
    ap.add_argument("--reserve-credits", type=float, default=0.0, help="Before each wave, wait until the account keeps at least this many USD after the wave's estimated cost (0 = off)")
    ap.add_argument("--est-cost-per-call", type=float, default=0.02, help="USD per call used for the --reserve-credits wave estimate")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pool prompts (smoke tests)")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--retry-rejects", action="store_true", help="re-sample prompts that were rejected in an earlier run")
    ap.add_argument("--api-key-stdin", action="store_true", help="read the OpenRouter key from the first stdin line")
    ap.add_argument("--dry-run-pool", action="store_true", help="assemble and audit the pool, write the manifest, make no API call")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "traces.jsonl"
    cand_path = out_dir / "candidates.jsonl"
    rej_path = out_dir / "rejects.jsonl"
    ledger_path = out_dir / "ledger.jsonl"
    manifest_path = out_dir / "manifest.json"

    key = None
    if not args.dry_run_pool:
        key = OpenRouterClient.key_from_stdin() if args.api_key_stdin else OpenRouterClient.key_from_env()

    t_pool = time.time()
    pool, pool_stats = assemble_verified_prompt_pool(
        code_pool_jsonl=Path(args.code_pool),
        n_code=args.n_code,
        n_bugfix=args.n_bugfix,
        n_math=args.n_math,
        n_agent=args.n_agent,
        eval_cache_dir=Path(args.eval_cache),
        seed=args.seed,
    )
    pool_sha = hashlib.sha256("\n".join(str(it.get("id")) for it in pool).encode()).hexdigest()
    log(f"clean prompt pool: {json.dumps(pool_stats)} | ids sha256 {pool_sha[:16]} | {time.time() - t_pool:.0f}s")
    if args.num_shards > 1:
        pool = pool[args.shard_index :: args.num_shards]
        log(f"shard {args.shard_index}/{args.num_shards}: {len(pool)} prompts")
    if args.limit:
        pool = pool[: args.limit]
        log(f"--limit {args.limit}: {len(pool)} prompts")

    manifest = {
        "teacher": {"model": args.model, "provider": args.provider, "reasoning_effort": args.effort, "sampling": "endpoint default (no temperature/top_p/top_k sent); per-call seed"},
        "pool": {**pool_stats, "ids_sha256": pool_sha, "n_after_shard_limit": len(pool), "seed": args.seed, "code_pool": args.code_pool, "eval_cache": args.eval_cache,
                 "n_code": args.n_code, "n_bugfix": args.n_bugfix, "n_math": args.n_math, "n_agent": args.n_agent},
        "selection": {"k_think": args.k_think, "k_direct": args.k_direct, "direct_frac": args.direct_frac, "rule": "shortest execution-verified candidate (student tokens); direct subset = stable_unit(id,'direct',seed) < direct_frac",
                      "max_think_tokens": args.max_think_tokens, "max_direct_tokens": args.max_direct_tokens, "min_think_chars": args.min_think_chars},
        "student_tokenizer": args.student_tokenizer,
        "argv": sys.argv[1:],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    if args.dry_run_pool:
        log(f"dry run: manifest written to {manifest_path}")
        return

    from qwen4_chat_utils import encode_text_with_specials, load_tokenizer_safe  # noqa: E402  (student tokenizer only)

    tok = load_tokenizer_safe(args.student_tokenizer, local_files_only=True)

    def n_tokens(text: str) -> int:
        # Same accounting as scripts/build_qwen4_sft_dataset.py's Qwen4TokenCounter (specials counted as text).
        return len(encode_text_with_specials(tok, text, allow_special=False))

    client = OpenRouterClient(
        key, model=args.model, provider=args.provider, effort=args.effort, timeout_read=args.timeout,
        ledger_path=str(ledger_path), log=log,
    )
    del key
    try:
        cr = client.credits()
        log(f"OpenRouter credits: total ${float(cr.get('total_credits', 0)):.2f}, used ${float(cr.get('total_usage', 0)):.2f}, remaining ${cr['remaining']:.2f}")
    except Exception as exc:
        log(f"credits lookup failed ({type(exc).__name__}); continuing")

    # ---- resume state
    done_think: Set[str] = set()
    done_direct: Set[str] = set()
    for row in _load_jsonl(out_path):
        (done_think if row.get("mode") == "think" else done_direct).add(str(row.get("id")))
    rejected: Set[Tuple[str, str]] = set() if args.retry_rejects else {(str(r["id"]), str(r["mode"])) for r in _load_jsonl(rej_path)}
    if done_think or done_direct or rejected:
        log(f"resuming: {len(done_think)} think rows, {len(done_direct)} direct rows, {len(rejected)} rejected decisions on disk")

    def wants_direct(it: dict) -> bool:
        return stable_unit(it["id"], "direct", args.seed) < args.direct_frac

    kept = {"think": 0, "direct": 0}
    rejected_now = {"think": 0, "direct": 0}
    t_start = time.time()
    outf = out_path.open("a")
    candf = cand_path.open("a")
    rejf = rej_path.open("a")

    def write_row(rec: dict) -> None:
        outf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def write_reject(it: dict, mode: str, reasons: List[str]) -> None:
        rejf.write(json.dumps({"id": it["id"], "mode": mode, "domain": it.get("harness", "code"), "reasons": reasons, "ts": time.time()}) + "\n")
        rejf.flush()  # a stop between batches must not lose rejections (an unflushed reject is re-sampled by the next run)
        rejected.add((str(it["id"]), mode))
        rejected_now[mode] += 1

    def ensure_credits(n_calls: int) -> None:
        if args.reserve_credits <= 0:
            return
        need = args.reserve_credits + n_calls * args.est_cost_per_call
        while True:
            try:
                d = client.credits()
            except Exception as exc:
                log(f"/credits lookup failed ({type(exc).__name__}); retrying in {args.credits_poll:.0f}s")
                time.sleep(args.credits_poll)
                continue
            if d["remaining"] >= need:
                return
            log(f"credits ${d['remaining']:.2f} < reserve ${args.reserve_credits:.2f} + wave estimate ${n_calls * args.est_cost_per_call:.2f} "
                f"({n_calls} calls); waiting {args.credits_poll:.0f}s for a top-up (used ${float(d.get('total_usage', 0)):.2f} of ${float(d.get('total_credits', 0)):.2f})")
            time.sleep(args.credits_poll)

    def sample_and_select(items: List[dict], mode: str) -> Dict[int, dict]:
        """Sample K candidates per item, verify them, return {item_index: kept_row}."""
        if not items:
            return {}
        thinking = mode == "think"
        k = args.k_think if thinking else args.k_direct
        max_tok = args.max_think_tokens if thinking else args.max_direct_tokens
        jobs = [
            {
                "messages": [{"role": "user", "content": it["prompt"]}],
                "max_tokens": max_tok,
                "seed": stable_seed(it["id"], mode, c, args.seed),
                "tag": f"{it['id']}::{mode}::{c}",
            }
            for it in items
            for c in range(k)
        ]
        ensure_credits(len(jobs))
        results = run_jobs(client, jobs, args.workers, args.min_credits, args.credits_poll)
        cands: List[dict] = []
        ver_tasks: List[Tuple[int, int, dict, str, bool, int]] = []
        for j, res in enumerate(results):
            p_i, c_i = divmod(j, k)
            it = items[p_i]
            reason = precheck(res, thinking=thinking, min_think_chars=args.min_think_chars)
            raw_text = THINK_FMT.format(reasoning=res.reasoning.strip(), answer=res.content.strip()) if thinking else res.content.strip()
            n_t = n_tokens(raw_text) if reason is None else None
            cands.append(
                {
                    "id": it["id"], "mode": mode, "k": c_i, "domain": it.get("harness", "code"),
                    "precheck": reason, "verified": None, "verify_reason": None, "tokens": n_t, "selected": False,
                    "reasoning": res.reasoning, "answer": res.content, "teacher": result_summary(res),
                }
            )
            if reason is None:
                ver_tasks.append((p_i, c_i, it, raw_text, thinking, n_t))
        best: Dict[int, Tuple[int, int]] = {}
        n_verified: Dict[int, List[int]] = {}
        for p_i, c_i, ok, vreason, n_t in _verify_candidate_batch(ver_tasks):
            cand = cands[p_i * k + c_i]
            cand["verified"], cand["verify_reason"] = bool(ok), vreason
            if ok:
                n_verified.setdefault(p_i, []).append(n_t)
                if p_i not in best or n_t < best[p_i][0]:
                    best[p_i] = (n_t, c_i)
        rows: Dict[int, dict] = {}
        for p_i, it in enumerate(items):
            if p_i not in best:
                reasons = sorted({str(c["precheck"] or c["verify_reason"]) for c in cands[p_i * k : (p_i + 1) * k]})
                write_reject(it, mode, reasons)
                continue
            n_t, c_i = best[p_i]
            cand = cands[p_i * k + c_i]
            cand["selected"] = True
            res_sum = dict(cand["teacher"])
            if not thinking:
                res_sum["discarded_reasoning_chars"] = len(cand["reasoning"])
                res_sum["discarded_reasoning_tokens"] = (res_sum.get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens")
            rows[p_i] = {
                "id": it["id"],
                "mode": mode,
                "domain": it.get("harness", "code"),
                "source_model": args.model,
                "prompt": it["prompt"],
                "reasoning": cand["reasoning"].strip() if thinking else "",
                "answer": cand["answer"].strip(),
                "tokens": n_t,
                "teacher": res_sum,
                "selection": {"k_sampled": k, "k_verified": len(n_verified.get(p_i, [])), "verified_tokens": sorted(n_verified.get(p_i, [])), "candidate_index": c_i, "verify_reason": cand["verify_reason"]},
            }
        for c in cands:
            candf.write(json.dumps(c, ensure_ascii=False) + "\n")
        candf.flush()
        return rows

    # ---- catch-up: direct rows owed to think rows kept by an earlier run
    owed = [it for it in pool if str(it["id"]) in done_think and str(it["id"]) not in done_direct and wants_direct(it) and (str(it["id"]), "direct") not in rejected]
    if owed:
        log(f"catch-up: {len(owed)} direct rows owed to earlier think rows")
        for b in range(0, len(owed), args.batch_size):
            for row in sample_and_select(owed[b : b + args.batch_size], "direct").values():
                write_row(row)
                done_direct.add(str(row["id"]))
                kept["direct"] += 1
            outf.flush()

    # ---- main loop
    todo = [it for it in pool if str(it["id"]) not in done_think and (str(it["id"]), "think") not in rejected]
    log(f"{len(todo)} prompts to sample ({len(pool) - len(todo)} already decided)")
    for b in range(0, len(todo), args.batch_size):
        batch = todo[b : b + args.batch_size]
        think_rows = sample_and_select(batch, "think")
        direct_items: List[dict] = []
        for p_i, row in sorted(think_rows.items()):
            write_row(row)
            done_think.add(str(row["id"]))
            kept["think"] += 1
            it = batch[p_i]
            if wants_direct(it) and str(it["id"]) not in done_direct and (str(it["id"]), "direct") not in rejected:
                direct_items.append(it)
        for row in sample_and_select(direct_items, "direct").values():
            write_row(row)
            done_direct.add(str(row["id"]))
            kept["direct"] += 1
        outf.flush()
        st = client.stats()
        done_n = b + len(batch)
        el = time.time() - t_start
        eta = el / done_n * (len(todo) - done_n) / 60.0 if done_n else 0.0
        log(
            f"batch {done_n}/{len(todo)} | kept think={kept['think']} direct={kept['direct']} | rejected think={rejected_now['think']} direct={rejected_now['direct']} | "
            f"calls={st['calls']} failed={st['failed']} cost=${st['cost_usd']:.2f} reasoning_tok={st['reasoning_tokens']:,} | {el / 60:.1f}m elapsed, ~{eta:.0f}m left"
        )

    outf.close()
    candf.close()
    rejf.close()
    summary = {
        **manifest,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kept_this_run": kept,
        "rejected_this_run": rejected_now,
        "api": client.stats(),
        "rows_on_disk": {"think": len(done_think), "direct": len(done_direct)},
    }
    manifest_path.write_text(json.dumps(summary, indent=1) + "\n")
    client.close()
    log(f"DONE: {json.dumps({k: v for k, v in summary.items() if k in ('kept_this_run', 'rejected_this_run', 'api', 'rows_on_disk')})}")


if __name__ == "__main__":
    main()
