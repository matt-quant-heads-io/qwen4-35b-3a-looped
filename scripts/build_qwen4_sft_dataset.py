#!/usr/bin/env python3
"""Build the Looped Qwen4-35B-A3B Stage 1 SFT pool with the v3 (`v3_bugopt`) recipe.

This mirrors `third_party/loopedqwen/scripts/build_v3_dataset.py` (the script that built the
9,040-example Looped-Qwen3.8-27B v3 pool) with one substitution: the public *Qwen3.8-27B* on-policy
trace corpora (meromorphic / ukisai / SWE-smith) are off-policy for Qwen4-35B-A3B, so the
corresponding buckets are filled with execution-verified traces self-distilled from stock
`Qwen/Qwen4-35B-A3B` (`scripts/distill_qwen4_35b_traces.py`, best-of-3 shortest verified
`<think>` trace, plus unit-test-verified Direct anchors).  Everything else is the v3 pipeline:

  * 4-bucket mix (bug repair / algorithmic optimisation / execution tracing / hard algos + math),
    with the programmatic subprocess-verified bug-fix (cap 250), perf-opt (>= 2x speedup, cap 250)
    and execution-tracing (50% Direct / 50% <think>) generators imported unchanged from upstream.
  * Quality gates: Python AST check on fenced code, explicit edge-case self-check inside <think>.
  * 8-gram decontamination against the public evaluation prompts (`BenchmarkDedup`).
  * Exact Qwen4 tokenisation -> nested `sft_train_2k.jsonl` (<= 2048 tokens, Stage 1A) and
    `sft_train_4k.jsonl` (<= 4096 tokens, Stage 1B) subsets, plus the Stage 1B curation from
    `runpod_v3_train.py` (drop <think> traces < 550 chars, 2x upsample the verified Direct anchors)
    written to `sft_train_4k_curated.jsonl`, and a `manifest.json` with the exact counts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set

REPO = Path(__file__).resolve().parents[1]
UPSTREAM = REPO / "third_party" / "loopedqwen"
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(UPSTREAM / "scripts"))

from build_v3_dataset import (  # noqa: E402
    BenchmarkDedup,
    _ensure_edge_check,
    _gen_exec_trace,
    _gen_multifile_bugfix,
    _gen_perf_opt,
    _has_valid_python,
    _norm_text,
    _verify_bugfix_worker,
    _verify_opt_worker,
)
from qwen4_chat_utils import encode_text_with_specials, load_tokenizer_safe  # noqa: E402

DOMAIN_TO_BUCKET = {
    "bugfix": ("q4_bug_repair", "bucket1_bug_repair"),
    "code": ("q4_hard_algo", "bucket2_opt_algo"),
    "kodcode": ("q4_hard_algo", "bucket2_opt_algo"),
    "leetcode": ("q4_hard_algo", "bucket2_opt_algo"),
    "mbpp": ("q4_hard_algo", "bucket2_opt_algo"),
    "math_boxed": ("q4_math_retention", "bucket4_algo_math"),
    "invoice_tools": ("q4_agent_tools", "bucket4_algo_math"),
}
# Unit-test-verified code domains: a Direct (no-<think>) on-policy sample from these becomes a
# v3 `bucket3_direct_code` anchor (2x upsampled in the Stage 1B curation).
UNIT_TEST_CODE_DOMAINS = {"code", "kodcode", "leetcode", "mbpp", "bugfix"}


class Qwen4TokenCounter:
    """Exact Qwen4 token counts with the same accounting as upstream `TokenCounter.count_item`."""

    def __init__(self, model_dir: str):
        self.tok = load_tokenizer_safe(model_dir, local_files_only=True)

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(encode_text_with_specials(self.tok, text, allow_special=False))

    def count_item(self, item: dict) -> int:
        total = self.count(item.get("prompt", "")) + self.count(item.get("answer", "")) + 32
        if item.get("reasoning"):
            total += self.count(item["reasoning"]) + 8
        return total


def load_distilled(paths: List[Path]) -> List[dict]:
    rows: List[dict] = []
    seen: Set[str] = set()
    for p in paths:
        for ln in p.read_text(encoding="utf-8").split("\n"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            key = f"{r.get('id')}::{r.get('mode')}"
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
    return rows


def convert_distilled(rows: List[dict]) -> List[dict]:
    out: List[dict] = []
    dropped_ast = 0
    for r in rows:
        domain = r.get("domain", "code")
        task, bucket = DOMAIN_TO_BUCKET.get(domain, ("q4_hard_algo", "bucket2_opt_algo"))
        is_direct = r.get("mode") == "direct" or not (r.get("reasoning") or "").strip()
        answer = (r.get("answer") or "").strip()
        reasoning = (r.get("reasoning") or "").strip()
        if not answer:
            continue
        if domain in ("code", "bugfix") and not _has_valid_python(answer):
            dropped_ast += 1
            continue
        if is_direct:
            reasoning = ""
            if domain in UNIT_TEST_CODE_DOMAINS:
                # Unit-test-verified on-policy Direct anchors (v3's `bucket3_direct_code`, 2x
                # upsampled in the Stage 1B curation).
                task, bucket = "q4_direct_code", "bucket3_direct_code"
        else:
            reasoning = _ensure_edge_check(reasoning)
        out.append(
            {
                "task": task,
                "bucket": bucket,
                "prompt": r["prompt"],
                "reasoning": reasoning,
                "answer": answer,
                # on-policy self-distillation (stock Qwen4 as its own teacher) vs. an external teacher model
                "source": f"{'q4_onpolicy' if str(r.get('source_model', 'Qwen/Qwen4-35B-A3B')).startswith('Qwen/') else 'teacher_distill'}:{domain}:{r.get('source_model', 'Qwen/Qwen4-35B-A3B')}",
                "is_direct": bool(is_direct),
                "id": r.get("id"),
            }
        )
    print(f"[distilled] converted {len(out)} rows (dropped {dropped_ast} with unparsable Python)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", nargs="+", required=True, help="Distilled shard JSONL files")
    ap.add_argument("--model-dir", required=True, help="Local Qwen4-35B-A3B snapshot (tokenizer)")
    ap.add_argument("--bench-root", default="/dev/shm", help="Dir holding data/public_benchmarks etc.")
    ap.add_argument("--out-dir", default="/dev/shm/data/v3_bugopt")
    ap.add_argument("--min-tokens", type=int, default=120)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--exec-trace-frac", type=float, default=0.20, help="Bucket 3 share of the final pool")
    ap.add_argument("--max-prog-bug", type=int, default=250)
    ap.add_argument("--max-prog-opt", type=int, default=250)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    tok = Qwen4TokenCounter(args.model_dir)
    dedup = BenchmarkDedup(Path(args.bench_root))
    # Chart benchmarks with nested prompts that the upstream loader's flat-key scan misses:
    # every user turn of HealthBench Professional (conversation.messages[*].content).
    hb = Path(args.bench_root) / "data" / "public_benchmarks" / "healthbench_professional_eval.jsonl"
    if hb.exists():
        n_hb = 0
        for ln in hb.read_text(encoding="utf-8").split("\n"):
            if not ln.strip():
                continue
            conv = json.loads(ln).get("conversation") or {}
            for m in conv.get("messages", []) if isinstance(conv, dict) else []:
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    dedup._add_prompt(m["content"])
                    n_hb += 1
        print(f"[dedup] + {n_hb} HealthBench Professional user turns -> {len(dedup.ngram_index):,} 8-grams", flush=True)

    # 1. On-policy Qwen4-35B-A3B traces (replace the Qwen3.8-27B public corpora of the v3 build)
    distilled = convert_distilled(load_distilled([Path(p) for p in args.traces]))

    # 2. Programmatic subprocess-verified bucket 1 (bug-fix) and bucket 2 (perf-opt), upstream generators
    print(f"[verify] generating {args.max_prog_bug} bug-fix + {args.max_prog_opt} perf-opt candidates", flush=True)
    bug_cands = [_gen_multifile_bugfix(rng) for _ in range(int(args.max_prog_bug * 1.15) + 5)]
    opt_cands = [_gen_perf_opt(rng) for _ in range(int(args.max_prog_opt * 1.2) + 5)]
    verified_bugs: List[dict] = []
    verified_opts: List[dict] = []
    # fork context: the grader sandbox (sandbox_sitecustomize.py) rate-limits `python -c` children,
    # which is how Python 3.14's default forkserver is started.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as ex:
        futs_b = {ex.submit(_verify_bugfix_worker, c[1]): c[0] for c in bug_cands}
        for f in as_completed(futs_b):
            item = futs_b[f]
            ok, _ = f.result()
            if ok and not dedup.is_contaminated(item["prompt"]):
                verified_bugs.append(item)
                if len(verified_bugs) >= args.max_prog_bug:
                    break
        futs_o = {ex.submit(_verify_opt_worker, c[1]): c[0] for c in opt_cands}
        for f in as_completed(futs_o):
            item = futs_o[f]
            ok, speedup = f.result()
            if ok and not dedup.is_contaminated(item["prompt"]):
                item["speedup"] = round(speedup, 2)
                verified_opts.append(item)
                if len(verified_opts) >= args.max_prog_opt:
                    break
    print(f"[verify] verified {len(verified_bugs)} bug-fix + {len(verified_opts)} perf-opt (>= 2x)", flush=True)

    # 3. Execution-verified bucket 3 (50% Direct / 50% <think>) sized to its v3 share of the pool
    n_other = len(distilled) + len(verified_bugs) + len(verified_opts)
    n_b3 = int(round(n_other * args.exec_trace_frac / max(1e-6, 1.0 - args.exec_trace_frac)))
    trace_items = [_gen_exec_trace(rng, is_direct=(i % 2 == 0)) for i in range(n_b3)]
    print(f"[trace] generated {len(trace_items)} execution-tracing items", flush=True)

    # 4. Decontaminate, tokenise, length-filter, dedupe by normalised prompt, shuffle
    all_raw = distilled + verified_bugs + verified_opts + trace_items
    seen_p: Set[str] = set()
    final_items: List[dict] = []
    n_contam = n_len = n_dup = 0
    for it in all_raw:
        if dedup.is_contaminated(it["prompt"]):
            n_contam += 1
            continue
        # A <think> trace and a Direct anchor on the same prompt are distinct supervised examples
        # (enable_thinking=True vs False), so the duplicate key is (prompt, mode).
        h = hashlib.sha256((_norm_text(it["prompt"]) + ("|direct" if it.get("is_direct") else "|think")).encode()).hexdigest()
        if h in seen_p:
            n_dup += 1
            continue
        n_tok = tok.count_item(it)
        if n_tok < args.min_tokens or n_tok > args.max_tokens:
            n_len += 1
            continue
        it["tokens"] = n_tok
        seen_p.add(h)
        final_items.append(it)
    rng.shuffle(final_items)
    print(f"[filter] kept {len(final_items)} (contaminated {n_contam}, dup {n_dup}, length {n_len})", flush=True)

    items_2k = [x for x in final_items if x["tokens"] <= 2048]
    items_4k = [x for x in final_items if x["tokens"] <= 4096]

    # Stage 1B curation (runpod_v3_train.py): drop short synthetic <think> rows, 2x direct anchors
    curated: List[dict] = []
    dropped_short = 0
    for r in items_4k:
        is_dir = bool(r.get("is_direct")) or not bool(r.get("reasoning"))
        if not is_dir and len(r.get("reasoning") or "") < 550:
            dropped_short += 1
            continue
        curated.append(r)
        if r.get("bucket") == "bucket3_direct_code":
            curated.append(r)

    def _dump(path: Path, rows: List[dict]) -> None:
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _dump(out_dir / "sft_train.jsonl", final_items)
    _dump(out_dir / "sft_train_2k.jsonl", items_2k)
    _dump(out_dir / "sft_train_4k.jsonl", items_4k)
    _dump(out_dir / "sft_train_4k_curated.jsonl", curated)

    toks_sorted = sorted(x["tokens"] for x in final_items)

    def _pct(p: float) -> int:
        return toks_sorted[min(len(toks_sorted) - 1, int(len(toks_sorted) * p))] if toks_sorted else 0

    buckets: Dict[str, int] = {}
    sources: Dict[str, int] = {}
    for x in final_items:
        buckets[x["bucket"]] = buckets.get(x["bucket"], 0) + 1
        s = x["source"].split(":")[0]
        sources[s] = sources.get(s, 0) + 1
    manifest = {
        "total_items": len(final_items),
        "items_le_2048": len(items_2k),
        "items_le_4096": len(items_4k),
        "items_4k_curated": len(curated),
        "curated_dropped_short_think": dropped_short,
        "direct_items": sum(1 for x in final_items if x.get("is_direct")),
        "think_items": sum(1 for x in final_items if not x.get("is_direct")),
        "direct_anchors_bucket3_direct_code": buckets.get("bucket3_direct_code", 0),
        "buckets": buckets,
        "sources": sources,
        "dedup": {"benchmark_strings": dedup.n_loaded, "ngrams": len(dedup.ngram_index), "contaminated_dropped": n_contam},
        "tokens_p50": _pct(0.50),
        "tokens_p90": _pct(0.90),
        "tokens_p99": _pct(0.99),
        "tokens_max": toks_sorted[-1] if toks_sorted else 0,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[done] manifest:\n{json.dumps(manifest, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
