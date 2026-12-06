#!/usr/bin/env python3
"""Re-score this study's reference-suite outputs under the released model card's scoring rule (max_tokens 28,672 on the
reasoning suites, stop-only grading: a completion that ran past the cap counts as wrong), and score them on the scorecard's
own problem subsets (its stratified 60 LiveCodeBench v6 problems and its 33 "DSV4.1" hard problems, both subsets of the
175-problem LiveCodeBench v6 file this study ran in full).  Read-only over the per-item records
<bench>/<arm>/ref_suites/<suite>_<arm>.jsonl (fields passed / tokens / finish / question_id); nothing is regenerated.

What it answers (the user's question of 2026-12-05, "how are we getting different numbers than this"): how many of our
correct answers the card's cap would have discarded, what our arms score on exactly the card's problems, and the paired
wins / losses of each arm against stock on the same items at both caps.  Only the cap and the problem subsets are applied;
the card's other settings (temperature 0.6, FP8 weights with an FP8 KV cache, the released adapter) are not re-scoring
operations -- they are what scripts/study/author_protocol.sh runs.

    scripts/study/rescore_author_cap.py [--bench DIR] [--arms stock,loop_t2,...] [--cap 28672] [--out FILE]

Writes <bench>/author_protocol/rescore_bf16_arms.json (rendered by scripts/make_results.py) and prints the tables.  The
60-problem subset is drawn exactly as the author's harness draws it (random.Random(42), buckets by difficulty in sorted
order, round(60 * bucket / 175) each) and, when <bench>/author_protocol/prepare.json exists (written by the harness's own
loader through bench/author_protocol.py --prepare), the drawn ids are checked against it."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "third_party" / "loopedqwen"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
import scripts.vllm_eval_v4_six_arm as V4  # noqa: E402  (DSV41_ALL33_IDS)

DEFAULT_ARMS = ("stock", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3", "glm_t2")
SUITES = ("aime_2024_official", "aime_2025_official", "livecodebench_v6_full", "humaneval_plus_think", "mbpp_plus_think",
          "humanevalfix_think", "mmlu_pro_500", "humaneval_plus_direct", "mbpp_plus_direct")
LCB = "livecodebench_v6_full"


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_rows(bench: Path, arm: str, suite: str) -> Optional[List[dict]]:
    f = bench / arm / "ref_suites" / f"{suite}_{arm}.jsonl"
    if not f.is_file():
        return None
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()]


def ok(r: dict) -> bool:
    return bool(r["passed"])


def ok_cap(r: dict, cap: int) -> bool:
    return bool(r["passed"]) and int(r["tokens"]) <= cap and r.get("finish") == "stop"


def stats(rows: Sequence[dict], cap: int) -> Dict[str, Any]:
    n = len(rows)
    p = sum(ok(r) for r in rows)
    over = [r for r in rows if int(r["tokens"]) > cap]
    resc = sum(ok_cap(r, cap) for r in rows)
    return {"n": n, "passed": p, "acc_pct": round(100.0 * p / max(1, n), 2), "over_cap": len(over), "passed_over_cap": sum(ok(r) for r in over),
            "length_truncated": sum(1 for r in rows if r.get("finish") == "length"), "rescored_passed": resc,
            "rescored_acc_pct": round(100.0 * resc / max(1, n), 2), "mean_tokens": round(sum(int(r["tokens"]) for r in rows) / max(1, n), 1),
            "mean_tokens_capped": round(sum(min(int(r["tokens"]), cap) for r in rows) / max(1, n), 1)}


def paired(a: Sequence[dict], b: Sequence[dict], cap: int) -> Dict[str, int]:
    w = sum(ok(x) and not ok(y) for x, y in zip(a, b)); l = sum(ok(y) and not ok(x) for x, y in zip(a, b))
    wc = sum(ok_cap(x, cap) and not ok_cap(y, cap) for x, y in zip(a, b)); lc = sum(ok_cap(y, cap) and not ok_cap(x, cap) for x, y in zip(a, b))
    return {"wins": w, "losses": l, "wins_cap": wc, "losses_cap": lc}


def stratified_60(lcb_all: List[dict]) -> List[str]:
    """The harness's draw (vllm_eval_v4_six_arm.load_all_v4_suites, '3. LiveCodeBench v6 stratified 60'), line for line."""
    rng = random.Random(42)
    by_diff: Dict[str, list] = {}
    for row in lcb_all:
        by_diff.setdefault(str(row.get("difficulty", "medium")).lower(), []).append(row)
    sel: List[dict] = []
    for _, rows in sorted(by_diff.items()):
        rc = list(rows)
        rng.shuffle(rc)
        take = max(1, round(60 * len(rc) / len(lcb_all)))
        sel.extend(rc[:take])
    return [str(r["question_id"]) for r in sel[:60]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="/dev/shm/bench/adapter_study")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--cap", type=int, default=28672)
    ap.add_argument("--lcb-file", default=str(VENDOR / "data" / "public_benchmarks" / "test6.jsonl"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    bench = Path(args.bench)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    cap = args.cap
    out_path = Path(args.out) if args.out else bench / "author_protocol" / "rescore_bf16_arms.json"
    res: Dict[str, Any] = {"utc": utcnow(), "cap": cap, "arms": arms, "bench": str(bench), "lcb_file": args.lcb_file,
                           "rule": "an item counts only if passed and tokens <= cap and finish == stop (the card's stop-only grading at its cap)",
                           "caveat": "re-scoring applies the card's cap and problem subsets to this study's outputs (temperature 1.0, BF16 weights and KV "
                                     "cache, this study's adapters); it does not change the sampling, the precision or the adapter. The pass flag is the "
                                     "harness's own (execution / regex); the report's AIME and MMLU-Pro numbers are the LLM-read verdicts, which differ "
                                     "from the regex flag on a few MMLU-Pro items",
                           "suites": {}, "paired_vs_stock": {}}
    rows_by: Dict[str, Dict[str, List[dict]]] = {}
    print(f"{'suite':24s} {'arm':10s} {'n':>4s} {'pass':>5s} {'acc':>7s} {'>cap':>5s} {'ok>cap':>6s} {'trunc':>5s} {'rescored':>8s} {'acc_cap':>7s} {'mean_tok':>8s}")
    for suite in SUITES:
        res["suites"][suite] = {}
        for arm in arms:
            rows = load_rows(bench, arm, suite)
            if rows is None:
                continue
            rows_by.setdefault(suite, {})[arm] = rows
            s = stats(rows, cap)
            res["suites"][suite][arm] = s
            print(f"{suite:24s} {arm:10s} {s['n']:4d} {s['passed']:5d} {s['acc_pct']:7.2f} {s['over_cap']:5d} {s['passed_over_cap']:6d} {s['length_truncated']:5d} "
                  f"{s['rescored_passed']:8d} {s['rescored_acc_pct']:7.2f} {s['mean_tokens']:8.0f}")
        st = rows_by.get(suite, {}).get("stock")
        if st:
            by_q = {str(r["question_id"]): r for r in st}
            res["paired_vs_stock"][suite] = {}
            for arm, rows in rows_by[suite].items():
                if arm == "stock":
                    continue
                d = {str(r["question_id"]): r for r in rows}
                qs = [q for q in by_q if q in d]
                res["paired_vs_stock"][suite][arm] = {**paired([d[q] for q in qs], [by_q[q] for q in qs], cap), "n": len(qs)}
    # the card's LiveCodeBench subsets
    lcb_file = Path(args.lcb_file)
    if lcb_file.is_file() and LCB in rows_by:
        lcb_all = [json.loads(l) for l in lcb_file.read_text().splitlines() if l.strip()]
        diff = {str(r["question_id"]): str(r.get("difficulty", "")).lower() for r in lcb_all}
        ids60 = stratified_60(lcb_all)
        check = None
        prep = bench / "author_protocol" / "prepare.json"
        if prep.is_file():
            harness_ids = json.loads(prep.read_text())["suites"]["livecodebench_v6"].get("ids")
            check = (harness_ids == ids60) if harness_ids is not None else None
        subsets = {"lcb60": ("the card's stratified 60", ids60), "hard33": ("the card's DSV4.1 hard 33", [q for q in V4.DSV41_ALL33_IDS])}
        for key, (label, ids) in subsets.items():
            block: Dict[str, Any] = {"label": label, "n": len(ids), "ids": ids, "ids_match_harness": check if key == "lcb60" else None,
                                     "difficulty": {d: sum(1 for q in ids if diff.get(q) == d) for d in ("easy", "medium", "hard")},
                                     "file_difficulty": {d: sum(1 for v in diff.values() if v == d) for d in ("easy", "medium", "hard")},
                                     "file_n": len(lcb_all), "per_arm": {}, "paired_vs_stock": {}}
            print(f"\n== {label}: {len(ids)} of the {len(lcb_all)} problems, difficulty {block['difficulty']}" + (f"; ids match the harness's draw: {check}" if key == "lcb60" else ""))
            print(f"{'arm':10s} {'pass':>4s} {'acc':>6s} {'rescored':>8s} {'acc_cap':>7s} {'>cap':>4s} {'trunc':>5s} {'mean_tok':>8s}  easy/medium/hard passes")
            sel_rows: Dict[str, List[dict]] = {}
            for arm, rows in rows_by[LCB].items():
                d = {str(r["question_id"]): r for r in rows}
                got = [d[q] for q in ids if q in d]
                if len(got) != len(ids):
                    continue
                sel_rows[arm] = got
                s = stats(got, cap)
                s["passes_by_difficulty"] = {k: sum(ok(r) for r in got if diff.get(str(r["question_id"])) == k) for k in ("easy", "medium", "hard")}
                block["per_arm"][arm] = s
                pbd = s["passes_by_difficulty"]
                print(f"{arm:10s} {s['passed']:4d} {s['acc_pct']:6.1f} {s['rescored_passed']:8d} {s['rescored_acc_pct']:7.1f} {s['over_cap']:4d} {s['length_truncated']:5d} {s['mean_tokens']:8.0f}  {pbd['easy']}/{pbd['medium']}/{pbd['hard']}")
            if "stock" in sel_rows:
                for arm, got in sel_rows.items():
                    if arm != "stock":
                        block["paired_vs_stock"][arm] = paired(got, sel_rows["stock"], cap)
                print("paired vs stock: " + "; ".join(f"{a} +{p['wins']}/-{p['losses']} (cap +{p['wins_cap']}/-{p['losses_cap']})" for a, p in block["paired_vs_stock"].items()))
            res[key] = block
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
