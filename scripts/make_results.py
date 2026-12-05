#!/usr/bin/env python3
"""Build results/RESULTS.md, results/chart.png and results/raw/ for the LLM-graded three-adapter study.

    /opt/vllm/bin/python scripts/make_results.py [--bench /dev/shm/bench/adapter_study] [--runs /dev/shm/runs/adapter_study]
        [--data /dev/shm/data/v3_teacher] [--logs /dev/shm/logs/adapter_study] [--parity /dev/shm/bench/parity] [--out results]

Reads only files the harnesses wrote -- the `*.summary.json` of bench/gpqa_diamond.py, bench/healthbench_pro.py,
bench/ref_suites.py and bench/automationbench.sh, the `*.llm_summary.json` of bench/llm_answer_grade.py (LLM-read
final answers for GPQA / MMLU-Pro / AIME), each adapter's trainer logs (`train.jsonl`, `val.jsonl`, `rlvr_train.jsonl`,
`judge_summary.json`), the data manifests and the parity probe summary -- and never recomputes a score.  For the
answer-matched suites the reported score is the LLM-read accuracy; the regex accuracy and the agreement between the
two readers are shown beside it, and a suite whose LLM grade is missing is flagged (regex only) rather than silently
reported.  Arms or suites without a summary render as "—"; a summary whose item count differs from the full suite is
flagged (⚠) under "Completeness".  Raw summaries and training logs are copied under results/raw/.  Directories named
smoke* / run1_* / _* under the bench root are never read.  results/NOTES.md, when present, is appended verbatim.

Chart: a scorecard in the style of the reference repo's assets/charts/01_hero_benchmark_comparison.png (one row per
benchmark: stock / 2-pass / 3-pass bars, the control arm in the baseline column, average tokens and a gain pill), built
as SVG and rasterised with rsvg-convert (apt-get install -y librsvg2-bin).  `--demo-layout` renders chart_demo.{svg,png}
from synthetic numbers (never chart.png, never RESULTS.md).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

ARMS: List[Tuple[str, str]] = [
    ("stock", "stock (1x)"),
    ("loop_t2", "2x"),
    ("loop_t3", "3x"),
    ("control_t1", "control (1x LoRA)"),
]
ARM_SPEC = {"stock": ("stock", 1), "loop_t2": ("looped", 2), "loop_t3": ("looped", 3), "control_t1": ("control", 1)}
# benchmark arm tag -> training directory name under --runs
ARM_ADAPTER = {"control_t1": "control", "loop_t2": "loop_t2", "loop_t3": "loop_t3"}
ADAPTERS: List[Tuple[str, str]] = [("control", "control (d=1 LoRA)"), ("loop_t2", "looped T=2"), ("loop_t3", "looped T=3")]
OWN_DEPTH = {"control": "nll_d1", "loop_t2": "nll_t2", "loop_t3": "nll_t3"}
OWN_DEPTH_LABEL = {"control": "d=1", "loop_t2": "T=2", "loop_t3": "T=3"}
LLM_READ_SUITES = ("gpqa_diamond", "mmlu_pro_500", "aime_2024_official", "aime_2025_official")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import JUDGE_EFFORT, JUDGE_LABEL, JUDGE_MODEL, JUDGE_PROVIDER, JUDGE_SHORT  # noqa: E402  (the pinned teacher / judge / grader)

# (suite key, short label, protocol note).  Keys are the `suite` strings the harnesses write.
CHART_BENCHMARKS: List[Tuple[str, str, str]] = [
    ("gpqa_diamond", "GPQA Diamond", "198 Q, thinking xhigh, 32k cap, final answer read by the LLM grader"),
    ("healthbench_professional", "HealthBench Professional †", "525 examples, thinking high, 16k cap, LLM rubric grader (non-official)"),
    ("automationbench_public", "AutomationBench (public) ‡", "600 tasks, api toolset, xhigh, step cap 50, unseeded sampling"),
]
# Reference suites: "{cap}" is filled from each suite's summary (`max_tokens`).
REF_SUITES: List[Tuple[str, str, str]] = [
    ("humaneval_plus_direct", "HumanEval+ (direct)", "greedy, no thinking, {cap} cap, execution"),
    ("mbpp_plus_direct", "MBPP+ (direct)", "greedy, no thinking, {cap} cap, execution"),
    ("humaneval_plus_think", "HumanEval+ (think)", "thinking xhigh, {cap} cap, execution"),
    ("mbpp_plus_think", "MBPP+ (think)", "thinking xhigh, {cap} cap, execution"),
    ("humanevalfix_think", "HumanEvalFix (think)", "thinking xhigh, {cap} cap, execution"),
    ("mmlu_pro_500", "MMLU-Pro (500)", "thinking xhigh, {cap} cap, final letter read by the LLM grader"),
    ("livecodebench_v6_full", "LiveCodeBench v6", "thinking xhigh, {cap} cap, execution"),
    ("aime_2024_official", "AIME 2024", "thinking xhigh, {cap} cap, 1 trial, final integer read by the LLM grader"),
    ("aime_2025_official", "AIME 2025", "thinking xhigh, {cap} cap, 1 trial, final integer read by the LLM grader"),
]
EXPECTED_N: Dict[str, int] = {
    "gpqa_diamond": 198, "healthbench_professional": 525, "automationbench_public": 600,
    "humaneval_plus_direct": 164, "mbpp_plus_direct": 378, "humaneval_plus_think": 164, "mbpp_plus_think": 378,
    "humanevalfix_think": 164, "mmlu_pro_500": 500, "livecodebench_v6_full": 175,
    "aime_2024_official": 30, "aime_2025_official": 30,
}
SKIP_DIR_PREFIXES = ("smoke", "run1_", "_")   # smoke tests, superseded runs kept for the record, caches

# Recipe stages per adapter (settings copied from scripts/run_v3_recipe.sh; the per-adapter flag is the only difference).
# kind: looped | control | rlvr;  start: first (zero-initialised adapter, step-0 row = stock) | warm (previous adapter).
S1A = "seq 2048, 600 steps, LR 3e-5 gates / 1e-5 LoRA, lam_kl 0.15 (direct), lam_mtp 0.15, lam_dflash 0.02"
S1B = "seq 4096, 600 steps, LR 2e-5 / 7e-6, lam_kl 0.20 (all), effort buckets; resumes the 2k ckpt_600"
S2 = "480 prompts x G=6 rollouts, LLM judge = reward, 250 GSPO steps, LR 1.2e-5 / 4e-6, eps_clip 0.20, beta_ref 0.04, lam_kl 0.20, lam_mtp 0.12; resumes the 4k ckpt_600"
SG = "seq 4096, 200 steps, LR 2e-5 / 7e-6, lam_stop 0.50; resumes Stage 2 ckpt_final -> FINAL adapter"
STAGES: Dict[str, List[Tuple[str, str, str, str, str]]] = {
    "control": [("control_t1_2k", "Control 1A", S1A + "; --train-control-t1", "control", "first"),
                ("control_t1_4k", "Control 1B", S1B + "; --train-control-t1", "control", "warm"),
                ("stage2_rlvr", "Control Stage 2", S2 + "; --policy-control-t1 (T=1 policy)", "rlvr", "warm"),
                ("v31_stopguard", "Control stop-guard", SG + "; --train-control-t1", "control", "warm")],
    "loop_t2": [("stage1a_2k", "T=2 Stage 1A", S1A + "; --force-passes 2", "looped", "first"),
                ("stage1b_4k", "T=2 Stage 1B", S1B + "; --force-passes 2", "looped", "warm"),
                ("stage2_rlvr", "T=2 Stage 2", S2 + "; --t2-prob 1.0 (all groups T=2)", "rlvr", "warm"),
                ("v31_stopguard", "T=2 stop-guard", SG + "; --force-passes 2", "looped", "warm")],
    "loop_t3": [("stage1a_2k", "T=3 Stage 1A", S1A + "; --force-passes 3", "looped", "first"),
                ("stage1b_4k", "T=3 Stage 1B", S1B + "; --force-passes 3", "looped", "warm"),
                ("stage2_rlvr", "T=3 Stage 2", S2 + "; --t2-prob 0.0 (all groups T=3)", "rlvr", "warm"),
                ("v31_stopguard", "T=3 stop-guard", SG + "; --force-passes 3", "looped", "warm")],
}

NOT_RUN_FALLBACK = """\
* VideoIndex v1.1 — removed from scope by the user (data deleted).
* DeepSWE v1.1, Terminal-Bench 4.1, NL2Repo, APEX-Agents v1.1 — need Docker/container sandboxes this
  unprivileged container cannot run.
* Work360, AA-Briefcase Elo, FrontierCode-AA 2.0, Chartography, AutomationBench-AA — private harnesses
  / gated; not reproducible outside their owners. (Public AutomationBench is the substitute.)
* HealthBench Professional is run with a non-official grader (Qwen3.8-Max over the published rubric)."""


def read_jsonl(path: Path) -> List[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):   # not splitlines(): U+2028 inside strings
        if line.strip():
            rows.append(json.loads(line))
    return rows


def read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"[results] WARNING: unreadable {path}: {e}")
        return None


def fmt(v: Optional[float], nd: int = 1) -> str:
    return "—" if v is None else f"{float(v):.{nd}f}"


def nfmt(v) -> str:
    """Thousands-separated integer, or '?' when the value is missing / not a number."""
    try:
        return f"{int(v):,}"
    except (TypeError, ValueError):
        return "?"


def fmt_cap(v: Optional[float]) -> str:
    if v is None:
        return "?"
    v = float(v)
    return f"{v / 1024:.0f}k" if v >= 1024 and v % 1024 == 0 else f"{v:,.0f}"


def md_table(header: Sequence[str], rows: Sequence[Sequence[str]], align: Optional[Sequence[str]] = None) -> str:
    align = align or (["---"] + ["---:"] * (len(header) - 1))
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- summaries
def load_summaries(bench: Path, arms: Sequence[str]) -> Tuple[Dict[Tuple[str, str], dict], List[str]]:
    """(suite, arm) -> summary.  For the answer-matched suites the sibling `.llm_summary.json` replaces the regex
    accuracy (kept as `acc_pct_regex`).  Duplicates: complete beats incomplete, then newest.  Returns the summaries
    and the completeness / protocol problems for the report."""
    found: Dict[Tuple[str, str], dict] = {}
    problems: List[str] = []
    if not bench.is_dir():
        print(f"[results] WARNING: bench dir {bench} does not exist")
        return found, problems
    for p in sorted(bench.rglob("*.summary.json")):
        rel = p.relative_to(bench).parts
        if any(part.startswith(SKIP_DIR_PREFIXES) for part in rel[:-1]):
            continue
        s = read_json(p)
        if s is None:
            continue
        stem = p.name[: -len(".summary.json")]
        arm = s.get("arm") or next((a for a in arms if stem.endswith("_" + a)), None)
        if arm not in arms:
            print(f"[results] skipping {p} (arm {arm!r} not in {list(arms)})")
            continue
        suite = s.get("suite") or stem[: -(len(arm) + 1)]
        if s.get("acc_pct") is None and s.get("score_pct") is None:
            print(f"[results] WARNING: {p} has neither acc_pct nor score_pct -- skipped")
            continue
        want = EXPECTED_N.get(suite)
        s["_path"] = str(p)
        s["_complete"] = want is None or int(s.get("n") or 0) == want
        s["_llm"] = None
        if suite in LLM_READ_SUITES:
            kp = p.with_name(stem + ".llm_summary.json")
            k = read_json(kp) if kp.is_file() else None
            if k is not None:
                if int(k.get("n") or -1) != int(s.get("n") or -2):
                    problems.append(f"`{suite}` / `{arm}`: the LLM grade covers {k.get('n')} rows but the generation summary has {s.get('n')} (`{kp}`)")
                s["acc_pct_regex"] = float(s["acc_pct"])
                s["acc_pct"] = float(k["llm_acc_pct"])
                s["_llm"] = k
                s["_llm_path"] = str(kp)
                g = k.get("grader") or {}
                if g.get("model") != JUDGE_MODEL or g.get("effort") != "max":
                    problems.append(f"`{suite}` / `{arm}`: LLM grade made with {g} (protocol: {JUDGE_MODEL}, effort max)")
            else:
                s["acc_pct_regex"] = float(s["acc_pct"])
                problems.append(f"`{suite}` / `{arm}`: **regex score only** -- the LLM-read grade (`{kp.name}`) is missing")
        if suite == "healthbench_professional":
            grader = str(s.get("grader") or "")
            if JUDGE_MODEL not in grader:
                problems.append(f"`{suite}` / `{arm}`: graded by `{grader[:80]}` instead of the protocol's LLM grader")
        key = (suite, arm)
        if key in found:
            prev = found[key]
            keep_new = (s["_complete"], p.stat().st_mtime) >= (prev["_complete"], Path(prev["_path"]).stat().st_mtime)
            print(f"[results] WARNING: duplicate summary for {key}: {p} and {prev['_path']}; keeping {'the new one' if keep_new else 'the previous one'}")
            if not keep_new:
                continue
        found[key] = s
    for (suite, arm), s in sorted(found.items()):
        if not s["_complete"]:
            problems.append(f"`{suite}` / `{arm}`: {s.get('n')} items scored, the full suite has {EXPECTED_N[suite]} (`{s['_path']}`)")
    for suite in sorted({k[0] for k in found}):
        ns = {arm: found[(suite, arm)].get("n") for arm in arms if (suite, arm) in found}
        if len(set(ns.values())) > 1:
            problems.append(f"`{suite}`: item counts differ across arms: " + ", ".join(f"{a} {n}" for a, n in ns.items()))
    return found, problems


def score_of(s: Optional[dict]) -> Optional[float]:
    if s is None:
        return None
    v = s.get("acc_pct", s.get("score_pct"))
    return None if v is None else float(v)


def benchmark_rows(summaries: Dict[Tuple[str, str], dict]) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    known = {k for k, _, _ in CHART_BENCHMARKS + REF_SUITES}
    extra = sorted({suite for (suite, _arm) in summaries} - known)
    refs = []
    for suite, label, note in REF_SUITES:
        caps = sorted({s.get("max_tokens") for (su, _a), s in summaries.items() if su == suite and s.get("max_tokens") is not None})
        cap_txt = "/".join(fmt_cap(c) for c in caps) if caps else "?"
        if len(caps) > 1:
            print(f"[results] WARNING: {suite}: arms were run with different max_tokens {caps}")
        refs.append((suite, label, note.replace("{cap}", cap_txt)))
    refs += [(k, k, "see summary") for k in extra]
    if extra:
        print(f"[results] note: suites without a display label (shown by key): {extra}")
    return list(CHART_BENCHMARKS), refs


# ----------------------------------------------------------------------------- training
def stage_summary(d: Path, kind: str) -> dict:
    info: dict = {"exists": d.is_dir()}
    if not d.is_dir():
        return info
    ckpts = sorted(p.name for p in d.glob("ckpt_*.safetensors"))
    if d.name == "stage2_rlvr":
        ckpts = [c for c in ckpts if not c.startswith("ckpt_600")]   # the SFT input copied into the Stage 2 directory
    info["ckpts"] = ckpts
    train = d / ("rlvr_train.jsonl" if kind == "rlvr" else "train.jsonl")
    if train.is_file():
        rows = read_jsonl(train)
        if rows:
            info["train_log"] = train.name
            info["steps"] = int(rows[-1].get("step", len(rows) - 1)) + 1
            losses = [float(r["loss"]) for r in rows[-20:] if r.get("loss") is not None]
            info["loss_last20"] = statistics.fmean(losses) if losses else None
            gn = [float(r["grad_norm"]) for r in rows if r.get("grad_norm") is not None]
            info["grad_norm_max"] = max(gn) if gn else None
            pk = [float(r.get("peak_gb") or 0.0) for r in rows]
            info["peak_gb"] = max(pk) if pk else None
            if kind == "rlvr":
                kl = [float(r["kl"]) for r in rows[-20:] if r.get("kl") is not None]
                info["kl_last20"] = statistics.fmean(kl) if kl else None
                info["nonfinite_steps"] = [r.get("step") for r in rows if r.get("loss") is not None and not abs(float(r["loss"])) < float("inf")]
    val = d / "val.jsonl"
    if val.is_file() and kind in ("looped", "control"):
        vrows = read_jsonl(val)
        if vrows:
            info["val_first"], info["val_last"], info["val_tokens"] = vrows[0], vrows[-1], vrows[-1].get("tokens")
    roll = d / "rollouts_verified.jsonl"
    if roll.is_file():
        rows = read_jsonl(roll)
        advs = [float(r["adv"]) for r in rows if r.get("adv") is not None]
        ts = sorted({int(r.get("T", 0)) for r in rows})
        info["rollouts"] = (len(rows), sum(1 for a in advs if a > 0), sum(1 for a in advs if a < 0), ts)
    js = d / "judge_summary.json"
    if js.is_file():
        info["judge"] = read_json(js)
    return info


def ordering_lines(runs: Path) -> List[str]:
    """Held-out NLL ordering (plan: 3x < 2x < control < stock) at matched budgets.  The 2k held-out set is shared
    by the first stages (their step-0 row is the stock model); the 4k set is shared by the 4k stages and the
    stop-guard.  Each adapter is read at its own depth."""
    def last(adapter: str, stage: str) -> Optional[dict]:
        p = runs / adapter / stage / "val.jsonl"
        if not p.is_file():
            return None
        r = read_jsonl(p)
        return r[-1] if r else None

    def first(adapter: str, stage: str) -> Optional[dict]:
        p = runs / adapter / stage / "val.jsonl"
        if not p.is_file():
            return None
        r = read_jsonl(p)
        return r[0] if r else None

    out = []
    sets = [("2k held-out set after Stage 1A (600 steps)", {"control": "control_t1_2k", "loop_t2": "stage1a_2k", "loop_t3": "stage1a_2k"}, True),
            ("4k held-out set after Stage 1B (1,200 SFT steps)", {"control": "control_t1_4k", "loop_t2": "stage1b_4k", "loop_t3": "stage1b_4k"}, False),
            ("4k held-out set after the stop-guard (FINAL adapters, 1,650 steps)", {"control": "v31_stopguard", "loop_t2": "v31_stopguard", "loop_t3": "v31_stopguard"}, False)]
    for label, stages, with_stock in sets:
        vals = {}
        for a, st in stages.items():
            r = last(a, st)
            if r is not None:
                vals[a] = (float(r[OWN_DEPTH[a]]), int(r["step"]))
        if len(vals) < 3:
            continue
        t3, t2, ctrl = vals["loop_t3"][0], vals["loop_t2"][0], vals["control"][0]
        txt = f"T=3 {t3:.5f} < T=2 {t2:.5f} < control {ctrl:.5f}"
        if with_stock:
            f0 = first("loop_t2", "stage1a_2k") or first("control", "control_t1_2k")
            if f0 is not None:
                stock = float(f0["nll_d1"])
                ok = t3 < t2 < ctrl < stock
                txt += f" < stock {stock:.5f}"
            else:
                ok = t3 < t2 < ctrl
        else:
            ok = t3 < t2 < ctrl
        out.append(f"* {label} (steps {', '.join(f'{a} {v[1]}' for a, v in vals.items())}): {txt} — **{'satisfied' if ok else 'NOT satisfied'}**")
    return out


def training_section(runs: Path, logs: Path) -> str:
    lines = []
    counts = {}
    for adapter, _lab in ADAPTERS:
        for log in sorted((logs / adapter).glob("*_r0.log")) if (logs / adapter).is_dir() else []:
            m = re.search(r"([\d,]+) trainable params", log.read_text(errors="replace"))
            if m:
                counts[adapter] = m.group(1)
                break
    lines.append("Three adapters, one per arm, trained with the **same** recipe (`scripts/run_v3_recipe.sh`, driven by `scripts/run_adapter_study.sh`): "
                 "Stage 1A (600 steps) → Stage 1B (600) → Stage 2 GSPO RL on LLM-judged rollouts (250) → v3.1 stop-guard (200) = 1,650 optimizer "
                 "steps each, identical data, learning rates, loss weights, seeds and caps. The only differences are the depth flags in the table. "
                 "Trainable parameters per adapter (trainer banner): " + (", ".join(f"{a} {c}" for a, c in counts.items()) if counts else "not found in the logs at render time") + ".")
    lines.append("")
    rows = []
    for adapter, _lab in ADAPTERS:
        for stage, label, meta, kind, start in STAGES[adapter]:
            s = stage_summary(runs / adapter / stage, kind)
            if not s["exists"]:
                rows.append([label, meta, "not run", "—", "—", "—", "—", "—", "—"])
                continue
            v0, vl = s.get("val_first") or {}, s.get("val_last") or {}
            steps = str(s["steps"]) if s.get("steps") else ("rollouts only" if s.get("rollouts") else "—")
            loss = fmt(s.get("loss_last20"), 4)
            if kind == "rlvr" and s.get("kl_last20") is not None:
                loss += f" (kl {s['kl_last20']:.4f})"
            ref = fmt(v0.get("nll_d1"), 5) + (" (stock)" if (start == "first" and v0) else "")
            if kind == "rlvr":
                rows.append([label, meta, steps, loss, "—", "—", "—", "—", "—"])
            elif kind == "control":
                rows.append([label, meta, steps, loss, ref, fmt(vl.get("nll_d1"), 5), "—", "—", fmt(vl.get("nll_d1"), 5)])
            else:
                rows.append([label, meta, steps, loss, ref, fmt(vl.get("nll_d1"), 5), fmt(vl.get("nll_t2"), 5), fmt(vl.get("nll_t3"), 5), fmt(vl.get(OWN_DEPTH[adapter]), 5)])
    lines.append(md_table(["stage", "recipe settings", "steps done", "train loss (last 20)", "val nll d=1 at step 0", "val nll d=1", "val nll T=2", "val nll T=3", "val nll at own depth"],
                          rows, ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]))
    lines.append("")
    lines.append("Validation (`val.jsonl`, nats/token on 20 held-out items, every 150 steps and at the final step; last row shown). The first stages start "
                 "from the zero-initialised adapter, so their step-0 row is the **stock** model on the 2k held-out set; the 4k stages and the stop-guard are "
                 "warm starts whose step-0 row validates the adapter they resume from, on a different (4k) held-out set. The trainer always reports d=1, T=2 "
                 "and T=3; the arm's own depth is the one it is trained and served at (the control is a single-pass model, so T=2 / T=3 are not separate "
                 "measurements and are left blank). Stage 2 has no held-out validation (GSPO on judged rollouts; `rlvr_train.jsonl`).")
    ordering = ordering_lines(runs)
    if ordering:
        lines.append("")
        lines.append("Held-out ordering asked for by the plan (3x < 2x < control < stock), each adapter at its own depth:")
        lines.append("")
        lines.extend(ordering)
    # RL rollouts + judge
    jrows = []
    for adapter, lab in ADAPTERS:
        s = stage_summary(runs / adapter / "stage2_rlvr", "rlvr")
        if not s["exists"]:
            continue
        n, pos, neg, ts = s.get("rollouts") or (None, None, None, [])
        j = s.get("judge") or {}
        api = j.get("client") or {}
        jrows.append([lab, ",".join(str(t) for t in ts) if ts else "—", f"{n:,}" if n is not None else "—", f"{pos:,}" if pos is not None else "—", f"{neg:,}" if neg is not None else "—",
                      str(j.get("graded", "—")), fmt(100 * float(j["agreement_rate"]), 1) + "%" if j.get("agreement_rate") is not None else "—",
                      str(j.get("judge_pass_exec_fail", "—")), str(j.get("judge_fail_exec_pass", "—")), str(j.get("exec_fallback", "—")), str(j.get("unparsed", "—")),
                      f"${float(api['cost_usd']):.2f}" if api.get("cost_usd") is not None else "—"])
    if jrows:
        lines.append("")
        lines.append("Stage 2 rollouts and the LLM judge (`rollouts_verified.jsonl`, `judge_summary.json`; the judge verdict is the reward, the execution verdict is logged beside it):")
        lines.append("")
        lines.append(md_table(["adapter", "rollout depth T", "GSPO trajectories", "positive adv", "negative adv", "verdicts", "judge = execution", "judge PASS / exec FAIL", "judge FAIL / exec PASS", "exec fallback", "unparsed", "judge cost"],
                              jrows, ["---"] + ["---:"] * 11))
    details = []
    for adapter, lab in ADAPTERS:
        for stage, label, _m, kind, _st in STAGES[adapter]:
            s = stage_summary(runs / adapter / stage, kind)
            if not s["exists"]:
                continue
            bits = [f"checkpoints: {', '.join(s.get('ckpts') or []) or 'none yet'}"]
            if s.get("val_tokens"):
                bits.append(f"held-out set {s['val_tokens']:,} tokens")
            if s.get("peak_gb"):
                bits.append(f"peak GPU memory {s['peak_gb']:.1f} GB")
            if s.get("grad_norm_max") is not None:
                bits.append(f"max grad-norm {s['grad_norm_max']:.2f}")
            if s.get("nonfinite_steps"):
                bits.append(f"NON-FINITE losses at steps {s['nonfinite_steps'][:5]}")
            details.append(f"* **{label}** — " + "; ".join(bits))
    if details:
        lines.append("")
        lines.extend(details)
    return "\n".join(lines)


# ----------------------------------------------------------------------------- data
def data_section(data: Path, teacher_dir: Path) -> str:
    lines = []
    tm = read_json(data / "teacher_manifest.json") if (data / "teacher_manifest.json").is_file() else (read_json(teacher_dir / "manifest.json") if (teacher_dir / "manifest.json").is_file() else None)
    if tm:
        t = tm.get("teacher") or {}
        rows = tm.get("rows_on_disk") or {}
        api = tm.get("api") or {}
        pool = tm.get("pool") or {}
        lines.append(f"Teacher: **{JUDGE_LABEL}** (`{t.get('model', JUDGE_MODEL)}` via OpenRouter, provider `{t.get('provider', JUDGE_PROVIDER)}`, "
                     f"reasoning effort `{t.get('effort', 'max')}`), `scripts/distill_teacher_traces.py`: {nfmt(rows.get('think'))} thinking traces and "
                     f"{nfmt(rows.get('direct'))} direct answers kept" + (f" over a pool of {nfmt(pool.get('total_clean_prompts'))} decontaminated prompts ({pool.get('scrubbed_contaminated')} scrubbed)" if pool.get("total_clean_prompts") else "")
                     + (f"; {nfmt(api.get('calls'))} API calls, ${float(api['cost_usd']):.2f}" if api.get("cost_usd") is not None else "")
                     + (f"; finished {tm['finished_utc']}" if tm.get("finished_utc") else "; **teacher run not finished at render time**") + ". "
                     "Every candidate was verified by execution / exact answer match and the shortest verified trace (student tokens) kept.")
    else:
        lines.append("(Teacher manifest not available at render time.)")
    man = data / "manifest.json"
    if man.is_file():
        m = read_json(man) or {}
        lines.append(f"SFT pool (`{data}`, `scripts/build_qwen4_sft_dataset.py`): {m.get('total_items', 0):,} items ({m.get('think_items', 0):,} thinking / "
                     f"{m.get('direct_items', 0):,} direct); ≤2048 tokens: {m.get('items_le_2048', 0):,} (Stage 1A); ≤4096 curated: {m.get('items_4k_curated', 0):,} "
                     f"(Stage 1B / stop-guard; {m.get('curated_dropped_short_think', 0):,} short-think items dropped); token p50/p90/p99 = "
                     f"{m.get('tokens_p50')}/{m.get('tokens_p90')}/{m.get('tokens_p99')}.")
        if m.get("buckets"):
            lines.append("Buckets: " + ", ".join(f"{k} {v:,}" for k, v in m["buckets"].items()) + ".")
        if m.get("sources"):
            srcs = m["sources"]
            teacher_n = sum(v for k, v in srcs.items() if k.startswith("teacher_distill"))
            lines.append("Sources: " + ", ".join(f"{k} {v:,}" for k, v in srcs.items()) + f". Teacher rows: {teacher_n:,}; the `v3_verified_*` items are the "
                         "recipe's programmatic verified tasks (templated bug-repair / execution-trace / optimisation items from the vendored generators; no model involved).")
        if m.get("dedup"):
            d = m["dedup"]
            lines.append(f"Contamination scrub against the eval sets: {d.get('benchmark_strings', 0):,} benchmark strings / {d.get('ngrams', 0):,} n-grams indexed, "
                         f"{d.get('contaminated_dropped')} SFT items dropped (the teacher pool had already removed the contaminated prompts).")
    else:
        lines.append(f"(SFT manifest {man} not available at render time.)")
    pool = data / "rlvr_pool.jsonl"
    if pool.is_file():
        n = sum(1 for l in pool.read_text(encoding="utf-8").split("\n") if l.strip())
        lines.append(f"RL prompt pool: {n:,} unit-tested problems (`rlvr_pool.jsonl`: prompts and tests only, no model output; shared by all arms); Stage 2 samples 480 prompts (seed 42).")
    sums = data / "SHA256SUMS"
    if sums.is_file():
        lines.append("Data file checksums (`SHA256SUMS`): " + "; ".join(f"`{l.split()[1]}` {l.split()[0][:16]}…" for l in sums.read_text().split("\n") if l.strip()) + ".")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- like-for-like evidence
def grading_agreement_rows(summaries: Dict[Tuple[str, str], dict], arms: Sequence[str]) -> List[List[str]]:
    rows = []
    for suite in LLM_READ_SUITES:
        for arm in arms:
            s = summaries.get((suite, arm))
            if not s or not s.get("_llm"):
                continue
            k = s["_llm"]
            rows.append([suite, arm, fmt(k.get("llm_acc_pct")), fmt(k.get("prog_acc_pct")), f"{k.get('agreement')}/{k.get('n')}", str(k.get("llm_no_answer")), str(k.get("no_final_section")),
                         str(k.get("unparsed_or_failed_calls")), f"${float((k.get('api') or {}).get('cost_usd', 0)):.2f}"])
    return rows


def parity_section(bench: Path, parity: Path, runs: Path, summaries: Dict[Tuple[str, str], dict], arms: Sequence[str]) -> str:
    lines = []
    # 1. trainer vs serving parity probe
    ps = read_json(parity / "summary.json") if (parity / "summary.json").is_file() else None
    if ps:
        rows = [[r["arm"], f"{r['mlx_trainer']:.5f}", f"{r['vllm_plugin']:.5f}", f"{r['diff_vllm_minus_mlx']:+.5f}"] for r in ps.get("token_weighted_nll", [])]
        lines.append(f"Trainer / serving parity (`bench/parity_probe_mlx.py`, `bench/parity_probe_vllm.py`): teacher-forced NLL (nats/token) of the trainer's "
                     f"{ps.get('held_out_items')}-item held-out set ({ps.get('supervised_tokens'):,} supervised tokens) by the MLX trainer and by the vLLM plugin on identical token ids"
                     + (" — the MLX probe reproduces the trainer's `val.jsonl` exactly." if ps.get("mlx_probe_reproduces_val_jsonl_exactly") else "."))
        lines.append("")
        lines.append(md_table(["topology", "MLX trainer", "vLLM plugin", "difference"], rows, ["---", "---:", "---:", "---:"]))
        lines.append("")
        lines.append(f"Causality: {ps.get('causality')}")
    else:
        lines.append("(Parity probe summary not available at render time.)")
    # 2. which adapter each arm served
    rows = []
    for arm in arms:
        specs = sorted({(str(s.get("mode")), str(s.get("passes")), str(s.get("ckpt"))) for (su, a), s in summaries.items() if a == arm})
        expected = "none" if arm == "stock" else str(runs / ARM_ADAPTER[arm] / "v31_stopguard" / "ckpt_200.safetensors")
        for mode, passes, ck in specs or [("—", "—", "—")]:
            ok = "—" if ck == "—" else ("yes" if ck == expected else "**NO**")
            rows.append([f"`{arm}`", mode, passes, f"`{ck}`", ok])
    lines.append("")
    lines.append("Adapter served per arm (from every summary's `mode` / `passes` / `ckpt`; expected: the arm's own `v31_stopguard/ckpt_200.safetensors`, stock none):")
    lines.append("")
    lines.append(md_table(["arm", "mode", "passes", "checkpoint", "expected"], rows, ["---", "---", "---:", "---", "---"]))
    # 3. AutomationBench servers
    rows = []
    for arm in arms:
        log = bench / arm / "automationbench" / f"serve_{arm}.log"
        if not log.is_file():
            rows.append([f"`{arm}`", "—", "—", "(no serve log)"])
            continue
        txt = log.read_text(errors="replace")
        arch = re.search(r"Resolved architecture: (\S+)", txt)
        tm = "qwen4" if "tokenizer_mode=qwen4" in txt else ("auto" if "tokenizer_mode=auto" in txt else "?")
        m = re.search(r"Loaded \S+ adapters from (\S+) \(T=(\d+), control_t1=(\w+), mode=(\w+)[^)]*cd_omega=([\d.]+)\)", txt)
        if m:
            load = f"`{Path(m.group(1)).name}`, T={m.group(2)}, control_t1={m.group(3)}, mode={m.group(4)}, cd_omega={m.group(5)}"
        elif "adapters remain zero-initialized" in txt:
            load = "**zero-initialised adapters (WARNING in log)**"
        else:
            load = "none logged"
        rows.append([f"`{arm}`", arch.group(1) if arch else "?", tm, load])
    lines.append("")
    lines.append("AutomationBench servers (from each arm's `serve_<arm>.log`):")
    lines.append("")
    lines.append(md_table(["arm", "resolved architecture", "tokenizer_mode", "adapter load reported by the plugin"], rows, ["---", "---", "---", "---"]))
    # 4. reference-suite dataset tables identical across arms
    caches = {}
    for arm in arms:
        cdir = bench / arm / "ref_suites" / "_cache"
        if cdir.is_dir():
            caches[arm] = {p.name: sha256_of(p)[:16] for p in sorted(cdir.glob("*.parquet"))}
    if caches:
        names = sorted({n for c in caches.values() for n in c})
        rows = [[f"`{n}`"] + [caches.get(a, {}).get(n, "—") for a in arms] for n in names]
        same = all(len({caches[a][n] for a in caches if n in caches[a]}) == 1 for n in names)
        lines.append("")
        lines.append(f"Reference-suite dataset tables (sha256 prefix of each arm's `_cache/*.parquet`): **{'identical across the arms present' if same else 'DIFFERENT across arms'}**.")
        lines.append("")
        lines.append(md_table(["table"] + list(arms), rows, ["---"] + ["---"] * len(arms)))
    # 5. LLM grading agreement
    grows = grading_agreement_rows(summaries, arms)
    if grows:
        lines.append("")
        lines.append("LLM-read final answers vs the regex scorer (`*.llm_summary.json`; the LLM-read accuracy is the reported score):")
        lines.append("")
        lines.append(md_table(["suite", "arm", "LLM acc %", "regex acc %", "agreement", "LLM: no answer", "no final section", "failed calls", "cost"], grows, ["---", "---"] + ["---:"] * 7))
    hb = [(a, summaries.get(("healthbench_professional", a))) for a in arms]
    if any(s for _a, s in hb):
        g = next((s for _a, s in hb if s), None)
        lines.append("")
        lines.append(f"HealthBench grader: {g.get('grader')}. Rubric calls / unparsed / re-sampled per arm: " +
                     ", ".join(f"{a} {s.get('rubric_calls')}/{s.get('unparsed_grades')}/{s.get('grader_retried_calls', '—')}" for a, s in hb if s) + ".")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- chart
SVG_W = 1060
BG_PANEL, BG_PANEL_ALT, BORDER, GRIDC = "#111A2E", "#16223B", "#28395E", "#1E2D4D"
TXT, LIGHT, SUB = "#F8FAFC", "#E2E8F0", "#CBD5E1"
C_STOCK_BAR, C_T2, C_T3, C_CTRL, C_GREEN, C_CORAL = "#475569", "#38BDF8", "#A78BFA", "#FBBF24", "#34D399", "#FB7185"
FONT_SANS = "Inter, SF Pro Display, Ubuntu Sans, Ubuntu, DejaVu Sans, Helvetica Neue, Arial, sans-serif"
FONT_MONO = "JetBrains Mono, SF Mono, Ubuntu Mono, DejaVu Sans Mono, Menlo, monospace"
CATEGORY = {
    "gpqa_diamond": "PhD science", "healthbench_professional": "Health rubric†", "automationbench_public": "Agentic tools‡",
    "humaneval_plus_direct": "No-think code", "mbpp_plus_direct": "No-think code", "humaneval_plus_think": "CoT code",
    "mbpp_plus_think": "CoT code", "humanevalfix_think": "Bug repair", "mmlu_pro_500": "Knowledge",
    "livecodebench_v6_full": "Competitive coding", "aime_2024_official": "Math", "aime_2025_official": "Math",
}


def _esc(s: str) -> str:
    import html

    return html.escape(str(s), quote=True)


def _fmt_tok(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"{v / 1000:.1f}k" if v >= 10000 else f"{v:,.0f}"


def build_scorecard_svg(rows: List[Tuple[str, str, str]], summaries: Dict[Tuple[str, str], dict], *, title: str, subtitle: str,
                        kicker: str, footer_left: str, footer_right: str, note: str) -> str:
    arms = [a for a, _ in ARMS]
    data = []
    for suite, label, _note in rows:
        vals = {a: score_of(summaries.get((suite, a))) for a in arms}
        toks = {a: (summaries.get((suite, a)) or {}).get("mean_tokens") for a in arms}
        ns = {s.get("n") for a in arms if (s := summaries.get((suite, a))) is not None}
        n = EXPECTED_N.get(suite) or (next(iter(ns)) if ns else None)
        incomplete = any(not s.get("_complete", True) for a in arms if (s := summaries.get((suite, a))) is not None)
        regex_only = suite in LLM_READ_SUITES and any(s.get("_llm") is None for a in arms if (s := summaries.get((suite, a))) is not None)
        data.append({"suite": suite, "label": label, "n": n, "vals": vals, "toks": toks, "incomplete": incomplete, "regex_only": regex_only})

    present = [v for d in data for v in d["vals"].values() if v is not None]
    vmin = 0.0 if not present else float(max(0, min(90, 10 * ((min(present) - 3) // 10))))
    vmax = 100.0
    row_h = 94
    px, py, pw = 36, 178, SVG_W - 72
    hy = py + 34
    ph = 34 + 16 + 46 + row_h * len(data) + 10
    H = py + ph + 36 + 44 + 60
    col_bench, bar_x, bar_w, col_ctrl, col_tok, col_delta = 58, 284, 262, 648, 758, 906

    def w_for(v: float) -> float:
        return max(10.0, (v - vmin) / (vmax - vmin) * bar_w)

    parts: List[str] = []
    legend = [(36, C_STOCK_BAR, TXT, "Stock Qwen4-35B-A3B (1x)"), (268, "url(#t2Grad)", TXT, "Looped (2 passes)"),
              (456, "url(#t3Grad)", TXT, "Looped (3 passes)"), (644, C_CTRL, C_CTRL, "Control: same LoRA + RL, 1 pass")]
    ly = 156
    for lx, fill, tc, lab in legend:
        stroke = ' stroke="#94A3B8" stroke-width="1"' if fill == C_STOCK_BAR else ""
        parts.append(f'<rect x="{lx}" y="{ly - 12}" width="17" height="15" rx="4" fill="{fill}"{stroke}/>')
        parts.append(f'<text x="{lx + 24}" y="{ly + 1}" font-family="{FONT_SANS}" font-size="15" font-weight="600" fill="{tc}">{_esc(lab)}</text>')
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="14" fill="{BG_PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    for x, lab, col, anchor in ((col_bench, "BENCHMARK", C_T2, "start"), (bar_x, f"ACCURACY ({vmin:.0f}%–100%)", C_T2, "start"),
                                (col_ctrl, "CONTROL", C_CTRL, "start"), (col_tok, "AVG TOKENS", C_GREEN, "start"), (col_delta + 49, "GAIN", TXT, "middle")):
        parts.append(f'<text x="{x}" y="{hy}" text-anchor="{anchor}" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" letter-spacing="1" fill="{col}">{_esc(lab)}</text>')
    parts.append(f'<line x1="{px + 18}" y1="{hy + 14}" x2="{px + pw - 18}" y2="{hy + 14}" stroke="{BORDER}" stroke-width="1.2"/>')
    tick = int(vmin) + 10
    while tick <= 100:
        gx = bar_x + w_for(tick) if tick > vmin else bar_x
        parts.append(f'<line x1="{gx:.1f}" y1="{hy + 16}" x2="{gx:.1f}" y2="{py + ph - 28}" stroke="{GRIDC}" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{gx:.1f}" y="{py + ph - 9}" text-anchor="middle" font-family="{FONT_MONO}" font-size="12" fill="{SUB}">{tick}%</text>')
        tick += 10

    for idx, d in enumerate(data):
        ry = hy + 46 + idx * row_h
        if idx > 0:
            parts.append(f'<line x1="{px + 18}" y1="{ry - 26}" x2="{px + pw - 18}" y2="{ry - 26}" stroke="{GRIDC}" stroke-width="1"/>')
        cat = CATEGORY.get(d["suite"], "")
        cat_line = f"{cat} · {d['n']} items" if d["n"] else cat
        if d["incomplete"]:
            cat_line += " · ⚠ partial run"
        if d["regex_only"]:
            cat_line += " · ⚠ regex score (LLM grade pending)"
        warn = d["incomplete"] or d["regex_only"]
        parts.append(f'<text x="{col_bench}" y="{ry + 8}" font-family="{FONT_SANS}" font-size="17" font-weight="700" fill="{TXT}">{_esc(d["label"].replace(" †", "").replace(" ‡", ""))}</text>')
        parts.append(f'<text x="{col_bench}" y="{ry + 29}" font-family="{FONT_SANS}" font-size="13.5" fill="{C_CORAL if warn else SUB}">{_esc(cat_line)}</text>')
        v = d["vals"]
        bars = [("stock", C_STOCK_BAR, LIGHT, "", ry - 14), ("loop_t2", "url(#t2Grad)", C_T2, " (2p)", ry + 4), ("loop_t3", "url(#t3Grad)", C_T3, " (3p)", ry + 22)]
        for arm, fill, tcol, tag, by in bars:
            val = v.get(arm)
            if val is None:
                parts.append(f'<text x="{bar_x}" y="{by + 12}" font-family="{FONT_MONO}" font-size="13" fill="{SUB}">— {tag.strip() or "stock"} pending</text>')
                continue
            wv = w_for(val)
            parts.append(f'<rect x="{bar_x}" y="{by}" width="{wv:.1f}" height="15" rx="4" fill="{fill}"/>')
            parts.append(f'<text x="{bar_x + wv + 8:.1f}" y="{by + 12}" font-family="{FONT_MONO}" font-size="13.5" font-weight="{700 if arm != "stock" else 600}" fill="{tcol}">{val:.1f}%{tag}</text>')
        cv = v.get("control_t1")
        if cv is not None:
            parts.append(f'<text x="{col_ctrl}" y="{ry + 8}" font-family="{FONT_MONO}" font-size="14.5" font-weight="700" fill="{C_CTRL}">{cv:.1f}%</text>')
            parts.append(f'<text x="{col_ctrl}" y="{ry + 27}" font-family="{FONT_MONO}" font-size="12.5" fill="{SUB}">{_esc(_fmt_tok(d["toks"].get("control_t1")))} tok</text>')
        else:
            parts.append(f'<text x="{col_ctrl}" y="{ry + 18}" font-family="{FONT_MONO}" font-size="15" fill="{SUB}">—</text>')
        looped = [(a, v[a]) for a in ("loop_t2", "loop_t3") if v.get(a) is not None]
        best = max(looped, key=lambda t: (t[1], t[0] == "loop_t2")) if looped else None
        st, sv = d["toks"].get("stock"), v.get("stock")
        if best and st is not None and d["toks"].get(best[0]) is not None:
            lt = d["toks"][best[0]]
            tag = "2p" if best[0] == "loop_t2" else "3p"
            parts.append(f'<text x="{col_tok}" y="{ry + 8}" font-family="{FONT_MONO}" font-size="13.5" font-weight="600" fill="{LIGHT}">{_esc(_fmt_tok(st))} → {_esc(_fmt_tok(lt))}</text>')
            pct = (lt - st) / st * 100.0 if st else 0.0
            parts.append(f'<text x="{col_tok}" y="{ry + 27}" font-family="{FONT_MONO}" font-size="13" font-weight="700" fill="{C_GREEN if pct <= 0 else C_T2}">{pct:+.0f}% tok ({tag})</text>')
        elif st is not None:
            parts.append(f'<text x="{col_tok}" y="{ry + 8}" font-family="{FONT_MONO}" font-size="13.5" font-weight="600" fill="{LIGHT}">{_esc(_fmt_tok(st))} tok</text>')
            parts.append(f'<text x="{col_tok}" y="{ry + 27}" font-family="{FONT_MONO}" font-size="12.5" fill="{SUB}">looped pending</text>')
        else:
            parts.append(f'<text x="{col_tok}" y="{ry + 18}" font-family="{FONT_MONO}" font-size="15" fill="{SUB}">—</text>')
        if best and sv is not None:
            delta = best[1] - sv
            pos = delta >= 0
            p_bg, p_fg = ("#063E31", C_GREEN) if pos else ("#2C1424", C_CORAL)
            label = f"{delta:+.1f} pts" if abs(delta) >= 0.05 else "ties"
            parts.append(f'<rect x="{col_delta}" y="{ry - 4}" width="98" height="36" rx="8" fill="{p_bg}" stroke="{p_fg}" stroke-opacity="0.7" stroke-width="1.3"/>')
            parts.append(f'<text x="{col_delta + 49}" y="{ry + 19}" text-anchor="middle" font-family="{FONT_MONO}" font-size="14" font-weight="700" fill="{p_fg}">{_esc(label)}</text>')
        else:
            parts.append(f'<rect x="{col_delta}" y="{ry - 4}" width="98" height="36" rx="8" fill="{BG_PANEL_ALT}" stroke="{BORDER}" stroke-width="1.3"/>')
            parts.append(f'<text x="{col_delta + 49}" y="{ry + 19}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13" fill="{SUB}">pending</text>')

    ny = py + ph + 12
    parts.append(f'<rect x="36" y="{ny}" width="{pw}" height="36" rx="8" fill="{BG_PANEL_ALT}" stroke="{BORDER}" stroke-width="1"/>')
    parts.append(f'<text x="54" y="{ny + 23}" font-family="{FONT_SANS}" font-size="13.5" fill="{LIGHT}">{_esc(note)}</text>')
    body = "\n".join(parts)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_W}" height="{H}" viewBox="0 0 {SVG_W} {H}">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090F1D"/><stop offset="55%" stop-color="#0E172B"/><stop offset="100%" stop-color="#091020"/>
    </linearGradient>
    <radialGradient id="topGlow" cx="18%" cy="0%" r="58%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.13"/><stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="t2Grad" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284C7"/><stop offset="100%" stop-color="#38BDF8"/></linearGradient>
    <linearGradient id="t3Grad" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#7C3AED"/><stop offset="100%" stop-color="#A78BFA"/></linearGradient>
  </defs>
  <rect width="{SVG_W}" height="{H}" fill="url(#bgGrad)"/>
  <rect width="{SVG_W}" height="{H}" fill="url(#topGlow)"/>
  <rect x="36" y="32" width="11" height="11" rx="3" fill="{C_T2}"/>
  <text x="56" y="42" font-family="{FONT_MONO}" font-size="13" font-weight="700" letter-spacing="1.4" fill="{C_T2}">{_esc(kicker)}</text>
  <text x="36" y="80" font-family="{FONT_SANS}" font-size="29" font-weight="800" fill="{TXT}" letter-spacing="-0.4">{_esc(title)}</text>
  <text x="36" y="109" font-family="{FONT_SANS}" font-size="16" font-weight="400" fill="{SUB}">{_esc(subtitle)}</text>
  <line x1="36" y1="127" x2="{SVG_W - 36}" y2="127" stroke="{BORDER}" stroke-width="1"/>
  {body}
  <line x1="36" y1="{H - 44}" x2="{SVG_W - 36}" y2="{H - 44}" stroke="{BORDER}" stroke-width="1"/>
  <text x="36" y="{H - 19}" font-family="{FONT_SANS}" font-size="13" fill="{SUB}">{_esc(footer_left)}</text>
  <text x="{SVG_W - 36}" y="{H - 19}" text-anchor="end" font-family="{FONT_MONO}" font-size="12.5" font-weight="600" fill="{C_T2}">{_esc(footer_right)}</text>
</svg>
"""


def render_chart(rows: List[Tuple[str, str, str]], summaries: Dict[Tuple[str, str], dict], out_svg: Path, out_png: Path, *, demo: bool = False) -> None:
    svg = build_scorecard_svg(
        rows, summaries,
        kicker=f"LOOPING RETROFIT ON FROZEN QWEN4-35B-A3B  ·  {JUDGE_SHORT.upper()} TEACHER + GRADER" + ("  ·  DEMO LAYOUT, SYNTHETIC NUMBERS" if demo else ""),
        title="55M-param loop adapter: stock vs 2 and 3 passes" + (" (DEMO)" if demo else ""),
        subtitle="Three matched adapters (control d=1, T=2, T=3): same SFT, RL and stop-guard; same BF16 base, sampling and caps; one engine per topology.",
        footer_left=f"† HealthBench: non-official grader ({JUDGE_SHORT})  ·  ‡ AutomationBench: public Zapier set, not AutomationBench-AA",
        footer_right=f"results/RESULTS.md  ·  commit {git_rev()}",
        note="Tokens = mean new tokens per item (stock → best looped arm); GPQA/MMLU-Pro/AIME answers read by the LLM grader; code by execution; LoopCD off (omega 0.0).",
    )
    out_svg.write_text(svg, encoding="utf-8")
    if shutil.which("rsvg-convert") is None:
        raise SystemExit("rsvg-convert not found (apt-get install -y librsvg2-bin); the SVG was written but no PNG")
    subprocess.run(["rsvg-convert", "-z", "2", str(out_svg), "-o", str(out_png)], check=True)


# ----------------------------------------------------------------------------- report
def git_rev() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def not_run_text(handoff: Path) -> str:
    """§5.5 of the handoff, verbatim (the bullet list between its heading and the next heading / rule)."""
    if handoff.is_file():
        text = handoff.read_text(encoding="utf-8")
        m = re.search(r"^### 5\.5[^\n]*\n(.*?)(?=^---|^## |^### )", text, re.S | re.M)
        if m and m.group(1).strip():
            return m.group(1).strip("\n")
        print(f"[results] WARNING: §5.5 not found in {handoff}; using the embedded copy")
    return NOT_RUN_FALLBACK


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="/dev/shm/bench/adapter_study")
    ap.add_argument("--runs", default="/dev/shm/runs/adapter_study")
    ap.add_argument("--data", default="/dev/shm/data/v3_teacher")
    ap.add_argument("--teacher-dir", default="/dev/shm/data/teacher_traces")
    ap.add_argument("--logs", default="/dev/shm/logs/adapter_study")
    ap.add_argument("--parity", default="/dev/shm/bench/parity")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--handoff", default=str(ROOT / "resume_from_here.md"), help="Handoff document whose §5.5 is quoted verbatim")
    ap.add_argument("--demo-layout", action="store_true", help="Render chart_demo.{svg,png} with SYNTHETIC numbers to check the layout (never for results)")
    args = ap.parse_args()

    bench, runs, data, logs, parity, out = Path(args.bench), Path(args.runs), Path(args.data), Path(args.logs), Path(args.parity), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [a for a, _ in ARMS]
    summaries, problems = load_summaries(bench, arms)
    chart_rows, ref_rows = benchmark_rows(summaries)
    all_rows = chart_rows + ref_rows

    if args.demo_layout:
        import random

        rng = random.Random(0)
        demo: Dict[Tuple[str, str], dict] = {}
        for suite, _l, _n in all_rows:
            base = rng.uniform(35, 92)
            for a in arms:
                demo[(suite, a)] = {"suite": suite, "arm": a, "acc_pct": round(min(100.0, base + rng.uniform(-6, 6)), 2), "_llm": {},
                                    "mean_tokens": round(rng.uniform(300, 30000), 1), "n": EXPECTED_N.get(suite, 100), "_path": "demo", "_complete": True}
        render_chart(all_rows, demo, out / "chart_demo.svg", out / "chart_demo.png", demo=True)
        print(f"[results] demo layout written to {out / 'chart_demo.png'} (synthetic numbers; no RESULTS.md, chart.png untouched)")
        return

    # ---- raw copies (summaries, LLM grade summaries, training logs, judge summaries, manifests, parity)
    raw = out / "raw"
    for (suite, arm), s in sorted(summaries.items()):
        dst = raw / arm / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
        if s.get("_llm_path"):
            shutil.copy2(s["_llm_path"], dst.parent / Path(s["_llm_path"]).name)
    for adapter, _lab in ADAPTERS:
        for stage, _l, _m, _k, _st in STAGES[adapter]:
            sd = runs / adapter / stage
            if not sd.is_dir():
                continue
            for name in ("train.jsonl", "val.jsonl", "rlvr_train.jsonl", "judge_summary.json"):
                src = sd / name
                if src.is_file():
                    dst = raw / "training" / adapter / stage / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            for meta in sorted(sd.glob("ckpt_*.json")):
                if stage == "stage2_rlvr" and meta.name.startswith("ckpt_600"):
                    continue
                dst = raw / "training" / adapter / stage / meta.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(meta, dst)
    for src in [data / "manifest.json", data / "teacher_manifest.json", data / "SHA256SUMS", args.teacher_dir and Path(args.teacher_dir) / "effort_probe.keep.json"]:
        if src and Path(src).is_file():
            (raw / "data").mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, raw / "data" / Path(src).name)
    if parity.is_dir():
        for extra in sorted(parity.glob("*.json")):
            if extra.name == "summary.json" or extra.name.startswith("vllm_"):   # the mlx_*.json files carry the token ids (large); summary + vllm per-item NLLs suffice
                (raw / "parity").mkdir(parents=True, exist_ok=True)
                shutil.copy2(extra, raw / "parity" / extra.name)

    render_chart(all_rows, summaries, out / "chart.svg", out / "chart.png")

    # ---- markdown
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    md: List[str] = []
    md.append("# Looped Qwen4-35B-A3B: 1x control / 2x / 3x gated-workspace adapters — results (LLM-graded study)\n")
    md.append(f"Generated {now} by `scripts/make_results.py` at commit `{git_rev()}` from the summaries under `{bench}` (copies in `results/raw/`). "
              f"Model: `Qwen/Qwen4-35B-A3B` (BF16, 40 layers; prelude 0-11 once, core 12-27 looped T times, coda 28-39 once). "
              "Protocol: `results/PROTOCOL_adapter_study.md`.\n")
    md.append("![results chart](chart.png)\n")

    md.append("## Arms\n")
    arm_rows = []
    for arm, label in ARMS:
        specs = sorted({(str(s.get("mode")), str(s.get("passes")), str(s.get("ckpt"))) for (su, a), s in summaries.items() if a == arm})
        n_sum = sum(1 for (su, a) in summaries if a == arm)
        if not specs:
            mode, passes = ARM_SPEC[arm]
            arm_rows.append([f"`{arm}`", label, mode, str(passes), "—", "0"])
            continue
        if len(specs) > 1:
            problems.append(f"arm `{arm}` mixes several adapters / topologies across its summaries: " + "; ".join("/".join(sp) for sp in specs))
            arm_rows.append([f"`{arm}`", label, "**MIXED**", "**MIXED**", "**MIXED:** " + "; ".join(f"`{sp[2]}`" for sp in specs), str(n_sum)])
            continue
        mode, passes, ck = specs[0]
        exp_mode, exp_passes = ARM_SPEC[arm]
        if (mode, passes) != (exp_mode, str(exp_passes)):
            problems.append(f"arm `{arm}` was scored as mode={mode}, passes={passes}; expected {exp_mode}, {exp_passes}")
        arm_rows.append([f"`{arm}`", label, mode, passes, f"`{ck}`", str(n_sum)])
    md.append(md_table(["arm", "label", "mode", "passes", "adapter checkpoint", "summaries found"], arm_rows, ["---", "---", "---", "---:", "---", "---:"]))
    md.append("\n`stock` is the base model (also the 1x row: T=1 with the zero-initialised adapter is the stock network, see the parity section). "
              "`loop_t2` and `loop_t3` are **separate adapters**, each trained at a single depth (every SFT step and every RL rollout at T=2, "
              "respectively T=3) and served at that depth. `control_t1` is the matched single-pass adapter: the same LoRA ranks, data, learning rates, "
              "and the same Stage 1A → 1B → Stage 2 RL → stop-guard chain (1,650 optimizer steps, LLM-judged RL rewards), with the loop switched off "
              "(d=1, inter-pass channel shut). Looped-vs-control therefore measures looping alone at equal budget; every arm-vs-stock difference "
              "includes the adapter training. One vLLM engine per topology; LoopCD omega 0.0 (plain T-pass refinement, what was trained).\n")

    md.append("## Headline table (accuracy / score, %)\n")
    head = ["benchmark", "protocol"] + [lab for _a, lab in ARMS] + ["Δ 2x−stock", "Δ 3x−stock", "Δ ctrl−stock", "Δ 2x−ctrl", "Δ 3x−ctrl"]
    rows = []
    for suite, label, note in all_rows:
        cells = []
        for a in arms:
            s = summaries.get((suite, a))
            v = score_of(s)
            flag = "" if s is None else (("" if s.get("_complete", True) else " ⚠") + (" (regex)" if (suite in LLM_READ_SUITES and s.get("_llm") is None) else ""))
            cells.append("—" if v is None else f"{v:.1f}{flag}")
        vals = {a: score_of(summaries.get((suite, a))) for a in arms}

        def d(x: str, y: str) -> str:
            return "—" if vals[x] is None or vals[y] is None else f"{vals[x] - vals[y]:+.1f}"

        rows.append([label, note] + cells + [d("loop_t2", "stock"), d("loop_t3", "stock"), d("control_t1", "stock"), d("loop_t2", "control_t1"), d("loop_t3", "control_t1")])
    md.append(md_table(head, rows, ["---", "---"] + ["---:"] * (len(head) - 2)))
    md.append("\nGPQA Diamond, MMLU-Pro and AIME: the score is the accuracy of the **final answer read off by Qwen3.8-Max (0902)** (extraction only, exact match "
              "with the gold key; a completion whose `<think>` never closes has no answer); the regex scorer's accuracy and the agreement between the two "
              "readers are in the like-for-like section. \"(regex)\" marks a cell whose LLM grade was missing at render time. "
              "† HealthBench Professional: non-official grader — Qwen3.8-Max (0902) answers the simple-evals rubric template verbatim, one call per rubric item "
              "(official grader: GPT-5.4 low, internal implementation); paired across arms, not comparable with the published chart. "
              "‡ AutomationBench: public Zapier set (6 domains × 100 tasks, `api` toolset, step cap 50, `reasoning_effort=xhigh`), not the private "
              "AutomationBench-AA variant; the harness sends no seed, so its sampling is unpaired across arms, unlike the offline suites (seed 42+i per item). "
              "Code suites are scored by execution in the grader sandbox. Reference-suite rows follow the vendored `vllm_eval_uncapped` full-external protocol "
              "(thinking suites at `reasoning_effort=xhigh` with the protocol's cap, direct suites greedy at 2k). ⚠ marks a summary that does not cover the full suite.\n")
    if problems:
        md.append("### Completeness and protocol checks\n")
        md.extend(f"* {p}" for p in problems)
        md.append("")

    md.append("## Output length and truncation (mean new tokens / answers cut by the length cap)\n")
    rows = []
    for suite, label, _note in all_rows:
        cells = []
        for a in arms:
            s = summaries.get((suite, a))
            if s is None or s.get("mean_tokens") is None:
                cells.append("—")
                continue
            mt = s.get("mean_tokens")
            if suite == "automationbench_public":
                tr, cap = s.get("aborted"), None
            else:
                tr, cap = s.get("length_truncated"), s.get("max_tokens") or s.get("cap_tokens")
            cells.append(f"{mt:,.0f} / {tr if tr is not None else '?'}" + (f" (cap {cap:,})" if cap and a == arms[0] else ""))
        n = next((str(s.get("n", "")) for a in arms if (s := summaries.get((suite, a))) is not None), "—")
        rows.append([label, n] + cells)
    md.append(md_table(["benchmark", "n"] + [lab for _a, lab in ARMS], rows, ["---", "---:"] + ["---:"] * len(ARMS)))
    md.append("\nAutomationBench cells are mean output tokens per task (whole episode) and the number of tasks aborted by the harness rather than cut by a "
              "length cap; its 65,536-token context is the only cap.\n")

    md.append("## Breakdowns\n")
    gp = [(a, summaries.get(("gpqa_diamond", a))) for a in arms]
    if any(s for _a, s in gp):
        domains = sorted({d for _a, s in gp if s for d in (s.get("by_domain") or {})})
        rows = [[d] + [fmt((s.get("by_domain") or {}).get(d, {}).get("acc_pct")) if s else "—" for _a, s in gp] for d in domains]
        md.append("GPQA Diamond by domain (%, regex scorer — the per-domain split is only available from the generation summary):\n")
        md.append(md_table(["domain"] + [lab for _a, lab in ARMS], rows))
        md.append("")
    hb = [(a, summaries.get(("healthbench_professional", a))) for a in arms]
    if any(s for _a, s in hb):
        axes = sorted({ax for _a, s in hb if s for ax in (s.get("by_axis") or {})})
        for ax in axes:
            keys = sorted({k for _a, s in hb if s for k in (s.get("by_axis") or {}).get(ax, {})})
            rows = [[k] + [fmt(((s.get("by_axis") or {}).get(ax, {}) or {}).get(k)) if s else "—" for _a, s in hb] for k in keys]
            md.append(f"HealthBench Professional by {ax} (%):\n")
            md.append(md_table([ax] + [lab for _a, lab in ARMS], rows))
            md.append("")
    ab = [(a, summaries.get(("automationbench_public", a))) for a in arms]
    if any(s for _a, s in ab):
        doms = sorted({d for _a, s in ab if s for d in (s.get("by_domain") or {})})
        rows = [[d] + [fmt((s.get("by_domain") or {}).get(d, {}).get("acc_pct")) if s else "—" for _a, s in ab] for d in doms]
        md.append("AutomationBench (public) by domain (% tasks passed):\n")
        md.append(md_table(["domain"] + [lab for _a, lab in ARMS], rows))
        md.append("")
        rows = [[lab, str(s.get("aborted")), str(s.get("tasks_with_errors")), str(s.get("tasks_with_zero_output", "—")), str(s.get("hit_step_cap", "—")),
                 str(s.get("mean_steps")), str(s.get("total_tool_calls")), str(s.get("max_concurrent", "—"))]
                for (a, lab), (_a2, s) in zip(ARMS, ab) if s]
        md.append(md_table(["arm", "aborted", "tasks with errors", "zero-output tasks", "hit step cap", "mean steps", "tool calls", "concurrency"], rows, ["---"] + ["---:"] * 7))
        md.append("")
        h = next((s.get("harness") for _a, s in ab if s and s.get("harness")), None)
        if h:
            md.append(f"Harness: {h}.\n")

    md.append("## Training\n")
    md.append(training_section(runs, logs))
    md.append("")
    md.append("## Data\n")
    md.append(data_section(data, Path(args.teacher_dir)))
    md.append("")
    md.append("## Like-for-like evidence\n")
    md.append(parity_section(bench, parity, runs, summaries, arms))
    md.append("")
    md.append("## Protocol\n")
    md.append("* Sampling follows the Qwen4-35B-A3B model card: thinking mode temperature 1.0 / top_p 0.95 / top_k 20; direct (non-thinking) mode "
              "temperature 0.7 / top_p 0.80 / top_k 20 / presence 1.5; reference suites use the vendored suite's own temperature (greedy for direct suites). "
              "Caps: GPQA 32,768 new tokens; HealthBench 16,384; reference thinking suites 32,768 (HumanEval+/MBPP+ think, HumanEvalFix, MMLU-Pro) or "
              "65,536 (LiveCodeBench, AIME); direct suites 2,048; AutomationBench 65,536-token context, no per-turn cap.")
    md.append("* Engine (identical for every arm): vLLM `qwen4` build, BF16 weights, one GPU, `compilation_config={mode:0, cudagraph_mode:FULL_DECODE_ONLY}`, "
              "`gdn_prefill_backend=triton`, FP8 indexer KV, PLE n-gram table on host/disk, no prefix caching, seed 0; the OpenAI server runs with "
              "`--tokenizer-mode qwen4` for every arm. Looped and control arms load the vendored `LoopedQwen4MoeForCausalLM` plugin "
              "(`VLLM_LOOPED_CKPT`, `VLLM_LOOPED_NUM_PASSES`, `VLLM_LOOPED_CONTROL_T1`, `VLLM_LOOPED_CD_OMEGA=0.0`).")
    md.append(f"* LLM grading and teaching: `{JUDGE_MODEL}` via OpenRouter, provider pinned to {JUDGE_PROVIDER}, `reasoning_effort={JUDGE_EFFORT}` (the highest level), "
              "endpoint-default sampling, a deterministic seed per call, every call logged with response id, usage and cost; the key is handed to processes on "
              "stdin and never enters the grader sandbox. No verdict anywhere in this study comes from Qwen4.")
    md.append("* Code grading (reference suites, RL rollouts' execution verdicts) runs as the unprivileged `grader` user; every generated-code interpreter is capped "
              "at 4 GiB address space, 30 s CPU, 64 MiB files, one BLAS/OpenMP thread (`scripts/as_grader.sh`, `scripts/sandbox_sitecustomize.py`).")
    md.append("* Nothing in the recipe, the sampling or the caps differs between arms; each arm is one topology in its own engine.\n")
    md.append("## Benchmarks deliberately not run\n")
    md.append(not_run_text(Path(args.handoff)))
    md.append("")
    notes = out / "NOTES.md"
    if notes.is_file():
        md.append("## Run notes\n")
        md.append(notes.read_text(encoding="utf-8").rstrip())
        md.append("")
    (out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[results] wrote {out / 'RESULTS.md'}, {out / 'chart.png'}, {len(list(raw.rglob('*')))} raw files; {len(summaries)} (suite, arm) summaries "
          f"over {len(all_rows)} benchmarks x {len(ARMS)} arms; {len(problems)} completeness / protocol problem(s)")


if __name__ == "__main__":
    main()
