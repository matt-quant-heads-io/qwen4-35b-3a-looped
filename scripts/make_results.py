#!/usr/bin/env python3
"""Build results/RESULTS.md, results/chart.png and results/raw/ from the benchmark summaries.

    /opt/mlx/bin/python scripts/make_results.py [--bench /dev/shm/bench] [--runs /dev/shm/runs/v3_recipe]
        [--data /dev/shm/data/v3_bugopt] [--logs /dev/shm/logs] [--out results]

Reads only the `*.summary.json` files written by bench/gpqa_diamond.py, bench/healthbench_pro.py,
bench/ref_suites.py and bench/automationbench.sh (every one carries suite / arm / mode / passes / ckpt and
either `acc_pct` or `score_pct`), plus the trainer logs (`train.jsonl`, `val.jsonl`) of each recipe stage.
It never recomputes a score.  Arms or suites without a summary are shown as "—" so a partial sweep still
renders; the raw summaries and training logs are copied under results/raw/ so the numbers are reproducible
from git without /dev/shm.

Chart: a scorecard in the style of the reference repo's assets/charts/01_hero_benchmark_comparison.png (one row per
benchmark: stock / 2-pass / 3-pass bars, the control arm in the baseline column, average tokens and a gain pill),
built as SVG and rasterised with rsvg-convert (apt-get install -y librsvg2-bin), as the reference script does.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

ARMS: List[Tuple[str, str]] = [
    ("stock", "stock (1x)"),
    ("loop_t2", "2x"),
    ("loop_t3", "3x"),
    ("control_t1", "control (1x LoRA)"),
]
COLORS = {"stock": "#257de0", "loop_t2": "#f47230", "loop_t3": "#00b894", "control_t1": "#f2a600"}
TEXT1, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"

# (suite key, short label, protocol note).  Keys are the `suite` strings the harnesses write.
CHART_BENCHMARKS: List[Tuple[str, str, str]] = [
    ("gpqa_diamond", "GPQA Diamond", "198 Q, thinking xhigh, 32k cap, last \\boxed{} scored"),
    ("healthbench_professional", "HealthBench Professional †", "525 examples, thinking high, 16k cap, NON-official grader"),
    ("automationbench_public", "AutomationBench (public) ‡", "600 tasks, api toolset, xhigh, step cap 50"),
]
REF_SUITES: List[Tuple[str, str, str]] = [
    ("humaneval_plus_direct", "HumanEval+ (direct)", "greedy, no thinking"),
    ("mbpp_plus_direct", "MBPP+ (direct)", "greedy, no thinking"),
    ("humaneval_plus_think", "HumanEval+ (think)", "thinking"),
    ("mbpp_plus_think", "MBPP+ (think)", "thinking"),
    ("humanevalfix_think", "HumanEvalFix (think)", "thinking"),
    ("mmlu_pro_500", "MMLU-Pro (500)", "thinking"),
    ("livecodebench_v6_full", "LiveCodeBench v6", "thinking"),
    ("aime_2024_official", "AIME 2024", "thinking"),
    ("aime_2025_official", "AIME 2025", "thinking"),
]

# Recipe metadata per stage directory, copied from scripts/run_v3_recipe.sh (the trainer logs do not record LR).
STAGES: List[Tuple[str, str, str]] = [
    ("stage1a_2k", "Stage 1A (looped)", "seq 2048, 600 steps, LR 3e-5 gates / 1e-5 LoRA, lam_kl 0.15 (direct), lam_mtp 0.15, lam_dflash 0.02, t2_prob 0.45"),
    ("stage1b_4k", "Stage 1B (looped)", "seq 4096, 600 steps, LR 2e-5 / 7e-6, lam_kl 0.20 (all), t2_prob 0.65, effort buckets; resumes 1A ckpt_600"),
    ("stage2_rlvr", "Stage 2 GSPO RLVR", "480 prompts x G=6, 250 steps, LR 1.2e-5 / 4e-6, eps_clip 0.20, beta_ref 0.04, lam_kl 0.20, lam_mtp 0.12"),
    ("v31_stopguard", "v3.1 stop-guard", "seq 4096, 200 steps, LR 2e-5 / 7e-6, lam_stop 0.50; resumes Stage 2 ckpt_final -> FINAL looped adapter"),
    ("drafter_final", "MTP drafter calibration", "depth 2, 400 steps, seq 1536, LR 1e-4, LoRA rank 16 (not used by the benchmarks)"),
    ("control_t1_2k", "Control 1A (d=1 LoRA)", "Stage 1A settings with --train-control-t1"),
    ("control_t1_4k", "Control 1B (d=1 LoRA)", "Stage 1B settings with --train-control-t1; resumes control 1A ckpt_600 -> control adapter"),
]

NOT_RUN = """\
* VideoIndex v1.1 — removed from scope by the user (data deleted).
* DeepSWE v1.1, Terminal-Bench 4.1, NL2Repo, APEX-Agents v1.1 — need Docker/container sandboxes this
  unprivileged container cannot run.
* Work360, AA-Briefcase Elo, FrontierCode-AA 2.0, Chartography, AutomationBench-AA — private harnesses
  / gated; not reproducible outside their owners. (Public AutomationBench is the substitute.)
* HealthBench Professional is run with a non-official grader (stock Qwen4-35B-A3B at reasoning_effort=low, greedy)."""


def read_jsonl(path: Path) -> List[dict]:
    # split on "\n" only (str.splitlines() also breaks on U+2028 / U+0085 inside multilingual strings)
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def fmt(v: Optional[float], nd: int = 1) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def md_table(header: Sequence[str], rows: Sequence[Sequence[str]], align: Optional[Sequence[str]] = None) -> str:
    align = align or (["---"] + ["---:"] * (len(header) - 1))
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------------- summaries
def load_summaries(bench: Path, arms: Sequence[str]) -> Dict[Tuple[str, str], dict]:
    found: Dict[Tuple[str, str], dict] = {}
    if not bench.is_dir():
        print(f"[results] WARNING: bench dir {bench} does not exist")
        return found
    for p in sorted(bench.rglob("*.summary.json")):
        rel = p.relative_to(bench).parts
        if any(part.startswith("smoke") for part in rel):
            continue  # smoke-test outputs are never results
        try:
            s = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"[results] WARNING: unreadable summary {p}: {e}")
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
        key = (suite, arm)
        if key in found:
            prev = Path(found[key]["_path"])
            keep_new = p.stat().st_mtime >= prev.stat().st_mtime
            print(f"[results] WARNING: duplicate summary for {key}: {p} and {prev}; keeping the newer ({p if keep_new else prev})")
            if not keep_new:
                continue
        s["_path"] = str(p)
        found[key] = s
    return found


def score_of(s: Optional[dict]) -> Optional[float]:
    if s is None:
        return None
    v = s.get("acc_pct", s.get("score_pct"))
    return None if v is None else float(v)


def benchmark_rows(summaries: Dict[Tuple[str, str], dict]) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    """Known rows in fixed order, then any suite that has a summary but is not in the lists (never dropped)."""
    known = {k for k, _, _ in CHART_BENCHMARKS + REF_SUITES}
    extra = sorted({suite for (suite, _arm) in summaries} - known)
    refs = list(REF_SUITES) + [(k, k, "see summary") for k in extra]
    if extra:
        print(f"[results] note: suites without a display label (shown by key): {extra}")
    return list(CHART_BENCHMARKS), refs


# ----------------------------------------------------------------------------- training
def stage_summary(runs: Path, stage: str) -> dict:
    d = runs / stage
    info: dict = {"exists": d.is_dir()}
    if not d.is_dir():
        return info
    ckpts = sorted(p.name for p in d.glob("ckpt_*.safetensors"))
    info["ckpts"] = ckpts
    train = d / "train.jsonl"
    if train.is_file():
        rows = read_jsonl(train)
        if rows:
            info["steps"] = int(rows[-1].get("step", len(rows) - 1)) + 1
            losses = [float(r["loss"]) for r in rows[-20:] if r.get("loss") is not None]
            info["loss_last20"] = statistics.fmean(losses) if losses else None
            info["loss_first"] = float(rows[0]["loss"]) if rows[0].get("loss") is not None else None
            gn = [float(r["grad_norm"]) for r in rows if r.get("grad_norm") is not None]
            info["grad_norm_max"] = max(gn) if gn else None
            info["peak_gb"] = max(float(r.get("peak_gb", 0.0) or 0.0) for r in rows)
    val = d / "val.jsonl"
    if val.is_file():
        vrows = read_jsonl(val)
        if vrows:
            info["val_first"] = vrows[0]
            info["val_last"] = vrows[-1]
    for name in ("rlvr_train.jsonl", "update.jsonl", "drafter_train.jsonl"):
        f = d / name
        if f.is_file():
            rows = read_jsonl(f)
            if rows:
                last = rows[-1]
                info["other_log"] = (name, len(rows), {k: v for k, v in last.items() if isinstance(v, (int, float))})
    roll = d / "rollouts_verified.jsonl"
    if roll.is_file():
        rows = read_jsonl(roll)
        n = len(rows)
        key = next((k for k in ("passed", "reward", "correct", "ok") if rows and k in rows[0]), None)
        passed = sum(1 for r in rows if key and bool(r.get(key))) if key else None
        info["rollouts"] = (n, key, passed)
    return info


def training_section(runs: Path, logs: Path) -> str:
    param_count = None
    for log in sorted(logs.glob("stage1a_2k_r0.log")) + sorted(logs.glob("*_r0.log")):
        m = re.search(r"([\d,]+) trainable params", log.read_text(errors="replace"))
        if m:
            param_count = m.group(1)
            break
    lines = []
    lines.append(f"Trainable adapter parameters: **{param_count or '55,433,856 (from the trainer banner; log not found at render time)'}** "
                 "(workspace entry gate, 16 cross-pass mixers rank 128, rank-16 LoRA `routing_and_out` on the looped layers 12-27 + MoE router LoRA, "
                 "coda LoRA on 8 layers, 3 DFlash2 bridges). Base weights frozen. Recipe = Looped-Qwen3.8-27B v3 / v3.1 (see `scripts/run_v3_recipe.sh`).")
    lines.append("")
    rows = []
    for stage, label, meta in STAGES:
        s = stage_summary(runs, stage)
        if not s["exists"]:
            rows.append([label, meta, "not run", "—", "—", "—", "—", "—"])
            continue
        vl = s.get("val_last") or {}
        rows.append([
            label, meta,
            str(s.get("steps", "—")) if s.get("steps") else ("rollouts only" if s.get("rollouts") else "—"),
            fmt(s.get("loss_last20"), 4),
            fmt(vl.get("nll_d1"), 5), fmt(vl.get("nll_t2"), 5), fmt(vl.get("nll_t3"), 5),
            fmt(vl.get("state_gain_t3"), 5),
        ])
    lines.append(md_table(["stage", "recipe settings", "steps done", "train loss (last 20)", "val nll d=1", "val nll T=2", "val nll T=3", "state gain T=3"], rows,
                          ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"]))
    lines.append("")
    lines.append("Validation = 20 held-out items every 150 steps (`val.jsonl`); at step 0 every column equals the stock model "
                 "(0.34566 nats/token, zero-initialised adapter = identity). The reference gates: after Stage 1A the held-out loss must improve "
                 "on stock; after Stage 1B the ordering must be T=3 < T=2 < control (d=1) < stock. `state gain T=3` = nll(d=1) − nll(T=3).")
    details = []
    for stage, label, _ in STAGES:
        s = stage_summary(runs, stage)
        if not s["exists"]:
            continue
        bits = [f"checkpoints: {', '.join(s.get('ckpts') or []) or 'none yet'}"]
        if s.get("peak_gb"):
            bits.append(f"peak GPU memory {s['peak_gb']:.1f} GB")
        if s.get("grad_norm_max") is not None:
            bits.append(f"max grad-norm {s['grad_norm_max']:.2f}")
        if s.get("rollouts"):
            n, key, passed = s["rollouts"]
            bits.append(f"verified rollouts: {n}" + (f", {passed} with {key} true" if key else ""))
        if s.get("other_log"):
            name, n, last = s["other_log"]
            bits.append(f"{name}: {n} rows, last = " + ", ".join(f"{k}={v}" for k, v in list(last.items())[:8]))
        details.append(f"* **{label}** — " + "; ".join(bits))
    if details:
        lines.append("")
        lines.extend(details)
    return "\n".join(lines)


# ----------------------------------------------------------------------------- data
def data_section(data: Path) -> str:
    lines = []
    man = data / "manifest.json"
    if man.is_file():
        m = json.loads(man.read_text())
        lines.append(f"SFT pool (`{data}`, built by `scripts/build_qwen4_sft_dataset.py`): {m.get('total_items'):,} items "
                     f"({m.get('think_items'):,} thinking / {m.get('direct_items'):,} direct); ≤2048 tokens: {m.get('items_le_2048'):,} (Stage 1A); "
                     f"≤4096 curated: {m.get('items_4k_curated'):,} (Stage 1B / stop-guard; {m.get('curated_dropped_short_think'):,} short-think items dropped); "
                     f"token p50/p90/p99 = {m.get('tokens_p50')}/{m.get('tokens_p90')}/{m.get('tokens_p99')}.")
        if m.get("buckets"):
            lines.append("Buckets: " + ", ".join(f"{k} {v:,}" for k, v in m["buckets"].items()) + ".")
        if m.get("sources"):
            lines.append("Sources: " + ", ".join(f"{k} {v:,}" for k, v in m["sources"].items()) + ".")
        if m.get("dedup"):
            d = m["dedup"]
            lines.append(f"Contamination scrub against the eval sets: {d.get('benchmark_strings'):,} benchmark strings / {d.get('ngrams'):,} n-grams indexed, "
                         f"{d.get('contaminated_dropped')} SFT items dropped (the trace distillation had already removed 111 contaminated prompts).")
    else:
        lines.append(f"(SFT manifest {man} not available at render time.)")
    pool = data / "rlvr_pool.jsonl"
    if pool.is_file():
        n = sum(1 for l in pool.read_text(encoding="utf-8").split("\n") if l.strip())
        lines.append(f"RLVR prompt pool: {n:,} execution-verifiable prompts (`rlvr_pool.jsonl`); Stage 2 samples 480 of them.")
    traces = data.parent / "qwen4_35b_traces"
    if traces.is_dir():
        n_rows, prompts = 0, set()
        for shard in sorted(traces.glob("shard*.jsonl")):
            for r in read_jsonl(shard):
                n_rows += 1
                prompts.add(r.get("prompt") or r.get("question") or r.get("task_id") or json.dumps(r, sort_keys=True)[:200])
        lines.append(f"Self-distilled execution-verified traces (`{traces}`): {n_rows:,} rows over {len(prompts):,} prompts, 8 shards.")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- chart
# Scorecard in the style of the reference repo's assets/charts/01_hero_benchmark_comparison.png
# (third_party/loopedqwen/scripts/generate_release_charts.py): dark panel, one row per benchmark with the
# stock / 2-pass / 3-pass bars, the single-pass control in the baseline column, average tokens and a gain
# pill.  Built as SVG and rasterised with rsvg-convert (librsvg2-bin), exactly like the reference script.
SVG_W = 1060
BG_PANEL, BG_PANEL_ALT, BORDER, GRIDC = "#111A2E", "#16223B", "#28395E", "#1E2D4D"
TXT, LIGHT, SUB = "#F8FAFC", "#E2E8F0", "#CBD5E1"
C_STOCK_BAR, C_T2, C_T3, C_CTRL, C_GREEN, C_CORAL = "#475569", "#38BDF8", "#A78BFA", "#FBBF24", "#34D399", "#FB7185"
FONT_SANS = "Inter, SF Pro Display, Ubuntu Sans, Ubuntu, DejaVu Sans, Helvetica Neue, Arial, sans-serif"
FONT_MONO = "JetBrains Mono, SF Mono, Ubuntu Mono, DejaVu Sans Mono, Menlo, monospace"
# category label per suite (the item count comes from the summaries)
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
    if v >= 10000:
        return f"{v / 1000:.1f}k"
    return f"{v:,.0f}"


def build_scorecard_svg(rows: List[Tuple[str, str, str]], summaries: Dict[Tuple[str, str], dict], *, title: str, subtitle: str,
                        kicker: str, footer_left: str, footer_right: str, note: str) -> str:
    """One row per benchmark: stock / 2x / 3x bars (control in its own column), avg tokens stock -> best looped, gain pill."""
    arms = [a for a, _ in ARMS]
    data = []
    for suite, label, _note in rows:
        vals = {a: score_of(summaries.get((suite, a))) for a in arms}
        toks = {a: (summaries.get((suite, a)) or {}).get("mean_tokens") for a in arms}
        n = next((s.get("n") for a in arms if (s := summaries.get((suite, a))) is not None), None)
        data.append({"suite": suite, "label": label, "n": n, "vals": vals, "toks": toks})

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
              (456, "url(#t3Grad)", TXT, "Looped (3 passes)"), (644, C_CTRL, C_CTRL, "Control: same LoRA, 1 pass")]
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
        parts.append(f'<text x="{col_bench}" y="{ry + 8}" font-family="{FONT_SANS}" font-size="17" font-weight="700" fill="{TXT}">{_esc(d["label"].replace(" †", "").replace(" ‡", ""))}</text>')
        parts.append(f'<text x="{col_bench}" y="{ry + 29}" font-family="{FONT_SANS}" font-size="13.5" fill="{SUB}">{_esc(cat_line)}</text>')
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
        # control column (baseline-style column of the reference chart)
        cv = v.get("control_t1")
        if cv is not None:
            parts.append(f'<text x="{col_ctrl}" y="{ry + 8}" font-family="{FONT_MONO}" font-size="14.5" font-weight="700" fill="{C_CTRL}">{cv:.1f}%</text>')
            parts.append(f'<text x="{col_ctrl}" y="{ry + 27}" font-family="{FONT_MONO}" font-size="12.5" fill="{SUB}">{_esc(_fmt_tok(d["toks"].get("control_t1")))} tok</text>')
        else:
            parts.append(f'<text x="{col_ctrl}" y="{ry + 18}" font-family="{FONT_MONO}" font-size="15" fill="{SUB}">—</text>')
        # best looped arm (ties -> 2 passes, the cheaper one) drives the tokens column and the gain pill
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
        kicker="LOOPING RETROFIT ON FROZEN QWEN4-35B-A3B" + ("  ·  DEMO LAYOUT, SYNTHETIC NUMBERS" if demo else ""),
        title="55M-param loop adapter: stock vs 2 and 3 passes" + (" (DEMO)" if demo else ""),
        subtitle="Chart benchmarks + reference suites vs. stock Qwen4-35B-A3B and a matched single-pass LoRA control; same BF16 base, sampling and caps.",
        footer_left="† HealthBench: non-official grader (stock Qwen4, low effort)  ·  ‡ AutomationBench: public Zapier set, not AutomationBench-AA",
        footer_right=f"results/RESULTS.md  ·  commit {git_rev()}",
        note="Tokens = mean new tokens per item (stock → best looped arm); 1x is the stock model by the parity proof; LoopCD off (omega 0.0).",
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="/dev/shm/bench")
    ap.add_argument("--runs", default="/dev/shm/runs/v3_recipe")
    ap.add_argument("--data", default="/dev/shm/data/v3_bugopt")
    ap.add_argument("--logs", default="/dev/shm/logs")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--demo-layout", action="store_true", help="Render the chart with SYNTHETIC numbers to check the layout (never for results)")
    args = ap.parse_args()

    bench, runs, data, logs, out = Path(args.bench), Path(args.runs), Path(args.data), Path(args.logs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [a for a, _ in ARMS]
    summaries = load_summaries(bench, arms)
    chart_rows, ref_rows = benchmark_rows(summaries)
    all_rows = chart_rows + ref_rows

    # ---- raw copies
    raw = out / "raw"
    for (suite, arm), s in sorted(summaries.items()):
        dst = raw / arm / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
    for stage, _l, _m in STAGES:
        for name in ("train.jsonl", "val.jsonl", "rlvr_train.jsonl"):
            src = runs / stage / name
            if src.is_file():
                dst = raw / "training" / stage / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        for meta in sorted((runs / stage).glob("ckpt_*.json")) if (runs / stage).is_dir() else []:
            dst = raw / "training" / stage / meta.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(meta, dst)

    # ---- chart
    if args.demo_layout:
        import random

        rng = random.Random(0)
        for suite, _l, _n in all_rows:
            base = rng.uniform(35, 92)
            for a in arms:
                summaries[(suite, a)] = {"suite": suite, "arm": a, "acc_pct": round(min(100.0, base + rng.uniform(-6, 6)), 2),
                                         "mean_tokens": round(rng.uniform(300, 30000), 1), "n": 100, "_path": "demo"}
    render_chart(all_rows, summaries, out / "chart.svg", out / "chart.png", demo=bool(args.demo_layout))

    # ---- markdown (never from the synthetic demo numbers)
    if args.demo_layout:
        print(f"[results] demo layout written to {out / 'chart.png'} (synthetic numbers; no RESULTS.md)")
        return
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    md: List[str] = []
    md.append("# Looped Qwen4-35B-A3B: 1x / 2x / 3x gated-workspace adapter — results\n")
    md.append(f"Generated {now} by `scripts/make_results.py` at commit `{git_rev()}` from the summaries under `{bench}` "
              f"(copies in `results/raw/`). Model: `Qwen/Qwen4-35B-A3B` (BF16, 40 layers; prelude 0-11 once, core 12-27 looped T times, coda 28-39 once).\n")
    md.append("![results chart](chart.png)\n")

    md.append("## Arms\n")
    arm_rows = []
    for arm, label in ARMS:
        any_s = next((s for (su, a), s in summaries.items() if a == arm), None)
        ck = any_s.get("ckpt", "—") if any_s else "—"
        mode = any_s.get("mode", "—") if any_s else {"stock": "stock", "loop_t2": "looped", "loop_t3": "looped", "control_t1": "control"}[arm]
        passes = any_s.get("passes", "—") if any_s else {"stock": 1, "loop_t2": 2, "loop_t3": 3, "control_t1": 1}[arm]
        n_sum = sum(1 for (su, a) in summaries if a == arm)
        arm_rows.append([f"`{arm}`", label, mode, str(passes), f"`{ck}`", str(n_sum)])
    md.append(md_table(["arm", "label", "mode", "passes", "adapter checkpoint", "summaries found"], arm_rows, ["---", "---", "---", "---:", "---", "---:"]))
    md.append("\n`stock` is also the 1x row: `tests/test_real_model_parity.py` proves T=1 with the zero-initialised adapter is bit-identical to stock. "
              "`loop_t2` / `loop_t3` serve the same final looped adapter with 2 / 3 core passes; `control_t1` is the matched single-pass LoRA "
              "(same ranks, data, schedule, step budget) that separates the looping effect from the LoRA effect. One vLLM engine per topology; "
              "LoopCD omega 0.0 (plain T-pass refinement, what was trained).\n")

    md.append("## Headline table (accuracy / score, %)\n")
    head = ["benchmark", "protocol"] + [lab for _a, lab in ARMS] + ["Δ 2x−stock", "Δ 3x−stock", "Δ ctrl−stock"]
    rows = []
    for suite, label, note in all_rows:
        vals = [score_of(summaries.get((suite, a))) for a in arms]
        st = vals[0]
        deltas = [None if (st is None or v is None) else v - st for v in vals[1:]]
        rows.append([label, note] + [fmt(v) for v in vals] + [("—" if d is None else f"{d:+.1f}") for d in deltas])
    md.append(md_table(head, rows, ["---", "---"] + ["---:"] * (len(head) - 2)))
    md.append("\n† HealthBench Professional: non-official grader (stock Qwen4-35B-A3B, `reasoning_effort=low`, greedy) over the published rubric — "
              "paired across arms but NOT comparable with the published chart (official grader is GPT-5.4 low, internal implementation).  "
              "‡ AutomationBench: public Zapier set (6 domains × 100 tasks, `api` toolset, step cap 50, `reasoning_effort=xhigh`), "
              "not the private AutomationBench-AA variant on the chart. Reference-suite rows follow the vendored `vllm_eval_uncapped` full-external protocol "
              "(thinking suites `reasoning_effort=xhigh` with a 64k new-token cap, direct suites greedy with 2k cap).\n")

    md.append("## Output length and truncation (mean new tokens / answers cut by the length cap)\n")
    rows = []
    for suite, label, _note in all_rows:
        cells = []
        for a in arms:
            s = summaries.get((suite, a))
            if s is None:
                cells.append("—")
            else:
                mt, tr = s.get("mean_tokens"), s.get("length_truncated")
                cap = s.get("max_tokens") or s.get("cap_tokens")
                cells.append(f"{mt:,.0f} / {tr}" + (f" (cap {cap:,})" if cap and a == arms[0] else "") if mt is not None else "—")
        n = next((str(s.get("n", "")) for a in arms if (s := summaries.get((suite, a))) is not None), "—")
        rows.append([label, n] + cells)
    md.append(md_table(["benchmark", "n"] + [lab for _a, lab in ARMS], rows, ["---", "---:"] + ["---:"] * len(ARMS)))
    md.append("\nAutomationBench cells are mean output tokens per task (whole episode) and the number of tasks cut off by infrastructure (aborted) "
              "rather than by a length cap.\n")

    # ---- breakdowns
    md.append("## Breakdowns\n")
    gp = [(a, summaries.get(("gpqa_diamond", a))) for a in arms]
    if any(s for _a, s in gp):
        domains = sorted({d for _a, s in gp if s for d in (s.get("by_domain") or {})})
        rows = [[d] + [fmt((s.get("by_domain") or {}).get(d, {}).get("acc_pct")) if s else "—" for _a, s in gp] for d in domains]
        md.append("GPQA Diamond by domain (%):\n")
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
        g = next((s for _a, s in hb if s), None)
        if g:
            md.append(f"Grader: {g.get('grader')}. Rubric calls / unparsed grades per arm: " +
                      ", ".join(f"{lab} {s.get('rubric_calls')}/{s.get('unparsed_grades')}" for (a, lab), (_a2, s) in zip(ARMS, hb) if s) + ".\n")
    ab = [(a, summaries.get(("automationbench_public", a))) for a in arms]
    if any(s for _a, s in ab):
        doms = sorted({d for _a, s in ab if s for d in (s.get("by_domain") or {})})
        rows = [[d] + [fmt((s.get("by_domain") or {}).get(d, {}).get("acc_pct")) if s else "—" for _a, s in ab] for d in doms]
        md.append("AutomationBench (public) by domain (% tasks passed):\n")
        md.append(md_table(["domain"] + [lab for _a, lab in ARMS], rows))
        md.append("")
        md.append("Per arm: aborted / errors / mean steps / tool calls — " +
                  "; ".join(f"{lab}: {s.get('aborted')} / {s.get('tasks_with_errors')} / {s.get('mean_steps')} / {s.get('total_tool_calls')}"
                            for (a, lab), (_a2, s) in zip(ARMS, ab) if s) + ".\n")

    md.append("## Training\n")
    md.append(training_section(runs, logs))
    md.append("")
    md.append("## Data\n")
    md.append(data_section(data))
    md.append("")
    md.append("## Protocol\n")
    md.append("* Sampling follows the Qwen4-35B-A3B model card: thinking mode temperature 1.0 / top_p 0.95 / top_k 20; direct (non-thinking) mode "
              "temperature 0.7 / top_p 0.80 / top_k 20 / presence 1.5; reference suites use the vendored suite's own temperature (greedy for direct suites). "
              "Caps: GPQA 32,768 new tokens; HealthBench 16,384; reference thinking suites 65,536; direct suites 2,048; AutomationBench 65,536-token context, no per-turn cap.")
    md.append("* Engine (identical for every arm): vLLM `qwen4` build from the `vllm/vllm-openai:qwen4` image, BF16 weights, one GPU, "
              "`compilation_config={mode:0, cudagraph_mode:FULL_DECODE_ONLY}`, `gdn_prefill_backend=triton`, FP8 indexer KV, PLE n-gram table on host/disk, "
              "no prefix caching, seed 0. Looped arms load the vendored `LoopedQwen4MoeForCausalLM` plugin (`VLLM_LOOPED_NUM_PASSES`, `VLLM_LOOPED_CD_OMEGA=0.0`).")
    md.append("* Code grading (reference suites, RLVR rollouts) runs as the unprivileged `grader` user with address-space / CPU / file / process limits "
              "(`scripts/as_grader.sh`, `scripts/sandbox_sitecustomize.py`); there is no container sandbox on this instance.")
    md.append("* Nothing in the recipe, the sampling or the caps differs between arms; each arm is one topology in its own engine.\n")
    md.append("## Benchmarks deliberately not run\n")
    md.append(NOT_RUN)
    md.append("")
    (out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    done = sum(1 for k in summaries)
    print(f"[results] wrote {out / 'RESULTS.md'}, {out / 'chart.png'}, {len(list(raw.rglob('*')))} raw files; {done} (suite, arm) summaries "
          f"over {len(all_rows)} benchmarks x {len(ARMS)} arms")


if __name__ == "__main__":
    main()
