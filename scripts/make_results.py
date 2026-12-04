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

Chart: grouped bars per benchmark, four arms in a fixed categorical order (stock blue, 2x orange, 3x aqua,
control yellow -- the palette validated with the dataviz skill's checker; adjacent-pair CVD dE 11.8, hairline
grid, legend + value labels because three of the hues sit below 3:1 on white).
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
def draw_chart(panels: Sequence[Tuple[str, List[Tuple[str, str, str]]]], summaries: Dict[Tuple[str, str], dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

    fig_w, fig_h, dpi = 15.0, 9.0, 200
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=SURFACE)
    plt.rcParams["font.family"] = "DejaVu Sans"
    left, width = 0.055, 0.925
    layout = [(0.57, 0.30), (0.10, 0.34)]  # (bottom, height) in figure fraction, top panel first
    y_max = 108.0

    for (title, groups), (bottom, height) in zip(panels, layout):
        ax = fig.add_axes([left, bottom, width, height], facecolor=SURFACE)
        n = len(groups)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(0, y_max)
        ax_w_px = width * fig_w * dpi
        ax_h_px = height * fig_h * dpi
        dx = n / ax_w_px  # data units per px
        dy = y_max / ax_h_px
        group_px = ax_w_px / n
        bar_px = min(24.0, max(6.0, (0.70 * group_px - 3 * 2) / len(ARMS)))
        bar_w, gap = bar_px * dx, 2 * dx
        total = len(ARMS) * bar_w + (len(ARMS) - 1) * gap
        r_px = min(4.0, bar_px / 2)
        for gi, (suite, label, _note) in enumerate(groups):
            start = gi - total / 2
            for ai, (arm, _arm_label) in enumerate(ARMS):
                x0 = start + ai * (bar_w + gap)
                v = score_of(summaries.get((suite, arm)))
                if v is None:
                    ax.text(x0 + bar_w / 2, 1.0, "—", ha="center", va="bottom", fontsize=7, color=TEXT2)
                    continue
                h_px = v / dy
                if h_px >= 2 * r_px + 2:
                    # 4px rounded data-end; the box extends below the baseline and is clipped there -> square bottom
                    patch = FancyBboxPatch((x0, -r_px * dy), bar_w, v + r_px * dy,
                                           boxstyle=f"round,pad=0,rounding_size={r_px * dx}", mutation_aspect=dy / dx,
                                           facecolor=COLORS[arm], edgecolor="none", linewidth=0, clip_on=True)
                else:
                    patch = Rectangle((x0, 0), bar_w, v, facecolor=COLORS[arm], edgecolor="none", linewidth=0)
                ax.add_patch(patch)
                ax.text(x0 + bar_w / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3, color=TEXT2)
        ax.set_xticks(range(n))
        ax.set_xticklabels([f"{lab}\n{note}" for _s, lab, note in groups], fontsize=7.6, color=TEXT1, linespacing=1.25)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_yticks(range(0, 101, 20))
        ax.set_yticklabels([str(t) for t in range(0, 101, 20)], fontsize=7, color=TEXT2)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.spines["bottom"].set_linewidth(0.6)
        ax.set_ylabel("accuracy / score (%)", fontsize=7.5, color=TEXT2, labelpad=6)
        ax.set_title(title, loc="left", fontsize=9.5, color=TEXT1, pad=8)

    handles = [Patch(facecolor=COLORS[a], edgecolor="none", label=lab) for a, lab in ARMS]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.985), ncol=len(ARMS), frameon=False,
               fontsize=8.5, handlelength=1.2, handleheight=0.9, labelcolor=TEXT1)
    fig.text(0.055, 0.965, "Looped Qwen4-35B-A3B — stock vs 2x vs 3x loops vs single-pass LoRA control", fontsize=12.5, color=TEXT1, weight="bold")
    fig.text(0.055, 0.937, "Same BF16 base and sampling for every arm; 1x is the stock model by the parity proof. "
             "† non-official grader (stock Qwen4 at low effort), not comparable to the published chart.  "
             "‡ public Zapier set, not the private AutomationBench-AA.  — = not run.",
             fontsize=7.6, color=TEXT2)
    fig.savefig(out_png, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)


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
    draw_chart([("Chart benchmarks", chart_rows), ("Reference suites (vendored vllm_eval_uncapped, full-external protocol)", ref_rows)],
               summaries, out / "chart.png")

    # ---- markdown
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
