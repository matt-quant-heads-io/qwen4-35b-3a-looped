#!/usr/bin/env python3
"""Launch artefacts of the study, drawn from the same data as the headline section of results/RESULTS.md:

  results/launch/headline_table.md            the two published tables: the comparison against Qwen's published figures in its launch form
                                              (make_results.official_markdown(launch=True): the three benchmarks the graphs draw, no stock
                                              column, the stock figures in its notes) and the strict six-suite table, identical to
                                              RESULTS.md's (stock measured here; the card publishes no figure for those suites)
  results/launch/headline_table.{svg,png}     both tables as one image (for a post or a thread)
  results/launch/summary_card.{svg,png}       a 1600 x 900 (16:9) card per serving precision of the adapters whose strict stock / 2x / 3x cells
  results/launch/summary_card_fp8.{svg,png}   are all measured: the comparison against Qwen's figures on top, the strict six suites below
  results/launch/LAUNCH_COPY.md               the post text and the model-card blurb, every number filled from the data

    /opt/vllm/bin/python scripts/study/launch_kit.py [--bench /dev/shm/bench/adapter_study] [--out results/launch]

Nothing is typed in: a cell not yet graded renders as `pending` and the copy names it instead of guessing; Qwen's published figures are
make_results.py's transcription of the model card's chart (OFFICIAL_QWEN4_35B), their source stated in every artefact, and every
difference printed in the comparison is to Qwen's published figure (the reference since the author's order of 2026-12-06 ≈ 11:05 UTC); the
stock measured here is not drawn and the two agentic suites are left out of every launch artefact (the author's order of 2026-12-06 ≈ 22:40
UTC: make_results.CHART_OMIT_SUITES, stock_note -- the stock figures stand in the notes as the protocol gap), and every difference in the
strict table is to the stock FP8 release measured here.
Styling: the look of the Qwen team's release charts (make_results.py: grouped_bars_svg and the QS inks); the card is that chart at
16:9 and the table image uses the same inks.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import make_results as MR  # noqa: E402

HUB_REPO = "https://huggingface.co/Msip/Looped-Qwen4-35B-A3B"
FAMILIES = (("bf16", "BF16", "stock_fp8", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3"),      # (key, the adapters' serving precision, baseline, 2x, 3x, 2x + LoopCD, 3x + LoopCD)
            ("fp8", "FP8", "stock_fp8", "loop_t2_fp8", "loop_t3_fp8", "loopcd_t2_fp8", "loopcd_t3_fp8"))   # the measured baseline of both is the stock FP8 release
ADAPTER_COLS = (("t2", "2x"), ("t3", "3x"), ("cd2", "2x+LoopCD"), ("cd3", "3x+LoopCD"))
Cell = Tuple[str, Optional[str], str, int, str]   # (text, small print under it or None, colour, weight, colour of the small print)


def png(svg_path: Path, png_path: Path, zoom: float = 2.0) -> None:
    if shutil.which("rsvg-convert") is None:
        raise SystemExit("rsvg-convert not found (apt-get install -y librsvg2-bin)")
    subprocess.run(["rsvg-convert", "-z", str(zoom), str(svg_path), "-o", str(png_path)], check=True)


def fmt(v: Optional[float]) -> str:
    return "pending" if v is None else f"{v:.1f}"


def delta_colour(d: Optional[float]) -> str:
    Q = MR.QS
    return Q["flat"] if d is None else (Q["up"] if d >= 0.05 else (Q["down"] if d <= -0.05 else Q["flat"]))


def table_block(out: List[str], y: float, *, title: str, subtitle: str, cols: List[Tuple[str, str, str]], rows: List[Tuple[str, bool, List[Cell]]],
                foot: List[str], W_: int, left: int, label_w: int) -> float:
    """Append one table (title, subtitle, a header band, zebra rows, footnotes) starting at y; returns the y below it.
    cols: (first header line, second header line or "", colour); rows: (label, bold rule above, cells)."""
    Q = MR.QS
    row_h = 34
    cw = (W_ - 2 * left - label_w) / len(cols)
    out.append(f'<text x="{left}" y="{y + 20}" font-family="{MR.FONT_SANS}" font-size="20" font-weight="700" fill="{Q["ink"]}">{MR._esc(title)}</text>')
    y += 28
    for sl in textwrap.wrap(subtitle, int((W_ - 2 * left) / 6.4), break_on_hyphens=False):
        y += 17
        out.append(f'<text x="{left}" y="{y}" font-family="{MR.FONT_SANS}" font-size="12.5" fill="{Q["sub"]}">{MR._esc(sl)}</text>')
    y += 32
    out.append(f'<rect x="{left}" y="{y - 22}" width="{W_ - 2 * left}" height="{row_h}" rx="4" fill="{Q["band"]}"/>')
    for j, (l1, l2, col) in enumerate(cols):
        x = left + label_w + j * cw + cw / 2
        out.append(f'<text x="{x:.1f}" y="{y - 8 if l2 else y - 1}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="11.5" font-weight="700" fill="{col}">{MR._esc(l1)}</text>')
        if l2:
            out.append(f'<text x="{x:.1f}" y="{y + 5}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="11" font-weight="600" fill="{col}">{MR._esc(l2)}</text>')
    y += row_h
    for i, (lab, rule, cells) in enumerate(rows):
        if rule:
            out.append(f'<line x1="{left}" y1="{y - 20}" x2="{W_ - left}" y2="{y - 20}" stroke="{Q["frame"]}" stroke-width="1"/>')
        elif i % 2 == 1:
            out.append(f'<rect x="{left}" y="{y - 20}" width="{W_ - 2 * left}" height="{row_h}" fill="{Q["zebra"]}"/>')
        out.append(f'<text x="{left + 8}" y="{y}" font-family="{MR.FONT_SANS}" font-size="13" font-weight="{700 if rule else 600}" fill="{Q["ink"]}">{MR._esc(lab)}</text>')
        for j, (text, small, col, weight, small_col) in enumerate(cells):
            x = left + label_w + j * cw + cw / 2
            size = 11.5 if text == "pending" else 13.5
            out.append(f'<text x="{x:.1f}" y="{y}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="{size}" font-weight="{weight}" fill="{col}">{MR._esc(text)}</text>')
            if small:
                out.append(f'<text x="{x:.1f}" y="{y + 11}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="10" font-weight="600" fill="{small_col}">{MR._esc(small)}</text>')
        y += row_h
    y += 4
    for l in foot:
        y += 16
        out.append(f'<text x="{left}" y="{y}" font-family="{MR.FONT_SANS}" font-size="12" fill="{Q["sub"]}">{MR._esc(l)}</text>')
    return y + 14


def launch_pending(official: Dict[str, Any]) -> List[str]:
    """official["pending"] without the cells of the suites the launch artefacts leave out (make_results.CHART_OMIT_SUITES)."""
    omit = {r["label"] for r in official["rows"] if r["suite"] in MR.CHART_OMIT_SUITES}
    return [p for p in official["pending"] if p.split(" / ", 1)[-1] not in omit]


def official_table(official: Dict[str, Any], *, W_: int, left: int) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, bool, List[Cell]]], List[str]]:
    """Columns, rows and footnotes of the comparison against Qwen's published figures in its launch form: the benchmarks the graphs draw
    (make_results.chart_rows), Qwen's figure and the adapter columns -- no stock column (author's order of 2026-12-06 ≈ 22:40 UTC); the stock
    figures stand in the footnotes as the protocol gap."""
    Q = MR.QS
    cols: List[Tuple[str, str, str]] = [("Qwen's", "published figure", Q["pub_text"])]
    for _k, flab, *_ in FAMILIES:
        cols += [(flab, lab, Q["t2_text"] if "2x" in lab else Q["t3_text"]) for _s, lab in ADAPTER_COLS]
    rows: List[Tuple[str, bool, List[Cell]]] = []
    for r in MR.chart_rows(official):
        o = r["official"]
        ref = float(o["value"])                                              # the reference of every difference: Qwen's figure
        cells: List[Cell] = [(f"{o['value']:.1f}", o["label"] if o["label"] != MR._short(r["label"]) else None, Q["pub_text"], 700, Q["sub"])]
        for fam, *_ in FAMILIES:
            f = r["families"][fam]
            for k, lab in ADAPTER_COLS:
                v = f["values"].get(k)
                col = Q["t2_text"] if "2x" in lab else Q["t3_text"]
                if v is None:
                    cells.append(("pending", None, Q["sub"], 400, Q["sub"]))
                else:
                    d = v - ref
                    cells.append((f"{v:.1f}{f['flags'].get(k, '')}", None if d is None else f"{d:+.1f}", col, 700, delta_colour(d)))
        rows.append((r["label"], False, cells))
    src = official["source"]
    foot = [l for s_ in (
        f"Qwen's published figure: Qwen4-35B-A3B's score in its model card's benchmark chart (read {src['read']}; Qwen's own harness, precision and budget not stated; AutomationBench-AA "
        "cited from Artificial Analysis) -- transcribed, not re-run. Small print under each adapter value: difference to Qwen's published figure, points. " + MR.stock_note(official),
        "Protocol here: GPQA = GPQA Diamond, 198 questions, thinking xhigh, 32k cap, final answer read by the LLM grader; † HealthBench Professional: the public set, 525 conversations, "
        "simple-evals rubric template, non-official LLM grader, thinking high, 16k cap; ‡ AutomationBench: the public set (600 tasks, 6 domains), not the AA variant. "
        "* regex-read score (LLM read pending) · ⚠ partial run. The full comparison, with the stock column"
        + (", Terminal-Bench 4.1 and DeepSWE v1.1" if any(r["suite"] in MR.AGENTIC_SUITES for r in official["rows"]) else "") + ", is the headline table of results/RESULTS.md.")
        for l in textwrap.wrap(s_, int((W_ - 2 * left) / 6.1), break_on_hyphens=False)]
    return cols, rows, foot


def strict_table(data: Dict[str, Any], *, W_: int, left: int) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, bool, List[Cell]]], List[str]]:
    """Columns, rows and footnotes of the strict six-suite table (the stock FP8 release measured here is the baseline of every column)."""
    Q = MR.QS
    cols: List[Tuple[str, str, str]] = []
    for arm, clab, _fam, base in data["cols"]:
        words = clab.replace(" + ", "+").split(" ", 1)
        cols.append((words[0], words[1] if len(words) > 1 else "", Q["stock_text"] if base is None else (Q["t2_text"] if "t2" in arm else Q["t3_text"])))
    rows: List[Tuple[str, bool, List[Cell]]] = []
    for lab, pct, rule in [(r["label"], r["pct"], False) for r in data["rows"]] + [("6-suite macro", data["macro"], True)]:
        cells: List[Cell] = []
        for arm, _clab, _fam, base in data["cols"]:
            v = pct.get(arm)
            col = Q["stock_text"] if base is None else (Q["t2_text"] if "t2" in arm else Q["t3_text"])
            if v is None:
                cells.append(("pending", None, Q["sub"], 400, Q["sub"]))
                continue
            bv = pct.get(base) if base else None
            d = None if bv is None else v - bv
            cells.append((f"{v:.1f}", None if d is None else f"{d:+.1f}", col, 700 if base is not None else 400, delta_colour(d)))
        rows.append((lab, rule, cells))
    foot = [l for s_ in (
        "stock FP8: the unmodified official FP8 checkpoint, no adapter -- the baseline of every column (the BF16 snapshot under the same rule: the table notes in RESULTS.md). "
        "BF16 2x / 3x: this study's adapters served on the BF16 base at the depth they were trained for; FP8 2x / 3x: the same adapters on the FP8 checkpoint; + LoopCD: "
        "inference-time LoopCD-Hidden (ω 0.20 at 2x, 0.15 at 3x). Small print under each value: difference to stock FP8, points.",
        f"Strict rule: a completion counts only if correct, stopped by itself and at most {data['cap']:,} new tokens. LiveCodeBench v6 on a seeded stratified 60 and a fixed "
        "hard 33 of its 175 problems; AIME: the 30 official problems of each year; HumanEval+ and HumanEvalFix: all 164. One run per cell; sampling temperature 1.0 / top_p 0.95 / "
        "top_k 20, seed 42 + item. Full protocol and raw records: " + HUB_REPO.split("//")[1])
        for l in textwrap.wrap(s_, int((W_ - 2 * left) / 6.1), break_on_hyphens=False)]
    return cols, rows, foot


def tables_svg(official: Dict[str, Any], data: Dict[str, Any]) -> str:
    """Both published tables as one image: against Qwen's published figures, then the strict six suites."""
    Q = MR.QS
    W_, left = 1240, 36
    body: List[str] = []
    y = 26.0
    cols, rows, foot = official_table(official, W_=W_, left=left)
    y = table_block(body, y, title="Looped Qwen4-35B-A3B against Qwen's published figures (%)",
                    subtitle=f"{MR.mixed_sentence(official, data, style='short')}. {MR.NUM_WORDS.get(len(MR.chart_rows(official)), str(len(MR.chart_rows(official)))).capitalize()} benchmarks of the Qwen4-35B-A3B model card's chart, "
                             "run here under this study's protocol: Qwen's figure, then the adapters at 2 and 3 passes (with and without LoopCD) served in BF16 and in FP8. "
                             "Every difference is to Qwen's published figure; the stock model measured here is in the footnote (the protocol gap).",
                    cols=cols, rows=rows, foot=foot, W_=W_, left=left, label_w=236)
    y += 10
    cols, rows, foot = strict_table(data, W_=W_, left=left)
    y = table_block(body, y, title="Strict scoring on six public suites the model card does not report (%)",
                    subtitle=f"Every cell is this study's own run: correct, stopped by itself, at most {data['cap']:,} new tokens; one run per cell. Qwen publishes no figure "
                             "for these suites, so every column is compared with the stock FP8 release measured here.",
                    cols=cols, rows=rows, foot=foot, W_=W_, left=left, label_w=236)
    H = int(y)
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_}" height="{H}" viewBox="0 0 {W_} {H}">', f'<rect width="{W_}" height="{H}" fill="{Q["bg"]}"/>']
    return "\n".join(head + body + ["</svg>"])


def family_complete(data: Dict[str, Any], fam: tuple) -> bool:
    _k, _lab, stock, t2, t3, *_ = fam
    return all(r["pct"][a] is not None for r in data["rows"] for a in (stock, t2, t3))


def card_svg(official: Dict[str, Any], data: Dict[str, Any], fam: tuple) -> str:
    """The published comparison of one serving precision as a 16:9 card (1600 x 900): on top the three benchmarks Qwen reports that the graphs
    draw (Qwen's figure dashed, the four adapter arms; no stock bar, its figures in the notes), below the strict six suites and their macro; on
    top the difference to Qwen's figure above every adapter bar, below the difference to the stock FP8 release; a cell not yet graded is marked
    pending."""
    key, flab, *_ = fam
    return MR.build_card_svg(
        official, data, key, width=1600, height=900, title_size=24,
        title="Looped Qwen4-35B-A3B: the core layers run 2× or 3× per token",
        subtitle=f"{MR.mixed_sentence(official, data, style='short')} · Two small adapters (one per depth) re-run layers 12–27 of the stock model; base weights untouched, training data self-distilled from it · adapters served in "
                 f"{flab} · top row: differences to Qwen's published figure · bottom row: to the stock FP8 release measured here",
        notes=("Dashed bar: Qwen4-35B-A3B's published figure, the top row's reference (its model card's chart, read 2026-12-06; Qwen's own harness, precision and budget not stated). "
               + MR.stock_note(official, " in the top row") + " Top row: GPQA Diamond here, 198 Q; † HealthBench Professional: "
               "the public set, non-official grader; ‡ AutomationBench: the public set, not the AA variant Qwen cites.",
               f"Bottom row: a completion counts only if correct, stopped by itself and at most {data['cap']:,} new tokens; one problem = 1.7 / 3.0 / 3.3 / 3.3 / 0.6 / 0.6 points on the six "
               "suites, so a one-problem move is noise. + LoopCD: the same adapters with inference-time LoopCD-Hidden (ω 0.20 at 2 passes, 0.15 at 3), nothing retrained."),
        footer_left=HUB_REPO.split("//")[1] + " · full tables, protocol, raw per-item records",
        footer_right="open-channel loop adapters · each adapter trained at one depth and served at that depth",
    )


def copy_md(official: Dict[str, Any], data: Dict[str, Any], cards: List[str]) -> str:
    rows = data["rows"]; m = data["macro"]
    src = official["source"]
    lines = ["# Launch copy", "",
             "Generated by `scripts/study/launch_kit.py` from the same data as the headline section of results/RESULTS.md: the comparison against Qwen's published figures",
             "(the model card's chart, transcribed in make_results.py) and the strict re-scoring JSONs. Every measured number below is this study's own; in the comparison every",
             "difference is to Qwen's published figure (the stock measured here is quoted, not drawn: the protocol gap; the two agentic suites are left out of the launch",
             "artefacts -- the author's order of 2026-12-06 ≈ 22:40 UTC), in the strict table to the stock FP8 release. Do not edit numbers by hand -- re-run the script.", ""]
    pend = data["pending"] + launch_pending(official)
    if pend:
        lines += ["**Pending cells (not yet graded or re-scored; the copy below says `pending` where it would use them):** " + "; ".join(pend), ""]
    else:
        lines += ["All cells measured.", ""]
    lines += ["**Moral of the post** (author's direction of 2026-12-07, verbatim \"I think the moral of the post should be results are mixed\"; the reading below is computed from the two tables by `make_results.py mixed_reading`): "
              + MR.mixed_sentence(official, data, style="plain"), ""]

    def d(a, b):
        return None if (a is None or b is None) else a - b

    def pts(v):
        return "pending" if v is None else f"{v:+.1f}"

    bf = ("stock_fp8", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3")      # every strict column against the stock FP8 release
    fp = ("stock_fp8", "loop_t2_fp8", "loop_t3_fp8", "loopcd_t2_fp8", "loopcd_t3_fp8")
    lines += ["## Post thread (draft)", ""]
    mr = MR.mixed_reading(official, data)
    labels = {arm: lab for arm, lab, _f, _b in MR.HUB_COLS}
    ahead = ("no arm is ahead of the stock on every row" if not mr["always_up"] else "ahead of the stock on every row: " + ", ".join(labels.get(a, a) for a in mr["always_up"]))
    lines.append(f"1/ Looped Qwen4-35B-A3B: two small adapters (one per depth) that let the model run its core layers (12–27) two or three times per token. "
                 f"Trained at one depth, served at that depth; base weights untouched, LoRA frozen at zero; training data self-distilled from the stock model. "
                 f"The upshot, before the numbers: results are mixed -- {MR.mixed_sentence(official, data, style='short')[len('Mixed result: '):]}; {ahead}. "
                 f"Weights, protocol and raw per-item records: {HUB_REPO}")
    lines.append("")
    per, stocks = [], []
    for r in MR.chart_rows(official):
        o, st = r["official"], r["stock"]
        f = r["families"]["bf16"]["values"]
        ref = float(o["value"])
        per.append(f"{MR._short(r['label'])}: Qwen's published figure {o['value']:.1f}{' (' + o['label'] + ')' if o['label'] != MR._short(r['label']) else ''}; "
                   f"adapters served in BF16: 2x {fmt(f['t2'])} ({pts(d(f['t2'], ref))}), 3x {fmt(f['t3'])} ({pts(d(f['t3'], ref))})")
        stocks.append(f"{MR._short(r['label'])} {fmt(st)} ({pts(d(st, ref))}{', BF16 run' if r['stock_src'] == 'bf16' else ''})")
    n_ran = MR.NUM_WORDS.get(len(per), str(len(per)))
    lines.append(f"2/ Against Qwen's published figures (the model card's chart, read {src['read']}) on {n_ran} of its benchmarks, under this study's own "
                 "protocol -- every difference in parentheses is to Qwen's figure: " + "; ".join(per) + ". The unmodified stock model measured here under the same protocol: "
                 + "; ".join(stocks) + " -- the protocol gap, which every adapter figure carries; an adapter's own effect is its figure minus the stock's. "
                 "(GPQA here = GPQA Diamond; HealthBench with a non-official grader; AutomationBench = the public set, not the AA variant.)")
    lines.append("")
    lines.append(f"3/ Six more public suites the card does not report, strict scoring (correct, stopped by itself, ≤ {data['cap']:,} new tokens), one run per cell, everything "
                 f"measured on the same machine. 6-suite macro vs the stock FP8 release ({fmt(m[bf[0]])}): adapters served in BF16, 2 passes {fmt(m[bf[1]])} "
                 f"({pts(d(m[bf[1]], m[bf[0]]))}) → 3 passes {fmt(m[bf[2]])} ({pts(d(m[bf[2]], m[bf[0]]))}).")
    lines.append("")
    per = []
    for r in rows:
        per.append(f"{r['label']}: stock {fmt(r['pct'][bf[0]])}, 2x {fmt(r['pct'][bf[1]])} ({pts(d(r['pct'][bf[1]], r['pct'][bf[0]]))}), 3x {fmt(r['pct'][bf[2]])} ({pts(d(r['pct'][bf[2]], r['pct'][bf[0]]))})")
    lines.append("4/ Per suite (adapters served in BF16, points vs the stock FP8 release): " + "; ".join(per) + ".")
    lines.append("")
    ups = sorted([(d(r["pct"][a], r["pct"][bf[0]]), r["label"], "2x" if a == bf[1] else "3x") for r in rows for a in (bf[1], bf[2]) if d(r["pct"][a], r["pct"][bf[0]]) is not None], reverse=True)
    if ups:
        best = ups[0]; worst = ups[-1]
        lines.append(f"5/ Largest move up: {best[1]} at {best[2]}, {best[0]:+.1f} points. Largest move down: {worst[1]} at {worst[2]}, {worst[0]:+.1f} points. "
                     f"One problem is worth 1.7 / 3.0 / 3.3 / 3.3 / 0.6 / 0.6 points on the six rows, and each cell is a single run -- read the small moves as noise.")
        lines.append("")
    lines.append(f"6/ The same adapters with inference-time LoopCD-Hidden (ω 0.20 at 2x, 0.15 at 3x; nothing retrained), served in BF16, strict macro vs stock FP8: "
                 f"2x + LoopCD {fmt(m[bf[3]])} ({pts(d(m[bf[3]], m[bf[0]]))}), 3x + LoopCD {fmt(m[bf[4]])} ({pts(d(m[bf[4]], m[bf[0]]))}).")
    lines.append("")
    if any(m[a] is None for a in fp[1:]):
        lines.append(f"7/ Served from the official FP8 checkpoint, same adapters: strict macro stock FP8 {fmt(m[fp[0]])}; the adapter columns are pending "
                     "(their strict re-scoring has not run yet) -- re-run scripts/study/launch_kit.py once results/raw/strict_rescore/rescore_fp8_arms.json has them.")
    else:
        lines.append(f"7/ Served from the official FP8 checkpoint, same adapters: strict macro stock FP8 {fmt(m[fp[0]])} → 2x {fmt(m[fp[1]])} ({pts(d(m[fp[1]], m[fp[0]]))}) → "
                     f"3x {fmt(m[fp[2]])} ({pts(d(m[fp[2]], m[fp[0]]))}); with LoopCD 2x {fmt(m[fp[3]])} ({pts(d(m[fp[3]], m[fp[0]]))}), 3x {fmt(m[fp[4]])} ({pts(d(m[fp[4]], m[fp[0]]))}).")
    lines.append("")
    lines.append(f"8/ Under this study's own, looser scoring rule (65,536-token caps, AIME read by an LLM grader) the full {MR.N_BENCH}-benchmark table is in results/RESULTS.md, "
                 "with parity and causality checks of the serving path, the self-distillation recipe, and the list of benchmarks deliberately not run (with Qwen's published figures for them).")
    lines.append("")
    lines.append("9/ " + MR.mixed_sentence(official, data, style="plain"))
    lines += ["", "## Model-card blurb (one paragraph)", ""]
    gp = next((r for r in official["rows"] if r["suite"] == "gpqa_diamond"), None)
    gp_txt = ""
    if gp is not None:
        f = gp["families"]["bf16"]["values"]
        gp_txt = (f" On GPQA Diamond, which the model card reports as GPQA {gp['official']['value']:.1f}, the stock model measured here scores {fmt(gp['stock'])} and the "
                  f"adapters served in BF16 {fmt(f['t2'])} (2x) / {fmt(f['t3'])} (3x) under the same protocol.")
    lines.append(f"Two Open-Channel Phase A adapters for `Qwen/Qwen4-35B-A3B` that re-run the core layers (L12..27) at two or three passes per token: a 4-stream "
                 f"Hyper-Connection workspace entry plus four cross-pass mixers at the sparse-attention boundaries (L15/19/23/27); every LoRA matrix is zero, so at "
                 f"T=1 the adapter is the stock network. Each adapter was trained at one depth on self-distilled data and is served at that depth.{gp_txt} Under strict "
                 f"scoring (correct, stopped by itself, ≤ {data['cap']:,} new tokens; one run per cell) the 6-suite macro of the stock FP8 release is {fmt(m[bf[0]])}; the adapters "
                 f"served in BF16 score 2x {fmt(m[bf[1]])} / 3x {fmt(m[bf[2]])}, served on the FP8 checkpoint 2x {fmt(m[fp[1]])} / 3x {fmt(m[fp[2]])}. {MR.mixed_sentence(official, data, style='plain')} Every measured figure is this "
                 f"study's own; in the comparison against Qwen's published figures every difference is to Qwen's figure (the stock measured here carries the protocol gap), in the strict table to the stock FP8 release. The full tables, "
                 f"protocol, deviations and raw records are in `results/`.")
    lines += ["", "## Files", ""]
    lines.append("* `results/chart.png` -- against Qwen's published figures: GPQA, HealthBench Professional and AutomationBench, the adapters served in BF16 and in FP8 (one panel "
                 "each), Qwen's figure dashed as the only reference, the differences to it above the adapter bars; the stock measured here is in the notes, not drawn, and the two "
                 "agentic suites are not drawn (the Hub card's hero image)")
    lines.append("* `results/chart_strict.png` -- the strict six-suite table as a chart: both serving precisions, every column against the stock FP8 release")
    lines.append("* `results/launch/headline_table.png` -- both published tables as one image (the comparison in its launch form: no stock column, no agentic rows; then the strict table)")
    for c in cards:
        lines.append(f"* `results/launch/{c}` -- 16:9 summary card (both parts, one serving precision)")
    lines.append(f"* `results/chart_full_protocol.png` -- this study's own protocol, {len(MR.charted(MR.CHART_BENCHMARKS + MR.REF_SUITES))} benchmarks x the five BF16 arms "
                 "(Qwen's figure dashed where the card reports the benchmark)")
    lines.append("* `results/chart_full_protocol_fp8.png` -- the same five arms served from the official FP8 checkpoint")
    lines.append("* `results/chart_full_protocol_other_arms.png` -- the GLM-style adapter and the two Rapid-MLX ablations vs stock, both families")
    return "\n".join(lines) + "\n"


def load_official(bench: Path) -> Dict[str, Any]:
    """The comparison against Qwen's figures from the bench directory's summaries (the same loaders as make_results.py main())."""
    arms = [a for a, _ in MR.ARMS]
    lc_arms = [t for t, *_ in MR.LOOPCD_ARMS]
    glm_arms = [t for t, *_ in MR.GLM_ARMS]
    abl_arms = [t for t, *_ in MR.ABLATION_ARMS]
    fp8_arms = [t for t, *_ in MR.FP8_ARMS]
    summaries, _ = MR.load_summaries(bench, arms, quiet_skip=lc_arms + glm_arms + abl_arms + fp8_arms)
    lc, _ = MR.load_summaries(bench, lc_arms, quiet_skip=arms + glm_arms + abl_arms + fp8_arms)
    fp8, _ = MR.load_summaries(bench, fp8_arms, quiet_skip=arms + lc_arms + glm_arms + abl_arms)
    second, _ = MR.load_second_grader(bench, arms)
    fp8_second, _ = MR.load_second_grader(bench, fp8_arms)
    return MR.official_comparison_data({**summaries, **lc}, fp8, second, fp8_second)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="/dev/shm/bench/adapter_study")
    ap.add_argument("--out", default=str(ROOT / "results" / "launch"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = Path(args.bench)
    data = MR.hub_table_data(bench)
    official = load_official(bench)
    (out / "headline_table.md").write_text("## Against Qwen's published figures (%)\n\n"
                                           + MR.official_markdown(official, launch=True) + "\n## Strict scoring on six public suites the model card does not report (stock measured here, %)\n\n"
                                           + MR.hub_headline_markdown(data) + "\n" + MR.mixed_sentence(official, data) + "\n", encoding="utf-8")
    (out / "headline_table.svg").write_text(tables_svg(official, data), encoding="utf-8")
    png(out / "headline_table.svg", out / "headline_table.png")
    cards: List[str] = []
    for fam in FAMILIES:
        name = "summary_card" + ("_fp8" if fam[0] == "fp8" else "")
        if not family_complete(data, fam):
            print(f"[launch] {name}: the {fam[1]} family's strict stock / 2x / 3x cells are not all measured yet; no card")
            for ext in (".svg", ".png"):
                if (out / (name + ext)).exists():
                    (out / (name + ext)).unlink()
            continue
        (out / f"{name}.svg").write_text(card_svg(official, data, fam), encoding="utf-8")
        png(out / f"{name}.svg", out / f"{name}.png", zoom=1.25)
        cards.append(f"{name}.png")
    (out / "LAUNCH_COPY.md").write_text(copy_md(official, data, cards), encoding="utf-8")
    print(f"[launch] wrote {out}: headline_table.{{md,svg,png}}, {', '.join(cards) or 'no summary card yet'}, LAUNCH_COPY.md; "
          f"{len(data['pending'])} pending strict cell(s), {len(launch_pending(official))} pending cell(s) against Qwen's figures (the launch form)")


if __name__ == "__main__":
    main()
