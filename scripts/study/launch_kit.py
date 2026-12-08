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
import re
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


def copy_md(official: Dict[str, Any], data: Dict[str, Any], cards: List[str], glm: Optional[Dict[str, Any]] = None) -> str:
    """The launch copy (author's directions of 2026-12-07 and 2026-12-08): a short, plain thread framed as an ablation write-up -- bolted-on
    looping is not clearly additive; the axes serving precision, 2x, 3x, LoopCD on or off; the tally; the GLM-5.4-style arm; the checkpoints --
    and a short model-card blurb, every number computed from the tables."""
    rows = data["rows"]; m = data["macro"]
    mr = MR.mixed_reading(official, data)
    lines = ["# Launch copy", "",
             "Generated by `scripts/study/launch_kit.py` from the same data as the headline section of results/RESULTS.md (the comparison against Qwen's published",
             "figures, the strict re-scoring JSONs and, for the GLM-style arm, the full-protocol summaries). Every number is this study's own measurement or Qwen's",
             "published figure; the two agentic suites are left out of the launch artefacts (author's orders of 2026-12-06). Framed as an ablation write-up, short and",
             "plain (author's directions of 2026-12-07 and 2026-12-08). Do not edit numbers by hand -- re-run the script.", ""]
    pend = data["pending"] + launch_pending(official)
    if pend:
        lines += ["**Pending cells (not yet graded or re-scored; the copy below says `pending` where it would use them):** " + "; ".join(pend), ""]
    else:
        lines += ["All cells measured.", ""]

    def d(a, b):
        return None if (a is None or b is None) else a - b

    def pts(v):
        return "pending" if v is None else f"{v:+.1f}"

    bf = ("stock_fp8", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3")      # every strict column against the stock FP8 release
    fp = ("stock_fp8", "loop_t2_fp8", "loop_t3_fp8", "loopcd_t2_fp8", "loopcd_t3_fp8")
    sbm = (data.get("stock_bf16") or {}).get("macro")
    stock_bf = fmt(sbm) if sbm is not None else f"{fmt(m[bf[0]])} (FP8)"
    lines += ["## Post thread", ""]
    lines.append("1/ It's not clear that looping bolted onto an existing model (vs training with loops from scratch) is additive. Some ablations on Qwen4-35B-A3B: "
                 "FP8 vs BF16 serving, 2x loop, 3x loop, with and without LoopCD. Numbers below; all checkpoints on HF (last tweet).")
    lines.append("")
    lines.append("2/ Setup: two small adapters (one per depth) re-run layers 12–27 two or three times per token. Base weights untouched, trained on the model's own "
                 "outputs, served on the BF16 and on the official FP8 checkpoint. Strict scoring, one run per cell.")
    lines.append("")
    cmp = []
    for r in MR.chart_rows(official):
        f = r["families"]["bf16"]["values"]
        cmp.append(f"{MR._short(r['label']).replace('Professional', 'Pro').replace('GPQA Diamond', 'GPQA')} {fmt(f['t2'])} / {fmt(f['t3'])} vs {fmt(r['stock'])}")
    pub = " / ".join(f"{r['official']['value']:.1f}" for r in MR.chart_rows(official))
    lines.append(f"3/ 2x vs 3x, BF16. Strict 6-suite average: stock {stock_bf}, 2x {fmt(m[bf[1]])}, 3x {fmt(m[bf[2]])}. Model-card benchmarks vs the stock measured here: "
                 + "; ".join(cmp) + f". Qwen publishes {pub}: that gap is the setup.")
    lines.append("")
    pairs = [(m[bf[i]], m[fp[i]]) for i in range(1, 5) if m[bf[i]] is not None and m[fp[i]] is not None]
    prec = max((abs(x - y) for x, y in pairs), default=None)
    loop_moves = [abs(m[bf[i]] - (sbm if sbm is not None else m[bf[0]])) for i in (1, 2) if m[bf[i]] is not None] + [abs(m[fp[i]] - m[fp[0]]) for i in (1, 2) if m[fp[i]] is not None and m[fp[0]] is not None]
    loop = max(loop_moves, default=None)
    lines.append(f"4/ FP8 vs BF16, same adapters, strict 6-suite average. BF16: stock {stock_bf}, 2x {fmt(m[bf[1]])}, 3x {fmt(m[bf[2]])}. FP8: stock {fmt(m[fp[0]])}, "
                 f"2x {fmt(m[fp[1]])}, 3x {fmt(m[fp[2]])}."
                 + (f" Serving precision alone moves the average by up to {prec:.1f} points; looping by up to {loop:.1f}." if prec is not None and loop is not None else ""))
    lines.append("")
    cd_bf = [d(m[bf[3]], m[bf[1]]), d(m[bf[4]], m[bf[2]])]
    cd_fp = [d(m[fp[3]], m[fp[1]]), d(m[fp[4]], m[fp[2]])]
    def sign_word(ds):
        if any(x is None for x in ds): return None
        if all(round(x, 1) > 0 for x in ds): return "helps"
        if all(round(x, 1) < 0 for x in ds): return "hurts"
        return "mixed"
    sb_, sf_ = sign_word(cd_bf), sign_word(cd_fp)
    verdict = ("" if sb_ is None or sf_ is None else
               (f" {sb_.capitalize()} in BF16, {sf_} in FP8: no consistent direction." if sb_ != sf_ else
                (f" {sb_.capitalize()} in both." if sb_ in ("helps", "hurts") else " No consistent direction.")))
    lines.append(f"5/ LoopCD on / off (inference-time, nothing retrained). BF16: 2x {fmt(m[bf[1]])} → {fmt(m[bf[3]])}, 3x {fmt(m[bf[2]])} → {fmt(m[bf[4]])}. "
                 f"FP8: 2x {fmt(m[fp[1]])} → {fmt(m[fp[3]])}, 3x {fmt(m[fp[2]])} → {fmt(m[fp[4]])}.{verdict}")
    lines.append("")
    labels = {arm: lab for arm, lab, _f, _b in MR.HUB_COLS}
    wins = ("No arm wins everywhere." if not mr["always_up"] else "Above the stock on every row: " + ", ".join(labels.get(a, a) for a in mr["always_up"]) + ".")
    lines.append(f"6/ Over all {mr['n']} adapter cells (both tables, every arm, both precisions): {mr['up']} above the stock model, {mr['down']} below, {mr['level']} unchanged"
                 + (f"; largest moves {mr['max_up']:+.1f} and {mr['max_down']:+.1f}, each one run" if mr["n"] else "") + f". {wins} Bolted-on looping is not clearly additive here."
                 + (f" ({mr['pending']} cells pending.)" if mr["pending"] else ""))
    lines.append("")
    if glm:
        lines.append(f"7/ GLM-5.4-style loop (plain recurrence with damp gates and LoRA), trained the same way on top of the stock model: below stock on {glm['down']} of "
                     f"{glm['n']} benchmarks, above on {glm['up']} (at most {glm['max_up']:+.1f}), mean {glm['mean']:+.1f}. This one clearly needs the loop trained in from the start to add anything.")
        lines.append("")
    lines.append(f"{8 if glm else 7}/ All checkpoints for looped Qwen4-35B-A3B, the eval protocol and the per-item outputs: {HUB_REPO}")
    lines += ["", "## Model-card blurb", ""]
    lines.append(f"Ablations of looping bolted onto `Qwen/Qwen4-35B-A3B`: two Phase A open-channel adapters re-run the core layers (12–27) two or three times per token "
                 f"(base weights untouched, LoRA at zero, each adapter trained at one depth on self-distilled data and served at that depth), across FP8 vs BF16 serving, "
                 f"2x vs 3x loops and LoopCD on or off. Over {mr['n']} measured cells the adapters land above the stock model {mr['up']} times, below it {mr['down']} times and "
                 f"level {mr['level']} times; the strict 6-suite macro is {fmt(m[bf[0]])} for the stock FP8 release, {fmt(m[bf[1]])} / {fmt(m[bf[2]])} for the adapters in BF16 "
                 f"and {fmt(m[fp[1]])} / {fmt(m[fp[2]])} on the FP8 checkpoint, one run per cell."
                 + (f" A GLM-5.4-style loop (plain recurrence with damp gates and LoRA) trained the same way is below stock on {glm['down']} of {glm['n']} full-protocol benchmarks." if glm else "")
                 + " Bolted-on looping is not clearly additive here. Tables, protocol, deviations and raw per-item records are in `results/`.")
    lines += ["", "## Files", ""]
    lines.append("* `results/chart.png` -- the three model-card benchmarks: adapters in BF16 and in FP8, Qwen's figure dashed, the stock model in the notes (the Hub card's hero image)")
    lines.append("* `results/chart_strict.png` -- the strict six suites, both serving precisions, every column against the stock FP8 release")
    lines.append("* `results/launch/headline_table.png` -- both published tables as one image")
    for c in cards:
        lines.append(f"* `results/launch/{c}` -- 16:9 summary card (both parts, one serving precision)")
    lines.append(f"* `results/chart_full_protocol.png` -- this study's own protocol, {len(MR.charted(MR.CHART_BENCHMARKS + MR.REF_SUITES))} benchmarks x the five BF16 arms")
    lines.append("* `results/chart_full_protocol_fp8.png` -- the same five arms served from the official FP8 checkpoint")
    lines.append("* `results/chart_full_protocol_other_arms.png` -- the GLM-style adapter and the two Rapid-MLX ablations vs stock, both families")
    return "\n".join(lines) + "\n"

def glm_reading(bench: Path) -> Optional[Dict[str, Any]]:
    """The GLM-5.4-style arm (plain recurrence with damp gates and LoRA, trained the same way) against stock on the twelve full-protocol
    benchmarks, this study's own protocol, served in BF16: cells above / below / level (sign read at 0.1), the extremes, the mean."""
    glm_arms = [t for t, *_ in MR.GLM_ARMS]
    if not glm_arms:
        return None
    tag = glm_arms[0]
    others = [a for a, _ in MR.ARMS if a != "stock"] + [t for t, *_ in MR.LOOPCD_ARMS] + [t for t, *_ in MR.ABLATION_ARMS] + [t for t, *_ in MR.FP8_ARMS] + glm_arms[1:]
    s, _ = MR.load_summaries(bench, ["stock", tag], quiet_skip=others)
    deltas = []
    for suite, _l, _n in MR.charted(MR.CHART_BENCHMARKS + MR.REF_SUITES):
        a, b = MR.score_of(s.get((suite, tag))), MR.score_of(s.get((suite, "stock")))
        if a is not None and b is not None:
            deltas.append(a - b)
    if not deltas:
        return None
    signs = [round(d, 1) for d in deltas]
    return {"tag": tag, "n": len(deltas), "up": sum(x > 0 for x in signs), "down": sum(x < 0 for x in signs), "level": sum(x == 0 for x in signs),
            "max_up": max(deltas), "max_down": min(deltas), "mean": sum(deltas) / len(deltas)}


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
    (out / "LAUNCH_COPY.md").write_text(copy_md(official, data, cards, glm_reading(bench)), encoding="utf-8")
    print(f"[launch] wrote {out}: headline_table.{{md,svg,png}}, {', '.join(cards) or 'no summary card yet'}, LAUNCH_COPY.md; "
          f"{len(data['pending'])} pending strict cell(s), {len(launch_pending(official))} pending cell(s) against Qwen's figures (the launch form)")


if __name__ == "__main__":
    main()
