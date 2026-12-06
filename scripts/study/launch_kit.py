#!/usr/bin/env python3
"""Launch artefacts of the study, drawn from the same strict re-scoring JSONs as the published headline table (results/RESULTS.md):

  results/launch/headline_table.md            the published table, identical to RESULTS.md's
  results/launch/headline_table.{svg,png}     the table as an image (for a post or a thread)
  results/launch/summary_card.{svg,png}       a 1200 x 675 (16:9) card per precision family whose stock, 2x and 3x cells are all
  results/launch/summary_card_fp8.{svg,png}   measured: the 6-suite macro and each row's difference to that family's stock
  results/launch/LAUNCH_COPY.md               the post text and the model-card blurb, every number filled from the data

    /opt/vllm/bin/python scripts/study/launch_kit.py [--bench /dev/shm/bench/adapter_study] [--out results/launch]

Nothing is typed in: a cell not yet re-scored renders as `pending` and the copy names it instead of guessing.
Styling follows make_results.py's design-system tokens (paper ground, 1 px rings, the serif, flat series tones); --theme dark
renders the dark set under the same file names, so give it its own --out.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import make_results as MR  # noqa: E402

HUB_REPO = "https://huggingface.co/Msip/Looped-Qwen4-35B-A3B"
FAMILIES = (("bf16", "BF16", "stock", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3"), ("fp8", "FP8", "stock_fp8", "loop_t2_fp8", "loop_t3_fp8", "loopcd_t2_fp8", "loopcd_t3_fp8"))


def png(svg_path: Path, png_path: Path, zoom: float = 2.0) -> None:
    if shutil.which("rsvg-convert") is None:
        raise SystemExit("rsvg-convert not found (apt-get install -y librsvg2-bin)")
    subprocess.run(["rsvg-convert", "-z", str(zoom), str(svg_path), "-o", str(png_path)], check=True)


def fmt(v: Optional[float]) -> str:
    return "pending" if v is None else f"{v:.1f}"


def table_svg(data: Dict[str, Any]) -> str:
    cols = list(data["cols"])
    W_, left, pad = 1060, 36, 10
    label_w = 236
    cw = (W_ - 2 * left - label_w) / len(cols)
    row_h, top = 34, 96
    rows = [(r["label"], r["pct"]) for r in data["rows"]] + [("6-suite macro", data["macro"])]
    foot = [l for s_ in (
        "stock BF16 / stock FP8: the unmodified model on the BF16 snapshot / the official FP8 checkpoint. 2x / 3x: this study's adapters at the depth they "
        "were trained for; + LoopCD: inference-time LoopCD-Hidden (ω 0.20 at 2x, 0.15 at 3x). Small print under each value: difference to the family's stock, points.",
        "LiveCodeBench v6 on a seeded stratified 60 and a fixed hard 33 of its 175 problems; AIME: the 30 official problems of each year; HumanEval+ and HumanEvalFix: "
        "all 164. One run per cell; sampling temperature 1.0 / top_p 0.95 / top_k 20, seed 42 + item. Full protocol and raw records: " + HUB_REPO.split("//")[1])
        for l in textwrap.wrap(s_, 158, break_on_hyphens=False)]
    H = top + row_h * (len(rows) + 1) + 22 + 16 * len(foot) + 14
    out: List[str] = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_}" height="{H}" viewBox="0 0 {W_} {H}">',
                      f'<rect width="{W_}" height="{H}" fill="{MR.BG}"/>',
                      f'<text x="{left}" y="40" font-family="{MR.FONT_SANS}" font-size="22" font-weight="{MR.W_DISPLAY}" letter-spacing="-0.01em" fill="{MR.TXT}">Looped Qwen4-35B-A3B · published comparison (strict scoring, %)</text>',
                      f'<text x="{left}" y="64" font-family="{MR.FONT_SANS}" font-size="13" fill="{MR.SUB}">Every cell is this study\'s own run: correct, stopped by itself, at most {data["cap"]:,} new tokens. Each family is compared with its own stock.</text>']
    y = top
    out.append(f'<rect x="{left}" y="{y - 22}" width="{W_ - 2 * left}" height="{row_h}" rx="6" fill="{MR.BG_PANEL_ALT}"/>')
    for j, (arm, clab, fam, base) in enumerate(cols):
        x = left + label_w + j * cw + cw / 2
        col = MR.LIGHT if base is not None else MR.SUB
        words = clab.replace(" + ", "+").split(" ", 1)
        out.append(f'<text x="{x:.1f}" y="{y - 8}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="11.5" font-weight="{MR.W_SEMI}" fill="{col}">{MR._esc(words[0])}</text>')
        if len(words) > 1:
            out.append(f'<text x="{x:.1f}" y="{y + 5}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="11" font-weight="{MR.W_MEDIUM}" fill="{col}">{MR._esc(words[1])}</text>')
    y += row_h
    for i, (lab, pct) in enumerate(rows):
        bold = lab.startswith("6-suite")
        if bold:
            out.append(f'<line x1="{left}" y1="{y - 20}" x2="{W_ - left}" y2="{y - 20}" stroke="{MR.BORDER}" stroke-width="1"/>')
        elif i % 2 == 1:
            out.append(f'<rect x="{left}" y="{y - 20}" width="{W_ - 2 * left}" height="{row_h}" fill="{MR.BG_PANEL_ALT}" opacity="0.6"/>')
        out.append(f'<text x="{left + 8}" y="{y}" font-family="{MR.FONT_SANS}" font-size="13" font-weight="{MR.W_SEMI if bold else MR.W_MEDIUM}" fill="{MR.TXT}">{MR._esc(lab)}</text>')
        for j, (arm, clab, fam, base) in enumerate(cols):
            x = left + label_w + j * cw + cw / 2
            v = pct.get(arm)
            if v is None:
                out.append(f'<text x="{x:.1f}" y="{y}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="11.5" fill="{MR.SUB}">pending</text>')
                continue
            bv = pct.get(base) if base else None
            col = MR.TXT if base is None else (MR.C_T2_TXT if "t2" in arm else MR.C_T3_TXT)
            out.append(f'<text x="{x:.1f}" y="{y}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="13.5" font-weight="{MR.W_SEMI if bold else MR.W_MEDIUM}" font-variant-numeric="tabular-nums" fill="{col}">{v:.1f}</text>')
            if bv is not None:
                d = v - bv
                dc = MR.C_GREEN if d >= 0.05 else (MR.C_CORAL if d <= -0.05 else MR.SUB)
                out.append(f'<text x="{x:.1f}" y="{y + 11}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="10" fill="{dc}">{d:+.1f}</text>')
        y += row_h
    for k, l in enumerate(foot):
        out.append(f'<text x="{left}" y="{H - 14 - 16 * (len(foot) - 1 - k)}" font-family="{MR.FONT_SANS}" font-size="12" fill="{MR.SUB}">{MR._esc(l)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def family_complete(data: Dict[str, Any], fam: tuple) -> bool:
    _k, _lab, stock, t2, t3, *_ = fam
    return all(r["pct"][a] is not None for r in data["rows"] for a in (stock, t2, t3))


def card_svg(data: Dict[str, Any], fam: tuple) -> str:
    key, flab, stock, t2, t3, cd2, cd3 = fam
    W_, H = 1200, 675
    rows = data["rows"]
    m = data["macro"]
    out: List[str] = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_}" height="{H}" viewBox="0 0 {W_} {H}">',
                      f'<rect width="{W_}" height="{H}" fill="{MR.BG}"/>',
                      f'<text x="48" y="54" font-family="{MR.FONT_SANS}" font-size="13" font-weight="{MR.W_REGULAR}" letter-spacing="0.01em" fill="{MR.SUB}">Looped Qwen4-35B-A3B · open-channel loop adapters · {flab} serving</text>',
                      f'<text x="48" y="104" font-family="{MR.FONT_SANS}" font-size="34" font-weight="{MR.W_DISPLAY}" fill="{MR.TXT}" letter-spacing="-0.01em">The core layers, run 2× or 3× per token</text>',
                      f'<text x="48" y="138" font-family="{MR.FONT_SANS}" font-size="15.5" fill="{MR.SUB}">Two small adapters let Qwen4-35B-A3B re-run layers 12–27. Each is trained at one depth and served at that depth;</text>',
                      f'<text x="48" y="160" font-family="{MR.FONT_SANS}" font-size="15.5" fill="{MR.SUB}">base weights untouched, LoRA frozen at zero, training data self-distilled from the stock model.</text>']
    # hero tiles: the 6-suite macro
    tx, ty, tw, th = 48, 200, 150, 112
    tiles = [("stock " + flab, m[stock], MR.TXT, MR.C_STOCK_BAR), ("2 passes", m[t2], MR.C_T2_TXT, MR.C_T2), ("3 passes", m[t3], MR.C_T3_TXT, MR.C_T3)]
    out.append(f'<text x="{tx}" y="{ty - 12}" font-family="{MR.FONT_SANS}" font-size="13" font-weight="{MR.W_MEDIUM}" fill="{MR.TXT}">6-suite macro, strict scoring (%)</text>')
    for i, (lab, v, col, bar) in enumerate(tiles):
        x = tx + i * (tw + 12)
        out.append(f'<rect x="{x}" y="{ty}" width="{tw}" height="{th}" rx="11" fill="{MR.BG_PANEL}" stroke="{MR.RING}" stroke-width="1"/>')
        out.append(f'<rect x="{x + 14}" y="{ty + 14}" width="{tw - 28}" height="4" rx="2" fill="{bar}"/>')
        out.append(f'<text x="{x + 14}" y="{ty + 44}" font-family="{MR.FONT_SANS}" font-size="13" font-weight="{MR.W_MEDIUM}" fill="{MR.SUB}">{MR._esc(lab)}</text>')
        out.append(f'<text x="{x + 14}" y="{ty + 86}" font-family="{MR.FONT_SANS}" font-size="{36 if v is not None else 18}" font-weight="{MR.W_DISPLAY}" font-variant-numeric="tabular-nums" fill="{col}">{fmt(v)}</text>')
        if i > 0 and v is not None and m[stock] is not None:
            d = v - m[stock]
            dc = MR.C_GREEN if d >= 0.05 else (MR.C_CORAL if d <= -0.05 else MR.SUB)
            out.append(f'<text x="{x + tw - 14}" y="{ty + 86}" text-anchor="end" font-family="{MR.FONT_SANS}" font-size="14" font-weight="{MR.W_SEMI}" fill="{dc}">{d:+.1f}</text>')
    # LoopCD line
    cd_s = []
    for lab, a in (("2x + LoopCD", cd2), ("3x + LoopCD", cd3)):
        v = m.get(a)
        cd_s.append(f"{lab} {fmt(v)}" + (f" ({v - m[stock]:+.1f})" if v is not None and m[stock] is not None else ""))
    out.append(f'<text x="{tx}" y="{ty + th + 30}" font-family="{MR.FONT_SANS}" font-size="13" fill="{MR.SUB}">With inference-time LoopCD-Hidden, the same adapters, nothing retrained:</text>')
    out.append(f'<text x="{tx}" y="{ty + th + 52}" font-family="{MR.FONT_SANS}" font-size="13" fill="{MR.TXT}">{MR._esc(" · ".join(cd_s))}</text>')
    out.append(f'<text x="{tx}" y="{ty + th + 74}" font-family="{MR.FONT_SANS}" font-size="13" fill="{MR.SUB}">ω 0.20 at 2x, 0.15 at 3x.</text>')
    moves = sorted([(r["pct"][a] - r["pct"][stock], r["label"], "2x" if a == t2 else "3x") for r in rows for a in (t2, t3)
                    if r["pct"][a] is not None and r["pct"][stock] is not None], reverse=True)
    if moves:
        up, down = moves[0], moves[-1]
        out.append(f'<text x="{tx}" y="{ty + th + 114}" font-family="{MR.FONT_SANS}" font-size="13" font-weight="{MR.W_MEDIUM}" fill="{MR.TXT}">Largest moves vs stock {MR._esc(flab)}</text>')
        out.append(f'<text x="{tx}" y="{ty + th + 136}" font-family="{MR.FONT_SANS}" font-size="13" fill="{MR.SUB}">up: {MR._esc(up[1])} at {up[2]}, <tspan font-weight="{MR.W_SEMI}" fill="{MR.C_GREEN if up[0] > 0 else MR.SUB}">{up[0]:+.1f}</tspan> points</text>')
        out.append(f'<text x="{tx}" y="{ty + th + 158}" font-family="{MR.FONT_SANS}" font-size="13" fill="{MR.SUB}">down: {MR._esc(down[1])} at {down[2]}, <tspan font-weight="{MR.W_SEMI}" fill="{MR.C_CORAL if down[0] < 0 else MR.SUB}">{down[0]:+.1f}</tspan> points</text>')
        out.append(f'<text x="{tx}" y="{ty + th + 182}" font-family="{MR.FONT_SANS}" font-size="12.5" fill="{MR.SUB}">One problem = 1.7 / 3.0 / 3.3 / 3.3 / 0.6 / 0.6 points on the six rows;</text>')
        out.append(f'<text x="{tx}" y="{ty + th + 200}" font-family="{MR.FONT_SANS}" font-size="12.5" fill="{MR.SUB}">a move of one problem is noise, not signal.</text>')
    # right: per-row differences to stock
    rx, ry, rw = 580, 196, 572
    out.append(f'<rect x="{rx}" y="{ry - 24}" width="{rw}" height="{len(rows) * 50 + 62}" rx="11" fill="{MR.BG_PANEL}" stroke="{MR.RING}" stroke-width="1"/>')
    out.append(f'<text x="{rx + 20}" y="{ry}" font-family="{MR.FONT_SANS}" font-size="13" font-weight="{MR.W_MEDIUM}" fill="{MR.TXT}">Per suite: score, and the difference to stock {flab} (points)</text>')
    deltas = [abs(r["pct"][a] - r["pct"][stock]) for r in rows for a in (t2, t3) if r["pct"][a] is not None and r["pct"][stock] is not None]
    dmax = max(deltas + [5.0])
    lab_w, half = 232, 118
    zero_x = rx + 20 + lab_w + 60 + 130
    sc = (half - 46) / dmax
    out.append(f'<line x1="{zero_x}" y1="{ry + 14}" x2="{zero_x}" y2="{ry + 14 + len(rows) * 50}" stroke="{MR.ZEROC}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    for i, r in enumerate(rows):
        y = ry + 26 + i * 50
        out.append(f'<text x="{rx + 20}" y="{y + 14}" font-family="{MR.FONT_SANS}" font-size="12.5" font-weight="{MR.W_MEDIUM}" fill="{MR.TXT}">{MR._esc(r["label"])}</text>')
        out.append(f'<text x="{rx + 20}" y="{y + 32}" font-family="{MR.FONT_SANS}" font-size="12" fill="{MR.SUB}">stock {fmt(r["pct"][stock])}</text>')
        for k, (a, hue, bar, tint) in enumerate(((t2, MR.C_T2_TXT, MR.C_T2, MR.C_T2_TINT), (t3, MR.C_T3_TXT, MR.C_T3, MR.C_T3_TINT))):
            yy = y + 2 + k * 18
            v = r["pct"][a]
            out.append(f'<text x="{rx + 20 + lab_w}" y="{yy + 11}" font-family="{MR.FONT_SANS}" font-size="12.5" font-weight="{MR.W_MEDIUM}" fill="{hue}">{"2x" if k == 0 else "3x"} {fmt(v)}</text>')
            if v is None or r["pct"][stock] is None:
                continue
            d = v - r["pct"][stock]
            wpx = max(2.0, abs(d) * sc)
            x0 = zero_x if d >= 0 else zero_x - wpx
            out.append(f'<rect x="{x0:.1f}" y="{yy + 1}" width="{wpx:.1f}" height="12" rx="3" fill="{bar if d >= 0 else tint}"/>')
            dc = MR.C_GREEN if d >= 0.05 else (MR.C_CORAL if d <= -0.05 else MR.SUB)
            tx_ = zero_x + wpx + 6 if d >= 0 else zero_x - wpx - 6
            out.append(f'<text x="{tx_:.1f}" y="{yy + 11}" text-anchor="{"start" if d >= 0 else "end"}" font-family="{MR.FONT_SANS}" font-size="11.5" font-weight="{MR.W_SEMI}" fill="{dc}">{d:+.1f}</text>')
    out.append(f'<line x1="48" y1="{H - 58}" x2="{W_ - 48}" y2="{H - 58}" stroke="{MR.BORDER}" stroke-width="1"/>')
    out.append(f'<text x="48" y="{H - 36}" font-family="{MR.FONT_SANS}" font-size="12.5" fill="{MR.SUB}">Strict rule: a completion counts only if correct, stopped by itself and at most {data["cap"]:,} new tokens. One run per cell, every cell measured here (RTX PRO 6000 Blackwell, vLLM).</text>')
    out.append(f'<text x="48" y="{H - 16}" font-family="{MR.FONT_SANS}" font-size="12" font-weight="{MR.W_MEDIUM}" fill="{MR.SUB}">{MR._esc(HUB_REPO.split("//")[1])} · full table, protocol, raw per-item records</text>')
    out.append("</svg>")
    return "\n".join(out)


def copy_md(data: Dict[str, Any], cards: List[str]) -> str:
    rows = data["rows"]; m = data["macro"]
    lines = ["# Launch copy", "",
             "Generated by `scripts/study/launch_kit.py` from the strict re-scoring JSONs (the same data as the published headline table); every number below is this",
             "study's own measurement under the strict rule (correct, stopped by itself, at most {:,} new tokens; one run per cell). Do not edit numbers by hand -- re-run the script.".format(data["cap"]), ""]
    if data["pending"]:
        lines += ["**Pending cells (not yet re-scored; the copy below says `pending` where it would use them):** " + "; ".join(data["pending"]), ""]
    else:
        lines += ["All cells measured.", ""]
    def d(a, b):
        return None if (a is None or b is None) else a - b
    def pts(v):
        return "pending" if v is None else f"{v:+.1f}"
    bf = ("stock", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3")
    fp = ("stock_fp8", "loop_t2_fp8", "loop_t3_fp8", "loopcd_t2_fp8", "loopcd_t3_fp8")
    lines += ["## Post thread (draft)", ""]
    lines.append(f"1/ Looped Qwen4-35B-A3B: two small adapters (one per depth) that let the model run its core layers (12–27) two or three times per token. "
                 f"Trained at one depth, served at that depth; base weights untouched, LoRA frozen at zero; training data self-distilled from the stock model. "
                 f"Weights, protocol and raw per-item records: {HUB_REPO}")
    lines.append("")
    lines.append(f"2/ Six public suites, strict scoring (correct, stopped by itself, ≤ {data['cap']:,} new tokens), one run per cell, everything measured on the same machine. "
                 f"6-suite macro, BF16: stock {fmt(m[bf[0]])} → 2 passes {fmt(m[bf[1]])} ({pts(d(m[bf[1]], m[bf[0]]))}) → 3 passes {fmt(m[bf[2]])} ({pts(d(m[bf[2]], m[bf[0]]))}).")
    lines.append("")
    per = []
    for r in rows:
        per.append(f"{r['label']}: stock {fmt(r['pct'][bf[0]])}, 2x {fmt(r['pct'][bf[1]])} ({pts(d(r['pct'][bf[1]], r['pct'][bf[0]]))}), 3x {fmt(r['pct'][bf[2]])} ({pts(d(r['pct'][bf[2]], r['pct'][bf[0]]))})")
    lines.append("3/ Per suite (BF16, points vs stock): " + "; ".join(per) + ".")
    lines.append("")
    ups = sorted([(d(r["pct"][a], r["pct"][bf[0]]), r["label"], "2x" if a == bf[1] else "3x") for r in rows for a in (bf[1], bf[2]) if d(r["pct"][a], r["pct"][bf[0]]) is not None], reverse=True)
    if ups:
        best = ups[0]; worst = ups[-1]
        lines.append(f"4/ Largest move up: {best[1]} at {best[2]}, {best[0]:+.1f} points. Largest move down: {worst[1]} at {worst[2]}, {worst[0]:+.1f} points. "
                     f"One problem is worth 1.7 / 3.0 / 3.3 / 3.3 / 0.6 / 0.6 points on the six rows, and each cell is a single run -- read the small moves as noise.")
        lines.append("")
    lines.append(f"5/ The same adapters with inference-time LoopCD-Hidden (ω 0.20 at 2x, 0.15 at 3x; nothing retrained), BF16 macro: 2x + LoopCD {fmt(m[bf[3]])} ({pts(d(m[bf[3]], m[bf[0]]))}), "
                 f"3x + LoopCD {fmt(m[bf[4]])} ({pts(d(m[bf[4]], m[bf[0]]))}).")
    lines.append("")
    if any(m[a] is None for a in fp[1:]):
        lines.append(f"6/ Served from the official FP8 checkpoint, same adapters: macro stock FP8 {fmt(m[fp[0]])}; the adapter columns are pending "
                     "(their strict re-scoring has not run yet) -- re-run scripts/study/launch_kit.py once results/raw/strict_rescore/rescore_fp8_arms.json has them.")
    else:
        lines.append(f"6/ Served from the official FP8 checkpoint, same adapters: macro stock FP8 {fmt(m[fp[0]])} → 2x {fmt(m[fp[1]])} ({pts(d(m[fp[1]], m[fp[0]]))}) → 3x {fmt(m[fp[2]])} ({pts(d(m[fp[2]], m[fp[0]]))}); "
                     f"with LoopCD 2x {fmt(m[fp[3]])} ({pts(d(m[fp[3]], m[fp[0]]))}), 3x {fmt(m[fp[4]])} ({pts(d(m[fp[4]], m[fp[0]]))}).")
    lines.append("")
    lines.append("7/ Under this study's own, looser scoring rule (65,536-token caps, AIME read by an LLM grader) the full 12-benchmark table is in results/RESULTS.md, "
                 "with parity and causality checks of the serving path, the self-distillation recipe, and the list of benchmarks deliberately not run.")
    lines += ["", "## Model-card blurb (one paragraph)", ""]
    lines.append(f"Two Open-Channel Phase A adapters for `Qwen/Qwen4-35B-A3B` that re-run the core layers (L12..27) at two or three passes per token: a 4-stream "
                 f"Hyper-Connection workspace entry plus four cross-pass mixers at the sparse-attention boundaries (L15/19/23/27); every LoRA matrix is zero, so at "
                 f"T=1 the adapter is the stock network. Each adapter was trained at one depth on self-distilled data and is served at that depth. Under strict "
                 f"scoring (correct, stopped by itself, ≤ {data['cap']:,} new tokens; one run per cell) the 6-suite macro on BF16 is stock {fmt(m[bf[0]])} / 2x {fmt(m[bf[1]])} / 3x {fmt(m[bf[2]])}, "
                 f"on the official FP8 checkpoint stock {fmt(m[fp[0]])} / 2x {fmt(m[fp[1]])} / 3x {fmt(m[fp[2]])}. Every figure is this study's own measurement; the full table, protocol, "
                 f"deviations and raw records are in `results/`.")
    lines += ["", "## Files", ""]
    lines.append("* `results/chart.png` -- the published table as a chart (the Hub card's hero image)")
    lines.append("* `results/launch/headline_table.png` -- the published table as an image")
    for c in cards:
        lines.append(f"* `results/launch/{c}` -- 16:9 summary card")
    lines.append("* `results/chart_full_protocol.png` -- this study's own protocol, 12 benchmarks x 3 arms")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="/dev/shm/bench/adapter_study")
    ap.add_argument("--out", default=str(ROOT / "results" / "launch"))
    ap.add_argument("--theme", choices=tuple(MR.NOF1_THEMES), default="light", help="design-system colour set (light is the published one); dark keeps the file names, so give it its own --out")
    args = ap.parse_args()
    MR.set_theme(args.theme)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = MR.hub_table_data(Path(args.bench))
    (out / "headline_table.md").write_text(MR.hub_headline_markdown(data), encoding="utf-8")
    (out / "headline_table.svg").write_text(table_svg(data), encoding="utf-8")
    png(out / "headline_table.svg", out / "headline_table.png")
    cards: List[str] = []
    for fam in FAMILIES:
        name = "summary_card" + ("_fp8" if fam[0] == "fp8" else "")
        if not family_complete(data, fam):
            print(f"[launch] {name}: the {fam[1]} family's stock / 2x / 3x cells are not all measured yet; no card")
            for ext in (".svg", ".png"):
                if (out / (name + ext)).exists():
                    (out / (name + ext)).unlink()
            continue
        (out / f"{name}.svg").write_text(card_svg(data, fam), encoding="utf-8")
        png(out / f"{name}.svg", out / f"{name}.png", zoom=1.5)
        cards.append(f"{name}.png")
    (out / "LAUNCH_COPY.md").write_text(copy_md(data, cards), encoding="utf-8")
    print(f"[launch] wrote {out}: headline_table.{{md,svg,png}}, {', '.join(cards) or 'no summary card yet'}, LAUNCH_COPY.md; "
          f"{len(data['pending'])} pending cell(s)")


if __name__ == "__main__":
    main()
