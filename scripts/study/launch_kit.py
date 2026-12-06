#!/usr/bin/env python3
"""Launch artefacts of the study, drawn from the same strict re-scoring JSONs as the published headline table (results/RESULTS.md):

  results/launch/headline_table.md            the published table, identical to RESULTS.md's
  results/launch/headline_table.{svg,png}     the table as an image (for a post or a thread)
  results/launch/summary_card.{svg,png}       a 1600 x 900 (16:9) card per precision family whose stock, 2x and 3x cells are all
  results/launch/summary_card_fp8.{svg,png}   measured: the published comparison as grouped bars (macro + six suites; the family's five
                                              arms: looped 2 / 3 passes, each with and without LoopCD, stock; pending cells marked)
  results/launch/LAUNCH_COPY.md               the post text and the model-card blurb, every number filled from the data

    /opt/vllm/bin/python scripts/study/launch_kit.py [--bench /dev/shm/bench/adapter_study] [--out results/launch]

Nothing is typed in: a cell not yet re-scored renders as `pending` and the copy names it instead of guessing.
Styling: the look of the Qwen team's release charts (make_results.py: grouped_bars_svg and the QS inks); the card is that chart
at 16:9 and the table image uses the same inks.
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
FAMILIES = (("bf16", "BF16", "stock_fp8", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3"),      # (key, the adapters' serving precision, baseline, 2x, 3x, 2x + LoopCD, 3x + LoopCD)
            ("fp8", "FP8", "stock_fp8", "loop_t2_fp8", "loop_t3_fp8", "loopcd_t2_fp8", "loopcd_t3_fp8"))   # the baseline of both is the stock FP8 release


def png(svg_path: Path, png_path: Path, zoom: float = 2.0) -> None:
    if shutil.which("rsvg-convert") is None:
        raise SystemExit("rsvg-convert not found (apt-get install -y librsvg2-bin)")
    subprocess.run(["rsvg-convert", "-z", str(zoom), str(svg_path), "-o", str(png_path)], check=True)


def fmt(v: Optional[float]) -> str:
    return "pending" if v is None else f"{v:.1f}"


def table_svg(data: Dict[str, Any]) -> str:
    Q = MR.QS
    cols = list(data["cols"])
    W_, left = 1060, 36
    label_w = 236
    cw = (W_ - 2 * left - label_w) / len(cols)
    row_h, top = 34, 96
    rows = [(r["label"], r["pct"]) for r in data["rows"]] + [("6-suite macro", data["macro"])]
    foot = [l for s_ in (
        "stock FP8: the unmodified official FP8 checkpoint, no adapter -- the baseline of every column (the BF16 snapshot under the same rule: the table notes in "
        "RESULTS.md). BF16 2x / 3x: this study's adapters served on the BF16 base at the depth they were trained for; FP8 2x / 3x: the same adapters on the FP8 "
        "checkpoint; + LoopCD: inference-time LoopCD-Hidden (ω 0.20 at 2x, 0.15 at 3x). Small print under each value: difference to stock FP8, points.",
        "LiveCodeBench v6 on a seeded stratified 60 and a fixed hard 33 of its 175 problems; AIME: the 30 official problems of each year; HumanEval+ and HumanEvalFix: "
        "all 164. One run per cell; sampling temperature 1.0 / top_p 0.95 / top_k 20, seed 42 + item. Full protocol and raw records: " + HUB_REPO.split("//")[1])
        for l in textwrap.wrap(s_, 158, break_on_hyphens=False)]
    H = top + row_h * (len(rows) + 1) + 22 + 16 * len(foot) + 14
    out: List[str] = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_}" height="{H}" viewBox="0 0 {W_} {H}">',
                      f'<rect width="{W_}" height="{H}" fill="{Q["bg"]}"/>',
                      f'<text x="{left}" y="40" font-family="{MR.FONT_SANS}" font-size="22" font-weight="700" fill="{Q["ink"]}">Looped Qwen4-35B-A3B · published comparison (strict scoring, %)</text>',
                      f'<text x="{left}" y="64" font-family="{MR.FONT_SANS}" font-size="13" fill="{Q["sub"]}">Every cell is this study\'s own run: correct, stopped by itself, at most {data["cap"]:,} new tokens. Every column is compared with the stock FP8 release.</text>']
    y = top
    out.append(f'<rect x="{left}" y="{y - 22}" width="{W_ - 2 * left}" height="{row_h}" rx="4" fill="{Q["band"]}"/>')

    def tone(arm: str, base: Optional[str]) -> str:
        return Q["stock_text"] if base is None else (Q["t2_text"] if "t2" in arm else Q["t3_text"])

    for j, (arm, clab, fam, base) in enumerate(cols):
        x = left + label_w + j * cw + cw / 2
        words = clab.replace(" + ", "+").split(" ", 1)
        out.append(f'<text x="{x:.1f}" y="{y - 8}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="11.5" font-weight="700" fill="{tone(arm, base)}">{MR._esc(words[0])}</text>')
        if len(words) > 1:
            out.append(f'<text x="{x:.1f}" y="{y + 5}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="11" font-weight="600" fill="{tone(arm, base)}">{MR._esc(words[1])}</text>')
    y += row_h
    for i, (lab, pct) in enumerate(rows):
        bold = lab.startswith("6-suite")
        if bold:
            out.append(f'<line x1="{left}" y1="{y - 20}" x2="{W_ - left}" y2="{y - 20}" stroke="{Q["frame"]}" stroke-width="1"/>')
        elif i % 2 == 1:
            out.append(f'<rect x="{left}" y="{y - 20}" width="{W_ - 2 * left}" height="{row_h}" fill="{Q["zebra"]}"/>')
        out.append(f'<text x="{left + 8}" y="{y}" font-family="{MR.FONT_SANS}" font-size="13" font-weight="{700 if bold else 600}" fill="{Q["ink"]}">{MR._esc(lab)}</text>')
        for j, (arm, clab, fam, base) in enumerate(cols):
            x = left + label_w + j * cw + cw / 2
            v = pct.get(arm)
            if v is None:
                out.append(f'<text x="{x:.1f}" y="{y}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="11.5" fill="{Q["sub"]}">pending</text>')
                continue
            bv = pct.get(base) if base else None
            out.append(f'<text x="{x:.1f}" y="{y}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="13.5" font-weight="{700 if base is not None else 400}" fill="{tone(arm, base)}">{v:.1f}</text>')
            if bv is not None:
                d = v - bv
                dc = Q["up"] if d >= 0.05 else (Q["down"] if d <= -0.05 else Q["flat"])
                out.append(f'<text x="{x:.1f}" y="{y + 11}" text-anchor="middle" font-family="{MR.FONT_SANS}" font-size="10" font-weight="600" fill="{dc}">{d:+.1f}</text>')
        y += row_h
    for k, l in enumerate(foot):
        out.append(f'<text x="{left}" y="{H - 14 - 16 * (len(foot) - 1 - k)}" font-family="{MR.FONT_SANS}" font-size="12" fill="{Q["sub"]}">{MR._esc(l)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def family_complete(data: Dict[str, Any], fam: tuple) -> bool:
    _k, _lab, stock, t2, t3, *_ = fam
    return all(r["pct"][a] is not None for r in data["rows"] for a in (stock, t2, t3))


def card_svg(data: Dict[str, Any], fam: tuple) -> str:
    """The published comparison of one precision family as a 16:9 card (1600 x 900): the macro and the six suites, the family's five
    arms per group (looped 2 passes, 2 passes + LoopCD, looped 3 passes, 3 passes + LoopCD, stock), the difference to stock above each
    looped bar; a LoopCD cell not yet re-scored is marked pending."""
    key, flab, *_ = fam
    return MR.build_hub_chart_svg(
        data, families=(key,), captions=False, width=1600, height=900, title_size=26,
        title="Looped Qwen4-35B-A3B: the core layers run 2× or 3× per token",
        subtitle=f"Two small adapters (one per depth) re-run layers 12–27 of the stock model; base weights untouched, training data self-distilled from it · "
                 f"strict scoring, one run per cell · adapters served in {flab}; stock = the official FP8 checkpoint",
        notes=(f"Strict rule: a completion counts only if correct, stopped by itself and at most {data['cap']:,} new tokens; every cell measured here (RTX PRO 6000 Blackwell, vLLM). "
               "Stock = the unmodified Qwen/Qwen4-35B-A3B-FP8 checkpoint, no adapter. + LoopCD: the same adapters with inference-time LoopCD-Hidden (ω 0.20 at 2 passes, 0.15 at 3), nothing retrained. "
               "Above each looped bar: its difference to stock in points; one problem = 1.7 / 3.0 / 3.3 / 3.3 / 0.6 / 0.6 points on the six suites, so a one-problem move is noise.",),
        footer_left=HUB_REPO.split("//")[1] + " · full table, protocol, raw per-item records",
        footer_right="open-channel loop adapters · each adapter trained at one depth and served at that depth",
    )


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
    bf = ("stock_fp8", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3")      # every column against the stock FP8 release
    fp = ("stock_fp8", "loop_t2_fp8", "loop_t3_fp8", "loopcd_t2_fp8", "loopcd_t3_fp8")
    lines += ["## Post thread (draft)", ""]
    lines.append(f"1/ Looped Qwen4-35B-A3B: two small adapters (one per depth) that let the model run its core layers (12–27) two or three times per token. "
                 f"Trained at one depth, served at that depth; base weights untouched, LoRA frozen at zero; training data self-distilled from the stock model. "
                 f"Weights, protocol and raw per-item records: {HUB_REPO}")
    lines.append("")
    lines.append(f"2/ Six public suites, strict scoring (correct, stopped by itself, ≤ {data['cap']:,} new tokens), one run per cell, everything measured on the same machine. "
                 f"6-suite macro vs the stock FP8 release ({fmt(m[bf[0]])}): adapters served in BF16, 2 passes {fmt(m[bf[1]])} ({pts(d(m[bf[1]], m[bf[0]]))}) → 3 passes {fmt(m[bf[2]])} ({pts(d(m[bf[2]], m[bf[0]]))}).")
    lines.append("")
    per = []
    for r in rows:
        per.append(f"{r['label']}: stock {fmt(r['pct'][bf[0]])}, 2x {fmt(r['pct'][bf[1]])} ({pts(d(r['pct'][bf[1]], r['pct'][bf[0]]))}), 3x {fmt(r['pct'][bf[2]])} ({pts(d(r['pct'][bf[2]], r['pct'][bf[0]]))})")
    lines.append("3/ Per suite (adapters served in BF16, points vs the stock FP8 release): " + "; ".join(per) + ".")
    lines.append("")
    ups = sorted([(d(r["pct"][a], r["pct"][bf[0]]), r["label"], "2x" if a == bf[1] else "3x") for r in rows for a in (bf[1], bf[2]) if d(r["pct"][a], r["pct"][bf[0]]) is not None], reverse=True)
    if ups:
        best = ups[0]; worst = ups[-1]
        lines.append(f"4/ Largest move up: {best[1]} at {best[2]}, {best[0]:+.1f} points. Largest move down: {worst[1]} at {worst[2]}, {worst[0]:+.1f} points. "
                     f"One problem is worth 1.7 / 3.0 / 3.3 / 3.3 / 0.6 / 0.6 points on the six rows, and each cell is a single run -- read the small moves as noise.")
        lines.append("")
    lines.append(f"5/ The same adapters with inference-time LoopCD-Hidden (ω 0.20 at 2x, 0.15 at 3x; nothing retrained), served in BF16, macro vs stock FP8: 2x + LoopCD {fmt(m[bf[3]])} ({pts(d(m[bf[3]], m[bf[0]]))}), "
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
                 f"scoring (correct, stopped by itself, ≤ {data['cap']:,} new tokens; one run per cell) the 6-suite macro of the stock FP8 release is {fmt(m[bf[0]])}; the adapters "
                 f"served in BF16 score 2x {fmt(m[bf[1]])} / 3x {fmt(m[bf[2]])}, served on the FP8 checkpoint 2x {fmt(m[fp[1]])} / 3x {fmt(m[fp[2]])}. Every figure is this study's own measurement; the full table, protocol, "
                 f"deviations and raw records are in `results/`.")
    lines += ["", "## Files", ""]
    lines.append("* `results/chart.png` -- the published table as a chart: the adapters served in BF16 and in FP8 (one panel each), every column against the stock FP8 release, the six suites and the macro (the Hub card's hero image)")
    lines.append("* `results/launch/headline_table.png` -- the published table as an image")
    for c in cards:
        lines.append(f"* `results/launch/{c}` -- 16:9 summary card")
    lines.append("* `results/chart_full_protocol.png` -- this study's own protocol, 12 benchmarks x the five BF16 arms")
    lines.append("* `results/chart_full_protocol_fp8.png` -- the same five arms served from the official FP8 checkpoint")
    lines.append("* `results/chart_full_protocol_other_arms.png` -- the GLM-style adapter and the two Rapid-MLX ablations vs stock, both families")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="/dev/shm/bench/adapter_study")
    ap.add_argument("--out", default=str(ROOT / "results" / "launch"))
    args = ap.parse_args()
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
        png(out / f"{name}.svg", out / f"{name}.png", zoom=1.25)
        cards.append(f"{name}.png")
    (out / "LAUNCH_COPY.md").write_text(copy_md(data, cards), encoding="utf-8")
    print(f"[launch] wrote {out}: headline_table.{{md,svg,png}}, {', '.join(cards) or 'no summary card yet'}, LAUNCH_COPY.md; "
          f"{len(data['pending'])} pending cell(s)")


if __name__ == "__main__":
    main()
