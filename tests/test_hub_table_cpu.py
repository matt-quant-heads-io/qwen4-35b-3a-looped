#!/usr/bin/env python3
"""CPU check of the published headline table and its chart (scripts/make_results.py hub_table_data / hub_headline_markdown /
build_hub_chart_svg) on a synthetic bench directory: every cell comes from the strict re-scoring JSONs (per precision family the
stock column is that family's stock arm), a column whose arm has not been re-scored renders as `pending` and is reported, the
macro row is the mean of the six rows, and the chart (one panel per precision family, the family's five arms per group) is well-formed SVG with a bar,
a value and a difference to stock per measured cell and a pending mark per cell not yet re-scored."""
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "bench"))
import make_results as MR  # noqa: E402
from strict_rule import THINK_CAP  # noqa: E402


def synth(arms, lcb=True):
    suites = {}
    for suite, n in (("humaneval_plus_direct", 164), ("humanevalfix_think", 164), ("aime_2024_official", 30), ("aime_2025_official", 30)):
        suites[suite] = {a: {"n": n, "passed": n - 10 - i, "rescored_passed": n - 12 - i} for i, a in enumerate(arms)}
    out = {"suites": suites, "cap": THINK_CAP}
    if lcb:
        out["lcb60"] = {"n": 60, "per_arm": {a: {"passed": 40 - i, "rescored_passed": 36 - i} for i, a in enumerate(arms)}}
        out["hard33"] = {"n": 33, "per_arm": {a: {"passed": 15 - i, "rescored_passed": 12 - i} for i, a in enumerate(arms)}}
    return out


def chart(data, **kw):
    svg = MR.build_hub_chart_svg(data, title="t", subtitle="s", footer_left="l", footer_right="r", notes=("a", "b"), **kw)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg"), root.tag
    return svg


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        bench = Path(td)
        (bench / MR.STRICT_DIR).mkdir()
        (bench / MR.STRICT_DIR / "rescore_bf16_arms.json").write_text(json.dumps(synth(["stock", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3"])))
        data = MR.hub_table_data(bench)
        md = MR.hub_headline_markdown(data)
        lines = [l for l in md.splitlines() if l.startswith("|")]
        assert lines[0].startswith("| suite | stock BF16 | BF16 2x | BF16 3x | BF16 2x + LoopCD | BF16 3x + LoopCD | stock FP8 | FP8 2x | FP8 3x | FP8 2x + LoopCD | FP8 3x + LoopCD |"), lines[0]
        lcb = lines[2].split("|")[1:-1]
        assert lcb[0].strip() == "LiveCodeBench v6, stratified 60" and lcb[1].strip() == f"{100 * 36 / 60:.1f}", lcb      # stock = index 0 of the synthetic arms
        assert lcb[2].strip() == f"{100 * 35 / 60:.1f}" and lcb[6].strip() == "pending" and lcb[7].strip() == "pending", lcb   # loop_t2 = index 1; FP8 not re-scored
        he = lines[6].split("|")[1:-1]
        assert he[0].strip() == "HumanEval+ direct (164)" and he[1].strip() == f"{100 * (164 - 12) / 164:.1f}" and he[2].strip() == f"{100 * (164 - 12 - 1) / 164:.1f}", he
        macro = lines[8].split("|")[1:-1]
        assert macro[0].strip() == "6-suite macro" and macro[6].strip() == "pending" and macro[1].strip() != "pending" and macro[2].strip() != "pending", macro
        assert len(data["pending"]) == 5 * 6 and all(p.startswith(("stock FP8", "FP8")) for p in data["pending"]), data["pending"][:3]
        assert [p.name for p in data["raw"]] == ["rescore_bf16_arms.json"], data["raw"]
        assert "this study's own measurement" in md and f"{THINK_CAP:,}" in md and "stock BF16" in md
        svg = chart(data)
        assert MR.hub_chart_families(data) == ["bf16"], MR.hub_chart_families(data)   # the FP8 family's stock / 2x / 3x cells are not all measured: no FP8 summary card
        assert svg.count('class="bar"') == 35 and svg.count('class="value"') == 35 and svg.count('class="delta"') == 28 and svg.count('class="missing"') == 35, \
            "BF16 panel: 7 groups x 5 bars, a value on each, a difference to stock on each looped bar; FP8 panel: a pending mark per cell"
        assert "Stock Qwen4-35B-A3B" in svg and "6-suite macro" in svg and "LoopCD" in svg and svg.count('class="caption"') == 2 and "BF16 serving" in svg and "FP8 serving" in svg
        card = chart(data, families=("bf16",), captions=False, width=1600, height=900)                                              # the summary card: one family, no captions
        assert card.count('class="bar"') == 35 and card.count('class="delta"') == 28 and 'class="missing"' not in card and 'class="caption"' not in card and "Stock Qwen4-35B-A3B (BF16)" in card
        # the FP8 JSON fills the FP8 columns
        (bench / MR.STRICT_DIR / "rescore_fp8_arms.json").write_text(json.dumps(synth(["stock_fp8", "loop_t2_fp8", "loop_t3_fp8", "loopcd_t2_fp8", "loopcd_t3_fp8"])))
        data = MR.hub_table_data(bench)
        md = MR.hub_headline_markdown(data)
        assert not data["pending"] and " pending |" not in md, data["pending"]      # no pending cell (the notes may use the word)
        macro = [l for l in md.splitlines() if l.startswith("| 6-suite macro")][0].split("|")[1:-1]
        assert all(c.strip() and c.strip() != "pending" for c in macro[1:]), macro
        svg = chart(data)
        assert MR.hub_chart_families(data) == ["bf16", "fp8"], MR.hub_chart_families(data)
        assert svg.count('class="bar"') == 70 and svg.count('class="value"') == 70 and svg.count('class="delta"') == 56 and 'class="missing"' not in svg, "both panels measured"
        card8 = chart(data, families=("fp8",), captions=False, width=1600, height=900)
        assert card8.count('class="bar"') == 35 and card8.count('class="delta"') == 28 and 'class="missing"' not in card8 and "Stock Qwen4-35B-A3B (FP8)" in card8
        md2, pending2, raw2 = MR.hub_headline_table(bench)
        assert md2 == md and not pending2 and len(raw2) == 2
        print("hub headline table + chart: ok (" + ", ".join(c.strip() for c in macro) + ")")
    print("ALL OK")


if __name__ == "__main__":
    main()
