#!/usr/bin/env python3
"""CPU check of the published headline section and its charts (scripts/make_results.py) on synthetic data.

Strict part (hub_table_data / hub_headline_markdown / build_hub_chart_svg): every cell comes from the strict re-scoring JSONs (the single
stock column is the FP8 stock arm, the baseline of every column), a column whose arm has not been re-scored renders as `pending` and is
reported, the macro row is the mean of the six rows, and the chart (one panel per precision family, the family's five arms per group) is
well-formed SVG with a bar, a value and a difference to stock per measured cell and a pending mark per cell not yet re-scored.

Part against Qwen's published figures (OFFICIAL_QWEN4_35B / official_comparison_data / official_markdown / build_official_chart_svg /
build_card_svg / protocol_groups): the transcription of the model card's chart is the expected twelve figures and maps five of them to
this study's suites; the table carries Qwen's figure, the stock measured here (the FP8 run, or the BF16 run, flagged, while the FP8
pass's run of a benchmark is still in progress) and the adapter arms with their differences to Qwen's figure, the stock's included; the chart draws Qwen's figure
as a dashed bar, the reference, with no difference above it, marks a cell the FP8 pass has not produced yet as pending, and the full-protocol groups
carry the published figure on the five benchmarks."""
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

PUBLISHED = {"DeepSWE v1.1": 61.8, "Terminal Bench 4.1": 21.2, "FrontierCode-AA 2.0": 16.1, "NL2Repo": 51.7, "Work360": 42.9, "APEX Agents v1.1": 59.0,
             "AA-Briefcase v1.1 (Elo)": 1486, "AutomationBench-AA": 57.9, "HealthBench Professional": 47.4, "GPQA": 86.9, "Chartography": 27.8, "VideoIndex": 52.9}


def synth(arms, lcb=True):
    suites = {}
    for suite, n in (("humaneval_plus_direct", 164), ("humanevalfix_think", 164), ("aime_2024_official", 30), ("aime_2025_official", 30)):
        suites[suite] = {a: {"n": n, "passed": n - 10 - i, "rescored_passed": n - 12 - i} for i, a in enumerate(arms)}
    out = {"suites": suites, "cap": THINK_CAP}
    if lcb:
        out["lcb60"] = {"n": 60, "per_arm": {a: {"passed": 40 - i, "rescored_passed": 36 - i} for i, a in enumerate(arms)}}
        out["hard33"] = {"n": 33, "per_arm": {a: {"passed": 15 - i, "rescored_passed": 12 - i} for i, a in enumerate(arms)}}
    return out


def summary(suite, arm, v, llm=True, complete=True):
    """A loaded summary as load_summaries() returns it (score under acc_pct / score_pct, the _llm and _complete flags)."""
    s = {"suite": suite, "arm": arm, "n": MR.EXPECTED_N[suite], "_complete": complete, "_llm": ({} if llm else None)}
    s["score_pct" if suite == "healthbench_professional" else "acc_pct"] = v
    return s


def chart(data, **kw):
    svg = MR.build_hub_chart_svg(data, title="t", subtitle="s", footer_left="l", footer_right="r", notes=("a", "b"), **kw)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg"), root.tag
    return svg


def official_chart(data, **kw):
    svg = MR.build_official_chart_svg(data, title="t", subtitle="s", footer_left="l", footer_right="r", notes=("a",), **kw)
    assert ET.fromstring(svg).tag.endswith("svg")
    return svg


def strict_part(bench: Path):
    (bench / MR.STRICT_DIR / "rescore_bf16_arms.json").write_text(json.dumps(synth(["stock", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3"])))
    data = MR.hub_table_data(bench)
    md = MR.hub_headline_markdown(data)
    lines = [l for l in md.splitlines() if l.startswith("|")]
    assert lines[0].startswith("| suite | stock FP8 | BF16 2x | BF16 3x | BF16 2x + LoopCD | BF16 3x + LoopCD | FP8 2x | FP8 3x | FP8 2x + LoopCD | FP8 3x + LoopCD |"), lines[0]
    lcb = lines[2].split("|")[1:-1]
    assert lcb[0].strip() == "LiveCodeBench v6, stratified 60" and lcb[1].strip() == "pending", lcb                   # the baseline is the FP8 stock arm: not re-scored yet
    assert lcb[2].strip() == f"{100 * 35 / 60:.1f}" and lcb[3].strip() == f"{100 * 34 / 60:.1f}" and lcb[6].strip() == "pending", lcb   # loop_t2 = index 1 of the synthetic arms
    he = lines[6].split("|")[1:-1]
    assert he[0].strip() == "HumanEval+ direct (164)" and he[1].strip() == "pending" and he[2].strip() == f"{100 * (164 - 12 - 1) / 164:.1f}", he
    macro = lines[8].split("|")[1:-1]
    assert macro[0].strip() == "6-suite macro" and macro[1].strip() == "pending" and macro[2].strip() != "pending" and macro[6].strip() == "pending", macro
    assert len(data["pending"]) == 5 * 6 and all(p.startswith(("stock FP8", "FP8")) for p in data["pending"]), data["pending"][:3]
    assert [p.name for p in data["raw"]] == ["rescore_bf16_arms.json"], data["raw"]
    sb = data["stock_bf16"]                                                                                                  # the BF16 snapshot's own figures, for the notes
    assert sb["rows"]["lcb60"] == 100 * 36 / 60 and sb["macro"] is not None and f"{sb['macro']:.1f}" in md, sb
    assert "this study's own measurement" in md and f"{THINK_CAP:,}" in md and "stock FP8" in md and "like-for-like" in md and "chart_strict.png" in md
    svg = chart(data)
    assert MR.hub_chart_families(data) == [], MR.hub_chart_families(data)         # the baseline (stock FP8) is not measured: no summary card yet
    assert svg.count('class="bar"') == 28 and svg.count('class="value"') == 28 and svg.count('class="delta"') == 0 and svg.count('class="missing"') == 42, \
        "BF16 panel: 7 groups x 4 adapter bars, the stock bar pending (so no differences); FP8 panel: a pending mark per cell"
    assert "Stock Qwen4-35B-A3B (FP8)" in svg and "6-suite macro" in svg and "LoopCD" in svg and svg.count('class="caption"') == 2 and "Adapters served in BF16" in svg \
        and "Adapters served in FP8" in svg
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
    for fam in ("bf16", "fp8"):                                                                                             # one panel, no captions
        one = chart(data, families=(fam,), captions=False, width=1600, height=900)
        assert one.count('class="bar"') == 35 and one.count('class="delta"') == 28 and 'class="missing"' not in one and 'class="caption"' not in one \
            and "Stock Qwen4-35B-A3B (FP8)" in one, fam
    md2, pending2, raw2 = MR.hub_headline_table(bench)
    assert md2 == md and not pending2 and len(raw2) == 2
    print("strict headline table + chart: ok (" + ", ".join(c.strip() for c in macro) + ")")
    return data


def official_part(hub):
    assert {o["label"]: o["value"] for o in MR.OFFICIAL_QWEN4_35B} == PUBLISHED, "the transcription of the model card's chart changed"
    assert set(MR.OFFICIAL_BY_SUITE) == {"gpqa_diamond", "healthbench_professional", "automationbench_public", "terminal_bench_4_1", "deepswe_1_1"}, MR.OFFICIAL_BY_SUITE.keys()
    assert all(o["unit"] == ("Elo" if "Elo" in o["label"] else "%") for o in MR.OFFICIAL_QWEN4_35B)
    bf16, fp8 = {}, {}
    for i, a in enumerate(("stock", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3")):
        for suite, base in (("gpqa_diamond", 80.0), ("healthbench_professional", 60.0), ("automationbench_public", 50.0), ("terminal_bench_4_1", 20.0), ("deepswe_1_1", 60.0)):
            bf16[(suite, a)] = summary(suite, a, base + i)
            fp8[(suite, a + "_fp8")] = summary(suite, a + "_fp8", base + 0.5 + i, llm=(a != "loop_t3"))
    second = {("healthbench_professional", "stock"): summary("healthbench_professional", "stock", 59.0)}
    official = MR.official_comparison_data(bf16, fp8, second, {})
    rows = {r["suite"]: r for r in official["rows"]}
    assert MR.WITHHELD_SUITES == ("terminal_bench_4_1", "deepswe_1_1") and [b[0] for b in MR.ALL_CHART_BENCHMARKS][3:] == list(MR.WITHHELD_SUITES) and MR.N_BENCH == 12
    assert [r["suite"] for r in official["rows"]] == ["gpqa_diamond", "healthbench_professional", "automationbench_public"], "the withheld suites have no row"
    g = rows["gpqa_diamond"]
    assert g["stock"] == 80.5 and g["stock_src"] == "fp8" and g["stock_bf16"] == 80.0 and g["official"]["value"] == 86.9 and g["stock_flag"] == "", g
    assert g["families"]["bf16"]["values"] == {"t2": 81.0, "t3": 82.0, "cd2": 83.0, "cd3": 84.0} and g["families"]["fp8"]["flags"] == {"t3": "*"}, g["families"]
    ab = rows["automationbench_public"]
    assert ab["stock"] == 50.5 and ab["stock_src"] == "fp8" and ab["stock_bf16"] == 50.0 and ab["families"]["fp8"]["values"] == {"t2": 51.5, "t3": 52.5, "cd2": 53.5, "cd3": 54.5}, ab
    assert rows["healthbench_professional"]["second"] == {"bf16": 59.0, "fp8": None}
    assert not official["pending"], official["pending"]
    md = MR.official_markdown(official)
    lines = [l for l in md.splitlines() if l.startswith("|")]
    assert lines[0] == ("| benchmark | Qwen's published figure (reference) | stock, measured here | BF16 2x | BF16 3x | BF16 2x + LoopCD | BF16 3x + LoopCD | FP8 2x | FP8 3x | "
                        "FP8 2x + LoopCD | FP8 3x + LoopCD |"), lines[0]
    c = [x.strip() for x in lines[2].split("|")[1:-1]]
    assert c[:4] == ["GPQA Diamond", "**86.9** (GPQA)", "80.5 (-6.4)", "81.0 (-5.9)"] and c[7] == "81.5 (-5.4)" and c[8] == "82.5* (-4.4)", c
    c = [x.strip() for x in lines[3].split("|")[1:-1]]
    assert c[:3] == ["HealthBench Professional †", "**47.4**", "60.5 (+13.1)"], c
    c = [x.strip() for x in lines[4].split("|")[1:-1]]
    assert c[:4] == ["AutomationBench (public) ‡", "**57.9** (AutomationBench-AA)", "50.5 (-7.4)", "51.0 (-6.9)"] and c[7] == "51.5 (-6.4)" and c[10] == "54.5 (-3.4)", c
    assert len(lines) == 5 and "Terminal-Bench" not in "\n".join(lines) and "Terminus 2" not in md, "the two withheld suites: no row, no protocol sentence"
    assert "The seven benchmarks of the card's chart that this study did not run" in md and "whose rows are withheld from this document for now (Terminal Bench 4.1, DeepSWE v1.1" in md
    assert "59.0 BF16" in md and "transcribed, not re-run" in md and "the reference of this comparison" in md and "`chart.png`" in md and MR.OFFICIAL_SOURCE["chart"] in md
    assert MR.CHART_OMIT_SUITES == ("terminal_bench_4_1", "deepswe_1_1") and [r["suite"] for r in MR.chart_rows(official)] == ["gpqa_diamond", "healthbench_professional", "automationbench_public"]
    svg = official_chart(official)
    assert svg.count('class="bar"') == 15 + 15 and svg.count('class="value"') == 30 and svg.count('class="delta"') == 12 + 12 and 'class="missing"' not in svg \
        and svg.count("stroke-dasharray") == 1 + 6, "two panels of 3 groups x 5 bars (no stock bar, no agentic group); a difference above every adapter bar, none above a published bar; " \
        "dashed: the legend swatch and the six published bars"
    assert MR._esc("Qwen's published figure") in svg and "measured here" not in svg and "Terminal-Bench" not in svg and "DeepSWE" not in svg and ">86.9<" in svg and ">21.2<" not in svg
    note = MR.stock_note(official)
    assert note.startswith("Not drawn: the unmodified stock model measured here") and "GPQA Diamond 80.5 (-6.4); HealthBench Professional 60.5 (+13.1); AutomationBench 50.5 (-7.4)" in note \
        and "BF16 run" not in note, note
    assert MR.stock_note(official, " in the top row").startswith("Not drawn in the top row: ")
    lm = MR.official_markdown(official, launch=True)
    llines = [l for l in lm.splitlines() if l.startswith("|")]
    assert llines[0] == "| benchmark | Qwen's published figure (reference) | BF16 2x | BF16 3x | BF16 2x + LoopCD | BF16 3x + LoopCD | FP8 2x | FP8 3x | FP8 2x + LoopCD | FP8 3x + LoopCD |" \
        and len(llines) == 5 and "Terminal-Bench" not in "\n".join(llines) and [x.strip() for x in llines[2].split("|")[1:-1]][:3] == ["GPQA Diamond", "**86.9** (GPQA)", "81.0 (-5.9)"], llines
    assert "Not drawn: the unmodified stock model" in lm and "80.5 (-6.4)" in lm and "Terminus 2" not in lm and "results/RESULTS.md" in lm and "the reference of this comparison" in lm
    # the FP8 pass's AutomationBench runs still in progress: the stock falls back to the BF16 run (flagged), the FP8 adapter cells are pending
    fp8_b = {k: v for k, v in fp8.items() if k[0] != "automationbench_public"}
    official_b = MR.official_comparison_data(bf16, fp8_b, second, {})
    assert sorted(official_b["pending"]) == sorted(f"FP8 {k} / AutomationBench (public) ‡" for k in ("t2", "t3", "cd2", "cd3")), official_b["pending"]
    ab = {r["suite"]: r for r in official_b["rows"]}["automationbench_public"]
    assert ab["stock"] == 50.0 and ab["stock_src"] == "bf16" and ab["stock_fp8"] is None and ab["families"]["fp8"]["values"] == {k: None for k in ("t2", "t3", "cd2", "cd3")}, ab
    c = [x.strip() for x in [l for l in MR.official_markdown(official_b).splitlines() if l.startswith("|")][4].split("|")[1:-1]]
    assert c[2] == "50.0 (-7.9, BF16 run)" and c[3] == "51.0 (-6.9)" and c[7:] == ["pending"] * 4, c
    svg_b = official_chart(official_b)
    assert svg_b.count('class="missing"') == 4 and svg_b.count('class="bar"') == 15 + 11 and svg_b.count('class="delta"') == 12 + 8 and "BF16 run" not in svg_b
    assert "AutomationBench 50.0 (-7.9, BF16 run)" in MR.stock_note(official_b) and "BF16 run: the BF16 snapshot" in MR.stock_note(official_b), MR.stock_note(official_b)
    assert "AutomationBench: 50.0 BF16)" in MR.official_in_protocol_table(official_b)
    del fp8[("healthbench_professional", "loopcd_t3_fp8")]
    official = MR.official_comparison_data(bf16, fp8)
    assert official["pending"] == ["FP8 cd3 / HealthBench Professional †"], official["pending"]
    svg = official_chart(official)
    assert svg.count('class="missing"') == 1 and svg.count('class="bar"') == 29 and svg.count('class="delta"') == 23
    assert "| pending |" in MR.official_markdown(official)
    card = MR.build_card_svg(official, hub, "bf16", title="t", subtitle="s", footer_left="l", footer_right="r", notes=("a", "b"))
    assert ET.fromstring(card).tag.endswith("svg") and card.count('class="caption"') == 2 and card.count('class="bar"') == 15 + 35 and card.count('class="delta"') == 12 + 28 and card.count("stroke-dasharray") == 1 + 3, \
        "the card: the official panel (3 groups x 5 bars, no stock bar) over the strict panel (7 groups x 5 bars), one legend (its stock swatch is the strict panel's)"
    assert "Stock (FP8), measured here" in card and "Terminal-Bench" not in card
    m = MR.mixed_reading(official, hub)                      # the reading of both tables (the moral of the post: results are mixed)
    exp = []
    for r in official["rows"]:
        for fam, (_f, _s, *_tags) in MR.HUB_FAMILIES.items():
            for k in MR.SERIES_KEYS[1:]:
                v = r["families"][fam]["values"].get(k)
                if v is not None and r["stock"] is not None:
                    exp.append(v - r["stock"])
    for r in hub["rows"]:
        for arm, _l, _f, b in MR.HUB_COLS:
            if b and r["pct"].get(arm) is not None and r["pct"].get("stock_fp8") is not None:
                exp.append(r["pct"][arm] - r["pct"]["stock_fp8"])
    assert m["n"] == len(exp) and m["up"] == sum(round(d, 1) > 1e-9 for d in exp) and m["down"] == sum(round(d, 1) < -1e-9 for d in exp) and m["n"] == m["up"] + m["down"] + m["level"], m
    assert m["n"] + m["pending"] == 8 * (len(official["rows"]) + len(hub["rows"])) and m["pending"] >= 1 and m["max_up"] == max(exp) and m["max_down"] == min(exp), m
    assert 1 <= m["n_macro"] <= 8 and m["macro_lo"] <= m["macro_hi"] and all(a in dict((c[0], c) for c in MR.HUB_COLS) for a in m["always_up"] + m["always_down"]), m
    s = MR.mixed_sentence(official, hub)
    assert s.startswith("**Reading: the results are mixed.** Of the") and f"{m['up']} land above the stock model measured here, {m['down']} below it and {m['level']} level with it" in s \
        and s.endswith("left out of the count.") and f"{m['max_up']:+.1f} and {m['max_down']:+.1f} points" in s, s
    plain = MR.mixed_sentence(official, hub, style="plain")
    assert plain.startswith("The moral: the results are mixed. Of the") and "**" not in plain and plain[len("The moral: the results are mixed."):] == s[len("**Reading: the results are mixed.**"):], plain
    short = MR.mixed_sentence(official, hub, style="short")
    assert short.startswith(f"Mixed result: of {m['n']} adapter cells, {m['up']} above the stock model measured here, {m['down']} below, {m['level']} level; strict macro ") \
        and short.endswith(f"; one run per cell; {m['pending']} pending"), short
    assert MR._esc("Against Qwen's published figures") in card and "Strict scoring, six public suites" in card and 'width="1600" height="900"' in card
    groups = MR.protocol_groups(list(MR.CHART_BENCHMARKS), bf16, MR.protocol_arms("bf16"))
    assert [g["values"].get("published") for g in groups] == [86.9, 47.4, 57.9] and [g["values"]["stock"] for g in groups] == [80.0, 60.0, 50.0], groups
    groups = MR.protocol_groups(list(MR.ALL_CHART_BENCHMARKS), bf16, MR.protocol_arms("bf16"))   # the full list still carries the withheld suites
    assert [g["values"].get("published") for g in groups] == [86.9, 47.4, 57.9, 21.2, 61.8] and [g["values"]["stock"] for g in groups] == [80.0, 60.0, 50.0, 20.0, 60.0], groups
    assert groups[3]["sub"] == "Terminal agent§ · 66 items" and groups[4]["sub"] == "SWE agent¶ · 113 items", (groups[3]["sub"], groups[4]["sub"])
    assert [g["label"] for g in MR.protocol_groups(MR.charted(list(MR.ALL_CHART_BENCHMARKS)), bf16, MR.protocol_arms("bf16"))] == ["GPQA Diamond", "HealthBench Pro", "AutomationBench"]
    assert MR.protocol_arms("bf16")["stock"] == "stock" and MR.protocol_arms("fp8")["stock"] == "stock_fp8" and MR.protocol_arms("bf16")["t2"] == "loop_t2"
    rec = MR.published_figures_markdown(official)
    head_ = rec.split(" benchmarks of that chart that this study did run")[0]
    assert "AA-Briefcase v1.1 (Elo) 1486 Elo" in rec and "GPQA" not in head_ and head_.endswith("The three"), rec
    assert "Terminal Bench 4.1 21.2 (run here from 2026-12-06 with the sandboxes on Modal until the author stopped both suites unfinished at 23:23 UTC; its row is withheld" in head_ and "DeepSWE v1.1 61.8 (run here from" in head_ \
        and "except the two marked withheld" in head_, rec
    assert "(GPQA, HealthBench Professional, AutomationBench)" in rec, rec
    assert MR.len_cell({"mean_output_tokens": 12345.6, "n_errors": 2}, "terminal_bench_4_1") == "12,346 / 2" and MR.len_cell(None, "terminal_bench_4_1") == "—"
    assert MR.len_cell({"mean_output_tokens": 10.0}, "terminal_bench_4_1") == "10 / ?" and MR.EXPECTED_N["terminal_bench_4_1"] == 66 and len(MR.ALL_CHART_BENCHMARKS) + len(MR.REF_SUITES) == 14
    assert MR.len_cell({"mean_output_tokens": 2345.6, "n_errors": 0}, "deepswe_1_1") == "2,346 / 0" and MR.len_cell(None, "deepswe_1_1") == "—" and MR.EXPECTED_N["deepswe_1_1"] == 113
    line = MR.official_in_protocol_table(official)
    assert "GPQA 86.9 (this study's stock on GPQA Diamond: 80.0 BF16 / 80.5 FP8)" in line and "AutomationBench-AA 57.9 (this study's stock on AutomationBench: 50.0 BF16 / 50.5 FP8)" in line, line
    print("comparison against Qwen's published figures: ok")


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        bench = Path(td)
        (bench / MR.STRICT_DIR).mkdir()
        hub = strict_part(bench)
        official_part(hub)
    print("ALL OK")


if __name__ == "__main__":
    main()
