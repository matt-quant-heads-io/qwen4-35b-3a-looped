#!/usr/bin/env python3
"""CPU check of the published headline table (scripts/make_results.py hub_headline_table) on a synthetic bench directory:
the baseline column is the released card's transcribed stock figure, every other cell comes from the re-scoring JSONs,
a column whose arm has not been re-scored renders as `pending` and is reported, and the macro row is the mean of the six rows."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "bench"))
import make_results as MR  # noqa: E402
from author_protocol import AUTHOR  # noqa: E402


def synth(arms, lcb=True):
    suites = {}
    for suite, n in (("humaneval_plus_direct", 164), ("humanevalfix_think", 164), ("aime_2024_official", 30), ("aime_2025_official", 30)):
        suites[suite] = {a: {"n": n, "passed": n - 10 - i, "rescored_passed": n - 12 - i} for i, a in enumerate(arms)}
    out = {"suites": suites}
    if lcb:
        out["lcb60"] = {"n": 60, "per_arm": {a: {"passed": 40 - i, "rescored_passed": 36 - i} for i, a in enumerate(arms)}}
        out["hard33"] = {"n": 33, "per_arm": {a: {"passed": 15 - i, "rescored_passed": 12 - i} for i, a in enumerate(arms)}}
    return out


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        bench = Path(td)
        (bench / "author_protocol").mkdir()
        (bench / "author_protocol" / "rescore_bf16_arms.json").write_text(json.dumps(synth(["stock", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3"])))
        md, pending, raw = MR.hub_headline_table(bench)
        lines = [l for l in md.splitlines() if l.startswith("|")]
        assert lines[0].startswith("| suite | stock (chart) | BF16 2x | BF16 3x | BF16 2x + LoopCD | BF16 3x + LoopCD | FP8 2x | FP8 3x | FP8 2x + LoopCD | FP8 3x + LoopCD |"), lines[0]
        lcb = lines[2].split("|")[1:-1]
        assert lcb[0].strip() == "LiveCodeBench v6 (60)" and lcb[1].strip() == f"{100 * AUTHOR['ap_stock']['livecodebench_v6'] / 60:.1f}", lcb
        assert lcb[2].strip() == f"{100 * 35 / 60:.1f}" and lcb[6].strip() == "pending", lcb   # loop_t2 is index 1 of the synthetic arms -> 36-1
        he = lines[6].split("|")[1:-1]
        assert he[0].strip() == "HumanEval+ direct (164)" and he[2].strip() == f"{100 * (164 - 12 - 1) / 164:.1f}", he
        macro = lines[8].split("|")[1:-1]
        assert macro[0].strip() == "6-suite macro" and macro[6].strip() == "pending" and macro[2].strip() != "pending", macro
        assert len(pending) == 4 * 6 and all(p.startswith("FP8") for p in pending), pending[:3]
        assert [p.name for p in raw] == ["rescore_bf16_arms.json"], raw
        assert "transcribed, not measured here" in md and "this study's stock model, BF16, scored under the same rule" in md
        # the FP8 JSON fills the FP8 columns
        (bench / "author_protocol" / "rescore_fp8_arms.json").write_text(json.dumps(synth(["stock_fp8", "loop_t2_fp8", "loop_t3_fp8", "loopcd_t2_fp8", "loopcd_t3_fp8"])))
        md, pending, raw = MR.hub_headline_table(bench)
        assert not pending and "pending" not in md, pending
        macro = [l for l in md.splitlines() if l.startswith("| 6-suite macro")][0].split("|")[1:-1]
        assert all(c.strip() and c.strip() != "pending" for c in macro[1:]), macro
        print("hub headline table: ok (" + ", ".join(c.strip() for c in macro) + ")")
    print("ALL OK")


if __name__ == "__main__":
    main()
