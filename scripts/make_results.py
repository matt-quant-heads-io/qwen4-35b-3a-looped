#!/usr/bin/env python3
"""Build results/RESULTS.md, results/chart.png (the published comparison against Qwen's figures), results/chart_strict.png (the strict
six-suite table as a chart), the full-protocol charts (results/chart_full_protocol*.png: 13 benchmarks x every measured arm) and
results/raw/ for the open-channel loop-depth study (stock vs T=2 vs T=3).

    /opt/vllm/bin/python scripts/make_results.py [--bench /dev/shm/bench/adapter_study] [--runs /dev/shm/runs/adapter_study]
        [--data /dev/shm/data/v3_teacher] [--logs /dev/shm/logs/adapter_study] [--parity /dev/shm/bench/parity] [--out results]

Reads only files the harnesses wrote -- the `*.summary.json` of bench/gpqa_diamond.py, bench/healthbench_pro.py,
bench/ref_suites.py and bench/automationbench.sh, the `*.llm_summary.json` of bench/llm_answer_grade.py (LLM-read
final answers for GPQA / MMLU-Pro / AIME), each arm's trainer outputs (`metrics.jsonl`, `ckpt_*.json`), the data
manifests and the parity probe summaries -- and never recomputes a score.  For the
answer-matched suites the reported score is the LLM-read accuracy; the regex accuracy and the agreement between the
two readers are shown beside it, and a suite whose LLM grade is missing is flagged (regex only) rather than silently
reported.  Arms or suites without a summary render as "—"; a summary whose item count differs from the full suite is
flagged (⚠) under "Completeness".  Raw summaries and training logs are copied under results/raw/.  Directories named
smoke* / run1_* / _* under the bench root are never read.  results/NOTES.md, when present, is appended verbatim.
The LoopCD arms (the trained adapters with inference-time LoopCD-Hidden on), the GLM-5.4-style arm (a separately trained adapter of a
different recurrence), the Rapid-MLX ablations and the FP8 serving pass are reported in sections of their own; the full-protocol table
carries the three main arms, the charts carry every measured arm.

Charts (the look of the Qwen team's release charts: grouped vertical bars, the value above every bar, the looped arms in warm
gradients, their LoopCD variants in the flat lighter tone of the same hue, stock flat grey; a cell not measured yet is marked
"pending"): results/chart.png draws the comparison against Qwen's published figures (OFFICIAL_QWEN4_35B, the model card's chart) on the
three non-agentic benchmarks of that chart this study ran -- one panel per serving precision of the adapters (BF16, FP8), five bars per
benchmark (looped 2 passes, 2 passes + LoopCD, looped 3 passes, 3 passes + LoopCD, and Qwen's figure as a dashed bar) with the difference
to Qwen's figure above every adapter bar; the stock model measured here is not drawn and no chart draws the two agentic suites (author's
order of 2026-12-06 ≈ 22:40 UTC; CHART_OMIT_SUITES, stock_note: the stock figures stand in the notes as the protocol gap, and the tables
keep the stock column; the two agentic suites are withheld from the tables too while WITHHELD_SUITES names them, the
author's order of ≈ 23:00 UTC); results/chart_strict.png draws the strict six-suite table the same
way (five bars per group, stock = the official FP8 checkpoint, the one baseline of that table); results/chart_full_protocol.png is this
study's own protocol (12 benchmarks x the five BF16 arms against the BF16 stock, two rows), results/chart_full_protocol_fp8.png the same
five arms served from the FP8 checkpoint, and results/chart_full_protocol_other_arms.png the GLM-style adapter and the two ablations
against stock (one panel per family); the full-protocol charts draw Qwen's published figure dashed where the card reports the benchmark.  All are
built as SVG and rasterised with rsvg-convert (apt-get install -y librsvg2-bin; the Figtree font installed for fontconfig).
`--demo-layout` renders chart_demo.{svg,png} and chart_demo_published.{svg,png} from synthetic numbers (never chart.png, never
RESULTS.md).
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
import textwrap
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

ARMS: List[Tuple[str, str]] = [
    ("stock", "stock (1x)"),
    ("loop_t2", "2x"),
    ("loop_t3", "3x"),
]
ARM_SPEC = {"stock": ("stock", 1), "loop_t2": ("looped", 2), "loop_t3": ("looped", 3), "loopcd_t2": ("looped", 2), "loopcd_t3": ("looped", 3),
            "glm_t2": ("looped", 2), "abl_nople": ("stock", 1), "abl_qsa8k": ("stock", 1)}
# LoopCD arms (author's instruction 2026-12-05 12:56 UTC): the trained adapters served at their own depth with the serving plugin's
# inference-time LoopCD-Hidden at the vendored harness's per-depth setting (third_party/loopedqwen/scripts/vllm_eval_v4_six_arm.py: T=2 omega 0.20,
# T=3 omega 0.15, reference pass "first"; thinking-mode generation only, the direct-answer suites run with omega 0).  Reported in
# a section of their own beside the plain arm each differs from in exactly that one setting; the chart and the full-protocol table
# carry the three main arms.  (tag, label, the plain arm it is paired with, omega)
LOOPCD_ARMS: List[Tuple[str, str, str, float]] = [
    ("loopcd_t2", "2x + LoopCD", "loop_t2", 0.20),
    ("loopcd_t3", "3x + LoopCD", "loop_t3", 0.15),
]
LOOPCD_REF = "first"
# GLM-5.4-style arm (author's instruction 2026-12-05 12:56 UTC: "implement glm 5.4's looping mechanism"): a separately trained adapter
# of a different recurrence, served by the plugin's `residual_refine` mode -- the core block run T=2 times as plain recurrence (pass 2
# starts from pass 1's output; no workspace entry, no cross-pass mixers), GLM's "damp gate" as one zero-initialised gate vector per
# extra pass over the 4 x 2048 residual stream (s_2 = s_1 + g * (F(s_1) - s_1), tensor `residual_gates.0`), and the recipe's LoRA set
# trained from step 1 as the frozen-base surrogate of GLM's continued training of the shared block.  Same data, steps, schedule and
# seed as the main arms (`scripts/study/train_glm_arm.sh`, trainer flag `--loop-mode residual_refine`).  Reported in a section of its
# own beside stock and the 2x arm of the same depth; the chart and the full-protocol table carry the three main arms.
# (tag, label, depth, the main arm of the same depth)
GLM_ARMS: List[Tuple[str, str, int, str]] = [("glm_t2", "2x GLM-style", 2, "loop_t2")]
GLM_MODE = "residual_refine"
GLM_ADAPTER = {"glm_t2": "glm_t2"}   # benchmark arm tag -> training directory name under --runs
# Rapid-MLX ablation (author's instruction 2026-12-05 ~14:50 UTC: "implement this ... as a separate ablation", pointing at the post
# x.com/rapidmlx/status/2128922602962104701, which attributes Qwen4-35B-A3B's local slowness to its 4-lane Hyper-Connections, its
# PLE n-gram table and its QSA sparse attention).  Inference-time lesions of the STOCK model, scored with the full protocol beside
# stock: the PLE table's contribution knocked out (arm option ple=off: the layer runs, its output is replaced by its input) and the
# QSA indexer budget raised from 2,048 to 8,192 tokens (qsa_budget=8192: the largest this vLLM build's top-k kernels support, k = 2,048
# blocks of 4; dense attention for sequences up to 8,192 tokens, 4x the sparse budget beyond; the indexer still runs).  The Hyper-Connections cannot be removed without retraining and are profiled instead
# (bench/decode_profile.py: batch-1 decode ms/token, memory, kernel-time share by component).  (tag, label, option key, option value,
# what it ablates)
ABLATION_ARMS: List[Tuple[str, str, str, str, str]] = [
    ("abl_nople", "stock − PLE", "ple", "off", "PLE n-gram table contribution knocked out (layer runs, output replaced by its input)"),
    ("abl_qsa8k", "stock, QSA budget 8,192", "qsa_budget", "8192", "QSA indexer budget 2,048 → 8,192 tokens (the largest the shipped top-k kernels support; dense up to 8,192 tokens, 4× beyond; indexer kept)"),
]
# decode-profile rows (bench/decode_profile.py, one JSON per row under <bench>/decode_profile/): (tag, label)
PROFILE_ROWS: List[Tuple[str, str]] = [("stock", "stock (1x)"), ("abl_nople", "stock − PLE"), ("abl_qsa8k", "stock, QSA 8,192"), ("loop_t2", "2x"),
                                       ("loop_t3", "3x"), ("glm_t2", "2x GLM-style"), ("stock_mtp1", "stock + MTP draft (1 token; speed only)")]
PROFILE_CATEGORIES: List[Tuple[str, str]] = [
    ("hyper_connections", "Hyper-Connection gated residuals (mix / combine, grouped norm)"), ("moe", "MoE (experts, router, shared expert)"),
    ("linear_attention_gdn", "GatedDeltaNet linear attention"), ("qsa_indexer_topk", "QSA indexer + top-k selection"), ("qsa_attention", "QSA sparse attention"),
    ("ple_ngram", "PLE n-gram layer"), ("norms", "norms"), ("dense_gemm", "dense GEMMs (projections, lm head)"), ("sampling", "sampling"),
    ("copies_memops", "copies / memsets"), ("rotary_embedding", "rotary"), ("other", "other (unattributed)"),
]
# FP8 serving pass (author's instruction 2026-12-05 ~21:40 UTC: "Can you run everything in fp8 to compare the results", then "You don't
# have to train it can you just load the trained ones with fp8?").  Every arm is served a second time from the official FP8 checkpoint
# Qwen/Qwen4-35B-A3B-FP8 (block-quantized FP8 weights with dynamic FP8 activations, the PLE table stored in FP8; embeddings, lm_head, the
# Hyper-Connection mixers, the GDN projections, shared experts, routers and QSA projections unquantized) with the SAME adapters, prompts,
# seeds, caps, sampling, engine settings and graders -- nothing is retrained (arm option base=fp8, bench/common.py BASES; tags <arm>_fp8).
# The adapters were trained against the BF16 base's activations, so an adapter arm on FP8 is a train/serve mismatch, quantified by the
# parity probe (scripts/study/parity.sh BASE=fp8) before the benchmarks.  Reported in a section of its own, each FP8 arm beside its BF16
# run; the chart and the full-protocol table carry the BF16 main arms.  (fp8 tag, label, the BF16 arm it pairs with)
FP8_SNAPSHOT = "4d35041fcd017a5608bd83bb65388757919d029c"   # Qwen/Qwen4-35B-A3B-FP8
FP8_ARMS: List[Tuple[str, str, str]] = [
    ("stock_fp8", "stock (1x)", "stock"), ("loop_t2_fp8", "2x", "loop_t2"), ("loop_t3_fp8", "3x", "loop_t3"),
    ("glm_t2_fp8", "2x GLM-style", "glm_t2"), ("loopcd_t2_fp8", "2x + LoopCD", "loopcd_t2"), ("loopcd_t3_fp8", "3x + LoopCD", "loopcd_t3"),
    ("abl_nople_fp8", "stock − PLE", "abl_nople"), ("abl_qsa8k_fp8", "stock, QSA 8,192", "abl_qsa8k"),
]
FP8_PROFILE_ROWS: List[Tuple[str, str]] = [(f"{t}_fp8", lab) for t, lab in PROFILE_ROWS]   # decode_profile_<tag>_fp8.json
# parity summaries of the FP8 pass: /dev/shm/bench/parity/summary_<adapter>_fp8.json beside the BF16 summary_<adapter>.json
FP8_PARITY_ADAPTERS: List[Tuple[str, str]] = [("loop_t2", "looped T=2 (`loop_t2`)"), ("loop_t3", "looped T=3 (`loop_t3`)"),
                                              ("glm_t2", "GLM-style T=2 (`glm_t2`)")]
# benchmark arm tag -> training directory name under --runs
ARM_ADAPTER = {"loop_t2": "loop_t2", "loop_t3": "loop_t3"}
ADAPTERS: List[Tuple[str, str]] = [("loop_t2", "looped T=2"), ("loop_t3", "looped T=3")]
OWN_DEPTH = {"loop_t2": "nll_t2", "loop_t3": "nll_t3"}
OWN_DEPTH_LABEL = {"loop_t2": "T=2", "loop_t3": "T=3"}
SERVED_CKPT = "ckpt_best_alesha_v3.safetensors"
LLM_READ_SUITES = ("gpqa_diamond", "mmlu_pro_500", "aime_2024_official", "aime_2025_official")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import GRADER_PROFILES, JUDGE_EFFORT, JUDGE_LABEL, JUDGE_MODEL, JUDGE_PROVIDER, JUDGE_SHORT  # noqa: E402  (the pinned LLM grader)

# The second grader (author's instruction 2026-12-05 12:44 UTC): profile `gpt54low` of scripts/openrouter_client.py, run by
# scripts/study/grade_second_judge.sh into directories of its own (suffix `_gpt54low`).  Reported beside the primary, never
# instead of it: the chart and the full-protocol table carry the pinned grader; the second grader gets its own section.
SECOND_GRADER = "gpt54low"
SG = GRADER_PROFILES[SECOND_GRADER]

# (suite key, short label, protocol note).  Keys are the `suite` strings the harnesses write.
ALL_CHART_BENCHMARKS: List[Tuple[str, str, str]] = [
    ("gpqa_diamond", "GPQA Diamond", "198 Q, thinking xhigh, 32k cap, final answer read by the LLM grader"),
    ("healthbench_professional", "HealthBench Professional †", "525 examples, thinking high, 16k cap, LLM rubric grader (non-official)"),
    ("automationbench_public", "AutomationBench (public) ‡", "600 tasks, api toolset, xhigh, step cap 50, unseeded sampling"),
    ("terminal_bench_4_1", "Terminal-Bench 4.1 §", "66 tasks through Harbor, Terminus 2 agent (no context summarisation), 3 attempts per task, reasoning xhigh, one 64k context per trial, sandboxes on Modal"),
    ("deepswe_1_1", "DeepSWE v1.1 ¶", "113 tasks through Pier, mini-swe-agent 2.4.6, 1 attempt per task (pass@1), reasoning xhigh, one 64k context per trial, sandboxes on Modal"),
]
# The two agentic suites are withheld from every artefact for now -- author's orders of 2026-12-06: ≈ 22:40 UTC ("remove the stock plot from the
# graphs just compare to Qwen's published figure" remove terminal and deepSWE") for the graphs, ≈ 23:00 UTC ("remove all of this shit for now:" with
# the two pending rows of the headline table pasted) for the tables.  While WITHHELD_SUITES names a suite, load_summaries() drops its summaries,
# so no table, section, chart, raw copy or launch artefact carries it; its published figure stays in the not-run record with a note, its runs
# continue, and the protocol keeps its paragraphs.  Empty the tuple to report it again (the code paths are unchanged).  CHART_BENCHMARKS is the
# reported list; ALL_CHART_BENCHMARKS the full one.
WITHHELD_SUITES: Tuple[str, ...] = ("terminal_bench_4_1", "deepswe_1_1")
CHART_BENCHMARKS: List[Tuple[str, str, str]] = [b for b in ALL_CHART_BENCHMARKS if b[0] not in WITHHELD_SUITES]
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
    "gpqa_diamond": 198, "healthbench_professional": 525, "automationbench_public": 600, "terminal_bench_4_1": 66, "deepswe_1_1": 113,
    "humaneval_plus_direct": 164, "mbpp_plus_direct": 378, "humaneval_plus_think": 164, "mbpp_plus_think": 378,
    "humanevalfix_think": 164, "mmlu_pro_500": 500, "livecodebench_v6_full": 175,
    "aime_2024_official": 30, "aime_2025_official": 30,
}
N_BENCH = len(CHART_BENCHMARKS) + len(REF_SUITES)      # the full-protocol table: the chart benchmarks + the reference suites
AGENTIC_SUITES = ("terminal_bench_4_1", "deepswe_1_1")   # agent harnesses in Modal sandboxes: a trial = one attempt at one task, output tokens per trial
# The graphs (author's order of 2026-12-06 ≈ 22:40 UTC, verbatim: "remove the stock plot from the graphs just compare to Qwen's published figure"
# remove terminal and deepSWE"): the comparison against Qwen's figures (chart.png, the launch kit's table image and summary cards) draws the
# adapter arms against Qwen's published figure alone -- no bar for the stock model measured here (stock_note() states its figures as the
# protocol gap; the tables of RESULTS.md keep the stock column) -- and no chart draws these two suites whatever the tables carry (the tables
# kept their rows until the ≈ 23:00 UTC order withheld them too: WITHHELD_SUITES above; the launch kit leaves them out of every artefact).
CHART_OMIT_SUITES = AGENTIC_SUITES


def charted(rows: List[Tuple[str, str, str]]) -> List[Tuple[str, str, str]]:
    """The benchmark rows the charts draw: those outside CHART_OMIT_SUITES."""
    return [r for r in rows if r[0] not in CHART_OMIT_SUITES]

SKIP_DIR_PREFIXES = ("smoke", "run1_", "_", "strict_rescore")   # smoke tests, superseded runs kept for the record, caches, the re-scoring JSONs (their own section)

# The recipe recorded in the vendored code (third_party/loopedqwen/scripts/runpod_qwen4_35b_smart.py @ 33bc0da), run by
# scripts/study/train_arm.sh with one trained depth per arm; the flags below are identical for both arms.
TRAIN_FLAGS = ("core L12..27, mixers L15/19/23/27 (`--mixer-source core_exit`), entry and mixer rank 128, coda LoRA layers 8 / router LoRA rank 16 "
               "(frozen at zero: `--freeze-lora-steps 240`), `--delta-rms-match`, 240 steps x 4 micro-batches x 8,192-token packs, LR 1e-4 "
               "(gates x12), warm-up 15, cosine, weight decay 0.01, lam_kl 0.18, lam_stop 0.04, ret_frac 0.22, anchor dropout 0.20 (inert while LoRA is "
               "frozen), `--pin-layers all`, seed 42, eval every 40 steps and at step 60, budget guard loop_gain >= 0.001 at step 60 on the arm's own depth")

NOT_RUN_FALLBACK = f"""\
* VideoIndex v1.1 — removed from scope by the user (data deleted).
* NL2Repo, APEX-Agents v1.1 — need Docker/container sandboxes this unprivileged container cannot run.
  (Terminal-Bench 4.1 and DeepSWE v1.1 were run from 2026-12-06 with their sandboxes on Modal until the author stopped both suites unfinished at 23:23 UTC; their rows are withheld from this document
  -- author's order of 2026-12-06 ≈ 23:00 UTC -- and no figure of theirs is reported.)
* Work360, AA-Briefcase Elo, FrontierCode-AA 2.0, Chartography, AutomationBench-AA — private harnesses
  / gated; not reproducible outside their owners. (Public AutomationBench is the substitute.)
* HealthBench Professional is run with a non-official grader ({JUDGE_SHORT} over the published rubric)."""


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
def load_summaries(bench: Path, arms: Sequence[str], quiet_skip: Sequence[str] = ()) -> Tuple[Dict[Tuple[str, str], dict], List[str]]:
    """(suite, arm) -> summary.  For the answer-matched suites the sibling `.llm_summary.json` replaces the regex
    accuracy (kept as `acc_pct_regex`).  Duplicates: complete beats incomplete, then newest.  Returns the summaries
    and the completeness / protocol problems for the report.  Summaries of the arms in `quiet_skip` are skipped
    without a note (they belong to another arm set that is loaded separately)."""
    found: Dict[Tuple[str, str], dict] = {}
    problems: List[str] = []
    withheld: set = set()
    if not bench.is_dir():
        print(f"[results] WARNING: bench dir {bench} does not exist")
        return found, problems
    for p in sorted(bench.rglob("*.summary.json")):
        rel = p.relative_to(bench).parts
        if any(part.startswith(SKIP_DIR_PREFIXES) or part.endswith("_" + SECOND_GRADER) for part in rel[:-1]):
            continue   # smoke / superseded / cache directories, and the second grader's own directories (load_second_grader)
        s = read_json(p)
        if s is None:
            continue
        stem = p.name[: -len(".summary.json")]
        arm = s.get("arm") or next((a for a in arms if stem.endswith("_" + a)), None)
        if arm not in arms:
            if arm not in quiet_skip:
                print(f"[results] skipping {p} (arm {arm!r} not in {list(arms)})")
            continue
        suite = s.get("suite") or stem[: -(len(arm) + 1)]
        if suite in WITHHELD_SUITES:                      # withheld from every artefact for now (author's order of 2026-12-06 ≈ 23:00 UTC)
            withheld.add(suite)
            continue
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
                if g.get("model") != JUDGE_MODEL or g.get("effort") != JUDGE_EFFORT or g.get("provider") != JUDGE_PROVIDER:
                    problems.append(f"`{suite}` / `{arm}`: LLM grade made with {g} (protocol: {JUDGE_MODEL} @ {JUDGE_PROVIDER}, effort {JUDGE_EFFORT})")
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
    if withheld:
        print(f"[results] withheld from every artefact (author's order of 2026-12-06 ≈ 23:00 UTC): summaries of {sorted(withheld)} left out")
    return found, problems


def len_cell(s, suite: str) -> str:
    """Length cell of the extra sections' token tables: mean new tokens / answers cut by the length cap (AutomationBench: tasks
    aborted by the harness; Terminal-Bench and DeepSWE: mean output tokens per trial / trials that ended without a reward), as in
    the full-protocol length table."""
    if suite in AGENTIC_SUITES:
        if s is None or s.get("mean_output_tokens") is None:
            return "—"
        return f"{s['mean_output_tokens']:,.0f} / {s['n_errors'] if s.get('n_errors') is not None else '?'}"
    if s is None or s.get("mean_tokens") is None:
        return "—"
    tr = s.get("aborted") if suite == "automationbench_public" else s.get("length_truncated")
    return f"{s['mean_tokens']:,.0f} / {tr if tr is not None else '?'}"


def score_of(s: Optional[dict]) -> Optional[float]:
    if s is None:
        return None
    v = s.get("acc_pct", s.get("score_pct"))
    return None if v is None else float(v)


def benchmark_rows(summaries: Dict[Tuple[str, str], dict]) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    known = {k for k, _, _ in ALL_CHART_BENCHMARKS + REF_SUITES}   # a withheld suite is known, not an "extra" row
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
def arm_summary(d: Path) -> dict:
    """One arm's train_fp8_sft.py run: metrics.jsonl rows, the evaluated steps, the selected checkpoint and the launch record."""
    info: dict = {"exists": d.is_dir()}
    if not d.is_dir():
        return info
    info["ckpts"] = sorted(p.name for p in d.glob("ckpt_*.safetensors") if not p.name.endswith("_alesha_v3.safetensors"))
    rows = read_jsonl(d / "metrics.jsonl") if (d / "metrics.jsonl").is_file() else []
    info["rows"] = rows
    info["steps"] = max((int(r.get("step", 0)) for r in rows), default=0)
    losses = [float(r["loss"]) for r in rows[-20:] if r.get("loss") is not None]
    info["loss_last20"] = statistics.fmean(losses) if losses else None
    info["evals"] = [r for r in rows if r.get("nll_base_t1") is not None]
    info["nonfinite_steps"] = [r.get("step") for r in rows if r.get("loss") is not None and not abs(float(r["loss"])) < float("inf")]
    info["best"] = read_json(d / "ckpt_best_alesha_v3.json")
    info["final"] = read_json(d / "ckpt_final_alesha_v3.json") if (d / "ckpt_final_alesha_v3.json").is_file() else None
    lc = d / "launch_command.txt"
    info["launch"] = lc.read_text(errors="replace").strip() if lc.is_file() else ""
    fin = d / "ckpt_final_alesha_v3.safetensors"
    if lc.is_file() and fin.is_file():
        info["seconds"] = fin.stat().st_mtime - lc.stat().st_mtime
    return info


def ordering_lines(runs: Path) -> List[str]:
    """Held-out NLL ordering at the selected checkpoints, each arm at its own depth: T=3 < T=2 < stock (`nll_base_t1`,
    the frozen base model's NLL on the same 48 val rows, reported by both runs)."""
    vals = {}
    for adapter, _lab in ADAPTERS:
        b = read_json(runs / adapter / "ckpt_best_alesha_v3.json")
        v = (b or {}).get("val") or {}
        if v.get(OWN_DEPTH[adapter]) is not None:
            vals[adapter] = (float(v[OWN_DEPTH[adapter]]), int(b.get("step", 0)), float(v.get("nll_base_t1", float("nan"))))
    if len(vals) < 2:
        return []
    t3, t2 = vals["loop_t3"], vals["loop_t2"]
    stock = max(t2[2], t3[2])
    ok = t3[0] < t2[0] < stock
    return [f"* Selected checkpoints (T=2 step {t2[1]}, T=3 step {t3[1]}): T=3 {t3[0]:.5f} < T=2 {t2[0]:.5f} < stock {stock:.5f} "
            f"(`nll_base_t1` as reported by the two runs: {t2[2]:.5f} / {t3[2]:.5f}) — **{'satisfied' if ok else 'NOT satisfied'}**"]


def training_section(runs: Path, logs: Path) -> str:
    lines = []
    lines.append("Two adapters, one per loop arm, trained with the recipe recorded in the vendored code (`scripts/study/train_arm.sh` -> "
                 "`third_party/loopedqwen_next/scripts/train_fp8_sft.py`, the vendored PyTorch trainer): " + TRAIN_FLAGS + ". The only difference "
                 "between the arms is the trained depth (`--train-passes 2 --select-depth 2` vs `--train-passes 3 --select-depth 3`); every step of an "
                 "arm runs at its depth. The LoRA tensors stay frozen at zero for all 240 steps, so the trained parameters are the workspace entry and the "
                 "four cross-pass mixers (Open-Channel Phase A). Both arms read the same boundary-12 anchor store.")
    lines.append("")
    rows = []
    for adapter, lab in ADAPTERS:
        a = arm_summary(runs / adapter)
        if not a["exists"]:
            rows.append([lab, "not run"] + ["—"] * 9)
            continue
        b = a.get("best") or {}
        v = b.get("val") or {}
        own = OWN_DEPTH[adapter]
        dur = f"{int(a['seconds'] // 3600)} h {int(a['seconds'] % 3600 // 60)} min" if a.get("seconds") else "—"
        rows.append([lab, str(a["steps"]), dur, fmt(a.get("loss_last20"), 4), str(b.get("step", "—")), fmt(v.get("nll_base_t1"), 5), fmt(v.get("nll_t2"), 5),
                     fmt(v.get("nll_t3"), 5), fmt(v.get(own), 5), fmt(v.get(own.replace("nll", "loop_gain")), 5),
                     f"{b.get('num_tensors', '—')} / {b.get('num_parameters', 0):,}" if b else "—"])
    lines.append(md_table(["adapter", "steps done", "wall time", "train loss (last 20)", "selected step", "val nll T=1 (stock)", "val nll T=2", "val nll T=3",
                           "val nll at own depth", "loop gain at own depth", "tensors / params in the served file"],
                          rows, ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]))
    lines.append("")
    lines.append("Validation (`metrics.jsonl` rows carrying `nll_*`; teacher-forced nats per supervised token on the 48 `val` rows of the anchor store, "
                 "evaluated at steps 40, 60, 80, 120, 160, 200 and 240). `nll_base_t1` is the frozen base model from the same anchors (the stock arm), "
                 "`nll_anchor_only_t2` runs two passes with the cross-pass channel shut, and the step-0 adapter is an exact identity (every depth equals "
                 "`nll_base_t1`). `ckpt_best` is the evaluated step with the lowest NLL at the arm's own depth, provided it improves on step 0; the "
                 "served file is its `alesha_v3` export.")
    for adapter, lab in ADAPTERS:
        a = arm_summary(runs / adapter)
        if not a["exists"] or not a.get("evals"):
            continue
        best_step = (a.get("best") or {}).get("step")
        erows = []
        for r in a["evals"]:
            st = int(r["step"])
            mark = "**" if st == best_step else ""
            erows.append([f"{mark}{st}{mark}", fmt(r.get("nll_base_t1"), 5), fmt(r.get("nll_t2"), 5), fmt(r.get("nll_anchor_only_t2"), 5), fmt(r.get("nll_t3"), 5),
                          fmt(r.get("loop_gain_t2"), 5), fmt(r.get("state_gain_t2"), 5), fmt(r.get("loop_gain_t3"), 5)])
        lines.append("")
        lines.append(f"{lab} — evaluated steps (bold = selected `ckpt_best`):")
        lines.append("")
        lines.append(md_table(["step", "nll T=1 (stock)", "nll T=2", "nll anchor-only T=2", "nll T=3", "loop gain T=2", "state gain T=2", "loop gain T=3"],
                              erows, ["---:"] * 8))
    ordering = ordering_lines(runs)
    if ordering:
        lines.append("")
        lines.append("Held-out ordering (T=3 < T=2 < stock), each adapter at its own depth:")
        lines.append("")
        lines.extend(ordering)
    details = []
    for adapter, lab in ADAPTERS:
        a = arm_summary(runs / adapter)
        if not a["exists"]:
            continue
        bits = [f"checkpoints: {', '.join(a.get('ckpts') or []) or 'none yet'}"]
        if a.get("nonfinite_steps"):
            bits.append(f"NON-FINITE losses at steps {a['nonfinite_steps'][:5]}")
        if a.get("launch"):
            first = a["launch"].splitlines()[0].lstrip("# ")
            bits.append(f"launch record: {first}")
        details.append(f"* **{lab}** — " + "; ".join(bits))
    if details:
        lines.append("")
        lines.extend(details)
    return "\n".join(lines)


# ----------------------------------------------------------------------------- data
def data_section(data: Path, teacher_dir: Path) -> str:
    lines = []
    m = read_json(data / "manifest.json")
    if m:
        bm = m.get("rows_by_mode") or {}
        dom = m.get("rows_by_mode_domain") or {}
        pool = m.get("pool_recipe") or {}
        lines.append(f"Self-distillation (`{data}`, `scripts/study/launch_self_distill.sh` -> `third_party/loopedqwen/scripts/distill_qwen4_35b_traces.py`, the "
                     f"recorded recipe): the **stock model itself** (`{Path(str(m.get('model_snapshot', ''))).name}`, {m.get('model_dtype')}) served by vLLM "
                     f"{m.get('vllm')} as {m.get('num_shards')} shards on GPUs {', '.join(m.get('gpus') or [])}, prompt pool {pool.get('n_code')} / {pool.get('n_bugfix')} / "
                     f"{pool.get('n_math')} / {pool.get('n_agent')} (code / bug-fix / math / invoice tools, scrubbed against the benchmark caches), best-of-3 thinking "
                     f"rollouts at temperature 1.0 / top-p 0.95 / top-k 20 (shortest execution-verified rollout kept) and a direct-mode row for 35 % of the solved "
                     f"prompts, every candidate verified inside the grader sandbox"
                     + (f": **{m['rows_total']:,} verified rows** ({bm.get('think', 0):,} thinking, {bm.get('direct', 0):,} direct; "
                        + "; ".join(f"{k} {v:,}" for k, v in sorted(dom.items())) + f"), {m.get('tokens_total', 0):,} completion tokens, started {m.get('started_utc')}, "
                        f"finished {m.get('finished_utc')}; file SHA-256 `{str(m.get('output_sha256', ''))[:16]}…`." if m.get("rows_total") is not None
                        else f"; started {m.get('started_utc')} — **not finished at render time**."))
    else:
        lines.append(f"(Self-distillation manifest {data / 'manifest.json'} not available at render time.)")
    rs = read_json(data / "rows_summary.json")
    if rs:
        bb = rs.get("by_bucket") or {}
        lines.append(f"Rows (`build_qwen4_anchor_rows.py`, defaults: 1,220 thinking + 380 direct rows, seed 42, max 8,192 tokens): {rs.get('rows', 0):,} rows — "
                     + ", ".join(f"{bb.get(k, 0):,} {k}" for k in ("val", "ret", "sup")) + f"; {rs.get('tokens_total', 0):,} tokens, {rs.get('supervised_tokens_total', 0):,} "
                     f"supervised; rows file SHA-256 `{str(rs.get('rows_sha256', ''))[:16]}…`.")
    an = read_json(data / "anchors_summary.json")
    if an:
        lines.append(f"Boundary-12 anchors (`produce_fp8_anchors.py --core-start 12`, `/dev/shm/data/anchors_b12`): {an.get('entries', 0):,} entries "
                     f"({', '.join(f'{v:,} {k}' for k, v in sorted((an.get('by_bucket') or {}).items()))}), {an.get('bytes', 0) / 1024**3:.1f} GiB, one SHA-256-verified "
                     "safetensors file per row; shared read-only by both arms.")
    tm = read_json(teacher_dir / "manifest.json") if teacher_dir.is_dir() else None
    if tm:
        rows = tm.get("rows_on_disk") or {}
        api = tm.get("api") or {}
        lines.append(f"Provenance: a {JUDGE_LABEL} distillation teacher ran before the redesign and was stopped (`{teacher_dir}`: {nfmt(rows.get('think'))} thinking / "
                     f"{nfmt(rows.get('direct'))} direct rows" + (f", {nfmt(api.get('calls'))} API calls, ${float(api['cost_usd']):.2f}" if api.get("cost_usd") is not None else "")
                     + "); none of its rows is used anywhere in this study.")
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
    sums = [read_json(p) for p in sorted(parity.glob("summary_loop_t*.json"))]
    sums = [x for x in sums if x]
    if sums:
        lines.append("Trainer / serving parity (`bench/parity_probe_torch.py`, `bench/parity_probe_vllm.py`, `bench/parity_summary.py`): teacher-forced NLL "
                     "(nats/token) of the trainer's 48 held-out `val` rows, scored by the trainer from the stored anchors (its own val metric), by the trainer with "
                     "the prelude recomputed live, and by the vLLM serving plugin on identical token ids (`prompt_logprobs`); stock rows compare the plugin-free "
                     "engine with the trainer's T=1 path.")
        for x in sums:
            ck = Path(str(x.get("ckpt", "")))
            lines.append("")
            lines.append(f"Adapter `{ck.parent.name}/{ck.name}` (SHA-256 `{str(x.get('ckpt_sha256', ''))[:16]}…`, {x['trainer_summary'].get('tokens', 0):,} supervised tokens):")
            lines.append("")
            lines.append(x["markdown"])
            c = x.get("causality") or {}
            if c:
                lines.append("")
                lines.append("Causality (every token after a split inside the supervised span replaced by random ids; change of the prefix next-token "
                             "log-probabilities, max / mean abs nats per token, next to the batch-composition control, the unchanged sequence scored as row 0 "
                             "of a two-row batch, which is what kernel numerics alone do to this MoE's bf16 forward; a leak would make the perturbation "
                             "effect systematically larger): "
                             + "; ".join(f"{k}: perturbed {v['logprob_prefix_perturbed_max']:.2f} / {v['logprob_prefix_perturbed_mean_abs']:.4f} vs control "
                                         f"{v['logprob_prefix_control_max']:.2f} / {v['logprob_prefix_control_mean_abs']:.4f} ({v['items']} items, "
                                         f"{v['prefix_tokens']:,} prefix tokens, deterministic {v['deterministic']})" for k, v in sorted(c.items())) + ".")
            u = x.get("unit_tests") or {}
            if u:
                qsa = u.get("qsa") or []
                gk = u.get("gdn_kernel") or {}
                cv = u.get("conv") or {}
                lines.append("")
                lines.append("Component causality in fp32 (floor exactly zero): sparse attention, trainer path vs transformers reference, max abs diff "
                             + ", ".join(f"{q['patched_vs_reference_max_abs_diff']:.1e} (layer {q['layer']})" for q in qsa)
                             + "; prefix change under suffix replacement " + ", ".join(f"{q['patched_prefix_change_max']:g} / {q['reference_prefix_change_max']:g}" for q in qsa)
                             + f" (patched / reference, after the split {max((q['after_split_change'] for q in qsa), default=0):.3g}); GDN kernel prefix change "
                             + (f"{gk.get('prefix_change_max'):g} (pure-torch reference {gk.get('reference_prefix_change_max', float('nan')):g}; fla vs "
                                f"{'pure-torch' if gk.get('reference_is_pure_torch') else 'DISPATCHED (not pure-torch)'} reference max abs diff "
                                f"{gk.get('fla_vs_torch_reference_max_abs_diff'):.2e}, after the split {gk.get('after_split_change', float('nan')):.3g})" if "prefix_change_max" in gk else str(gk))
                             + f"; causal conv prefix change {cv.get('prefix_change_max', float('nan')):g}.")
    else:
        lines.append("(Parity probe summaries not available at render time.)")
    # 2. which adapter each arm served
    rows = []
    for arm in arms:
        specs = sorted({(str(s.get("mode")), str(s.get("passes")), str(s.get("ckpt"))) for (su, a), s in summaries.items() if a == arm})
        expected = "none" if arm == "stock" else str(runs / ARM_ADAPTER[arm] / SERVED_CKPT)
        for mode, passes, ck in specs or [("—", "—", "—")]:
            ok = "—" if ck == "—" else ("yes" if ck == expected else "**NO**")
            rows.append([f"`{arm}`", mode, passes, f"`{ck}`", ok])
    lines.append("")
    lines.append("Adapter served per arm (from every summary's `mode` / `passes` / `ckpt`; expected: the arm's own `ckpt_best_alesha_v3.safetensors`, stock none):")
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
                     ", ".join(f"{a} {s.get('rubric_calls')}/{s.get('unparsed_grades')}/{s.get('grader_retried_calls', '—')}" for a, s in hb if s)
                     + "; per-call cap " + ", ".join(f"{a} {s.get('grader_max_tokens', '—')}" for a, s in hb if s) + " tokens (an item without a verdict counts as not met).")
    return "\n".join(lines)


def ledger_cost_by_arm(path: Path) -> Dict[str, float]:
    """Per-arm cost from a grader ledger (its `tag` is `<arm>::<id>::<rubric index>`); a summary's `grader_api` block is the
    grading process's cumulative counter, so a multi-arm pass leaves the per-arm figure only in the ledger."""
    out: Dict[str, float] = {}
    if not path.is_file():
        return out
    for r in read_jsonl(path):
        arm = str(r.get("tag") or "").split("::")[0]
        out[arm] = out.get(arm, 0.0) + float(r.get("cost") or 0.0)
    return out


def load_second_grader(bench: Path, arms: Sequence[str]) -> Tuple[Dict[Tuple[str, str], dict], List[str]]:
    """(suite, arm) -> summary written by the second grader: HealthBench under `healthbench_<profile>/`, the answer
    extraction under `<arm>/gpqa_diamond_<profile>/` and `<arm>/ref_suites_<profile>/`.  Every summary must record the
    profile's model, host and effort.  Missing files are reported as problems (the second grading covers every arm or none)."""
    found: Dict[Tuple[str, str], dict] = {}
    problems: List[str] = []
    hb_dir = bench / f"healthbench_{SECOND_GRADER}"
    for arm in arms:
        p = hb_dir / f"healthbench_pro_{arm}.summary.json"
        s = read_json(p) if p.is_file() else None
        if s is None:
            problems.append(f"second grader ({SG['label']}): HealthBench summary for `{arm}` missing (`{p}`)")
        else:
            if SG["model"] not in str(s.get("grader") or "") or f"reasoning_effort={SG['effort']}" not in str(s.get("grader") or ""):
                problems.append(f"second grader: `{p}` was graded by `{str(s.get('grader'))[:80]}`, not {SG['model']} at {SG['effort']}")
            if int(s.get("n") or 0) != EXPECTED_N["healthbench_professional"]:
                problems.append(f"second grader: HealthBench `{arm}` covers {s.get('n')} examples, the suite has {EXPECTED_N['healthbench_professional']}")
            s["_path"] = str(p)
            found[("healthbench_professional", arm)] = s
        for suite in LLM_READ_SUITES:
            sub = "gpqa_diamond" if suite == "gpqa_diamond" else "ref_suites"
            kp = bench / arm / f"{sub}_{SECOND_GRADER}" / f"{suite}_{arm}.llm_summary.json"
            k = read_json(kp) if kp.is_file() else None
            if k is None:
                problems.append(f"second grader ({SG['label']}): `{suite}` / `{arm}` extraction summary missing (`{kp}`)")
                continue
            g = k.get("grader") or {}
            if (g.get("model"), g.get("provider"), g.get("effort")) != (SG["model"], SG["provider"], SG["effort"]):
                problems.append(f"second grader: `{kp}` was graded with {g}, not {SG['model']} @ {SG['provider']} at {SG['effort']}")
            k["_path"] = str(kp)
            k["_grades_path"] = str(kp.with_name(kp.name.replace(".llm_summary.json", ".llm_grades.jsonl")))
            found[(suite, arm)] = k
    return found, problems


def _row_verdicts(path: Optional[str]) -> Dict[Any, Optional[str]]:
    """row key -> the answer the grader read off (None = no answer), from a `*.llm_grades.jsonl`."""
    out: Dict[Any, Optional[str]] = {}
    if not path or not Path(path).is_file():
        return out
    for r in read_jsonl(Path(path)):
        key = r.get("id") if r.get("id") is not None else r.get("i")
        out[key] = r.get("llm_extracted")
    return out


def second_grader_section(summaries: Dict[Tuple[str, str], dict], second: Dict[Tuple[str, str], dict], bench: Path, arms: Sequence[str]) -> str:
    """RESULTS.md section: the second grader's HealthBench scores beside the primary's, and its answer extraction beside the
    primary's and the regex scorer's, with row-level agreement between the two readers."""
    lines: List[str] = []
    lines.append(f"Second grader: `{SG['model']}` via OpenRouter, provider pinned to {SG['provider']}, `reasoning_effort={SG['effort']}` -- the judge model and "
                 f"effort behind the official HealthBench Professional numbers, over the public simple-evals template (OpenAI's official implementation is "
                 f"internal, so this is still not an official score). Same responses, template, seeds and caps as the primary grader ({JUDGE_LABEL}); "
                 f"files under `*_{SECOND_GRADER}/`. The headline table and the chart carry the primary grader.\n")
    hb_rows = []
    hb_cost = ledger_cost_by_arm(bench / f"healthbench_{SECOND_GRADER}" / "healthbench_llm_grader_ledger.jsonl")
    pr_cost = ledger_cost_by_arm(bench / "healthbench" / "healthbench_llm_grader_ledger.jsonl")
    for arm, lab in ARMS:
        if arm not in arms:
            continue
        a = summaries.get(("healthbench_professional", arm))
        b = second.get(("healthbench_professional", arm))
        pa, pb = score_of(a), score_of(b)
        hb_rows.append([lab, fmt(pa), fmt(pb), "—" if pa is None or pb is None else f"{pb - pa:+.1f}",
                        "—" if not b else f"{b.get('rubric_calls')}/{b.get('unparsed_grades')}/{b.get('grader_retried_calls', '—')}",
                        "—" if arm not in pr_cost else f"${pr_cost[arm]:.2f}", "—" if arm not in hb_cost else f"${hb_cost[arm]:.2f}"])
    lines.append("HealthBench Professional (%), both graders on the same responses:\n")
    lines.append(md_table(["arm", JUDGE_SHORT + " (primary)", SG["short"], "Δ second − primary", "second: calls/unparsed/re-sampled", "cost primary (ledger)", "cost second (ledger)"],
                          hb_rows, ["---"] + ["---:"] * 6))
    ex_rows = []
    for suite in LLM_READ_SUITES:
        for arm in arms:
            s = summaries.get((suite, arm))
            k1 = (s or {}).get("_llm")
            k2 = second.get((suite, arm))
            if not k1 and not k2:
                continue
            v1 = _row_verdicts((s or {}).get("_llm_path", "").replace(".llm_summary.json", ".llm_grades.jsonl") if s else None)
            v2 = _row_verdicts((k2 or {}).get("_grades_path"))
            both = [key for key in v1 if key in v2]
            same = sum(1 for key in both if v1[key] == v2[key])
            ex_rows.append([suite, arm, fmt((k2 or {}).get("llm_acc_pct")), fmt((k1 or {}).get("llm_acc_pct")), fmt((k1 or k2 or {}).get("prog_acc_pct")),
                            "—" if not k2 else f"{k2.get('agreement')}/{k2.get('n')}", "—" if not both else f"{same}/{len(both)}",
                            "—" if not k2 else str(k2.get("unparsed_or_failed_calls")), "—" if not k2 else f"${float((k2.get('api') or {}).get('cost_usd', 0)):.2f}"])
    if ex_rows:
        lines.append("")
        lines.append("Final-answer extraction (accuracy %, exact match with the gold key after the reader extracts the answer):\n")
        lines.append(md_table(["suite", "arm", SG["short"] + " acc", JUDGE_SHORT + " acc", "regex acc", "second vs regex", "same answer read (second vs primary)", "failed calls", "cost"],
                              ex_rows, ["---", "---"] + ["---:"] * 7))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- LoopCD arms
def engine_cd_omegas(logs: Path, tag: str) -> Dict[str, List[str]]:
    """step -> the distinct `cd_omega=` values in the serving plugin's adapter-load lines of that arm's step logs
    (`bench_<step>_<tag>*.log`): the only readback of the engine's effective LoopCD weight (vLLM serialises no config getter)."""
    out: Dict[str, List[str]] = {}
    for p in sorted(logs.glob("bench_*.log")):
        if f"_{tag}" not in p.name:
            continue
        step = p.name[len("bench_"):].split(f"_{tag}", 1)[0]
        vals = sorted(set(re.findall(r"Loaded \S+ adapters from \S+ \(T=\d+,[^)]*cd_omega=([\d.]+)\)", p.read_text(errors="replace"))))
        if vals:
            out[step] = vals
    return out


def check_loopcd_summaries(summaries: Dict[Tuple[str, str], dict], lc: Dict[Tuple[str, str], dict]) -> List[str]:
    """Protocol checks of the LoopCD arms' summaries: the recorded omega is the protocol's for thinking-mode suites and 0 for the
    direct-answer suites, the reference pass is the protocol's, and the adapter and depth are the paired plain arm's."""
    problems: List[str] = []
    for tag, _lab, plain, omega in LOOPCD_ARMS:
        for (suite, arm), s in sorted(lc.items()):
            if arm != tag:
                continue
            thinking = bool(s.get("thinking", True))
            want = omega if thinking else 0.0
            got = s.get("cd_omega")
            if got is None or abs(float(got) - want) > 1e-9:
                problems.append(f"`{suite}` / `{arm}`: summary records cd_omega={got!r}, the protocol is {want:g} ({'thinking' if thinking else 'direct'} suite)")
            if want > 0 and s.get("cd_ref") != LOOPCD_REF:
                problems.append(f"`{suite}` / `{arm}`: summary records cd_ref={s.get('cd_ref')!r}, the protocol is {LOOPCD_REF!r}")
            ps = summaries.get((suite, plain))
            if ps is not None:
                if str(ps.get("ckpt")) != str(s.get("ckpt")):
                    problems.append(f"`{suite}` / `{arm}`: adapter `{s.get('ckpt')}` differs from `{plain}`'s `{ps.get('ckpt')}`")
                if str(ps.get("passes")) != str(s.get("passes")):
                    problems.append(f"`{suite}` / `{arm}`: passes={s.get('passes')} differs from `{plain}`'s {ps.get('passes')}")
    return problems


def loopcd_section(summaries: Dict[Tuple[str, str], dict], lc: Dict[Tuple[str, str], dict], second: Dict[Tuple[str, str], dict],
                   lc_second: Dict[Tuple[str, str], dict], all_rows: Sequence[Tuple[str, str, str]], logs: Path, lc_problems: List[str]) -> str:
    """RESULTS.md section: each LoopCD arm beside the plain arm it is paired with (same adapter, same depth; LoopCD on vs off)."""
    lines: List[str] = []
    lines.append("The **same** trained adapter at the **same** depth as the plain arm, with the serving plugin's inference-time LoopCD-Hidden "
                 "(arXiv:2610.02185) switched on at the vendored harness's setting for that depth (`third_party/loopedqwen/scripts/vllm_eval_v4_six_arm.py`: "
                 "T=2 ω 0.20, T=3 ω 0.15, reference pass \"first\", RMS matching on). Thinking-mode generation only, as in that harness: the "
                 "direct-answer suites (HumanEval+ / MBPP+ direct) run with ω 0. Nothing else changes (adapter, prompts, seeds, caps, sampling, graders), so "
                 "every Δ below is the effect of exactly one inference-time setting. The adapters were trained without LoopCD. Protocol §1, §5, §7.\n")
    rows = []
    for tag, lab, plain, omega in LOOPCD_ARMS:
        specs = sorted({(str(s.get("mode")), str(s.get("passes")), str(s.get("ckpt"))) for (su, a), s in lc.items() if a == tag})
        n_sum = sum(1 for (su, a) in lc if a == tag)
        omegas = sorted({float(s.get("cd_omega") or 0.0) for (su, a), s in lc.items() if a == tag})
        refs = sorted({str(s.get("cd_ref")) for (su, a), s in lc.items() if a == tag and float(s.get("cd_omega") or 0.0) > 0})
        eng = engine_cd_omegas(logs, tag)
        if len(specs) > 1:
            lc_problems.append(f"arm `{tag}` mixes several adapters / topologies across its summaries: " + "; ".join("/".join(sp) for sp in specs))
        ck = "—" if not specs else ("**MIXED**" if len(specs) > 1 else f"`{specs[0][2]}`")
        rows.append([f"`{tag}`", lab, f"`{plain}`", f"{omega:g} / {LOOPCD_REF}", "/".join(f"{o:g}" for o in omegas) or "—", "/".join(refs) or "—",
                     "; ".join(f"{k}: {','.join(v)}" for k, v in eng.items()) or "—", ck, str(n_sum)])
    lines.append(md_table(["arm", "label", "plain arm (same adapter, depth)", "ω / reference pass (protocol)", "ω recorded in summaries", "reference pass recorded",
                           "cd_omega in the plugin's load lines (step log)", "adapter checkpoint", "summaries found"], rows, ["---"] * 8 + ["---:"]))
    lines.append("\nThe summaries record two ω values per arm by design: the protocol's for thinking-mode suites and 0 for the direct-answer suites.\n")

    def cell(s: Optional[dict], suite: str) -> str:
        v = score_of(s)
        if v is None:
            return "—"
        flag = ("" if s.get("_complete", True) else " ⚠") + (" (regex)" if (suite in LLM_READ_SUITES and s.get("_llm") is None) else "")
        return f"{v:.1f}{flag}"

    def delta(a: Optional[dict], b: Optional[dict]) -> str:
        va, vb = score_of(a), score_of(b)
        return "—" if va is None or vb is None else f"{vb - va:+.1f}"

    head = ["benchmark"]
    for tag, lab, plain, omega in LOOPCD_ARMS:
        plab = dict(ARMS)[plain]
        head += [plab, f"{lab} (ω {omega:g})", f"Δ LoopCD − {plab}"]
    rows = []
    for suite, label, _note in all_rows:
        cells = [label]
        for tag, _lab, plain, _omega in LOOPCD_ARMS:
            a, b = summaries.get((suite, plain)), lc.get((suite, tag))
            cells += [cell(a, suite), cell(b, suite), delta(a, b)]
        rows.append(cells)
    lines.append("Accuracy / score (%), pinned grader where one is involved; flags as in the full-protocol table:\n")
    lines.append(md_table(head, rows, ["---"] + ["---:"] * (len(head) - 1)))
    rows = []
    for suite, label, _note in all_rows:
        cells = [label]
        for tag, _lab, plain, _omega in LOOPCD_ARMS:
            for s in (summaries.get((suite, plain)), lc.get((suite, tag))):
                cells.append(len_cell(s, suite))
        rows.append(cells)
    head2 = ["benchmark"]
    for tag, lab, plain, omega in LOOPCD_ARMS:
        head2 += [dict(ARMS)[plain], f"{lab}"]
    lines.append("\nMean new tokens per item / answers cut by the length cap (AutomationBench: tasks aborted). LoopCD-Hidden changes output length, so lengths are reported beside the scores:\n")
    lines.append(md_table(head2, rows, ["---"] + ["---:"] * (len(head2) - 1)))
    rows = []
    for tag, lab, plain, _omega in LOOPCD_ARMS:
        a, b = summaries.get(("healthbench_professional", plain)), lc.get(("healthbench_professional", tag))
        a2, b2 = second.get(("healthbench_professional", plain)), lc_second.get(("healthbench_professional", tag))
        rows.append([lab, fmt(score_of(a)), fmt(score_of(b)), delta(a, b), fmt(score_of(a2)), fmt(score_of(b2)), delta(a2, b2)])
    lines.append("\nHealthBench Professional (%) under both graders, LoopCD off → on:\n")
    lines.append(md_table(["pair", f"{JUDGE_SHORT}: off", f"{JUDGE_SHORT}: on", "Δ", f"{SG['short']}: off", f"{SG['short']}: on", "Δ"], rows, ["---"] + ["---:"] * 6))
    rows = []
    for suite in LLM_READ_SUITES:
        for tag, lab, _plain, _omega in LOOPCD_ARMS:
            s = lc.get((suite, tag))
            k1 = (s or {}).get("_llm")
            k2 = lc_second.get((suite, tag))
            if not s:
                continue
            rows.append([suite, lab, fmt((k1 or {}).get("llm_acc_pct")), fmt((k2 or {}).get("llm_acc_pct")), fmt(s.get("acc_pct_regex", s.get("acc_pct") if k1 is None else None)),
                         "—" if not k1 else f"{k1.get('agreement')}/{k1.get('n')}"])
    if rows:
        lines.append("\nFinal-answer extraction for the LoopCD arms (accuracy %, both readers and the regex scorer):\n")
        lines.append(md_table(["suite", "arm", f"{JUDGE_SHORT} acc", f"{SG['short']} acc", "regex acc", "primary vs regex"], rows, ["---", "---"] + ["---:"] * 4))
    if lc_problems:
        lines.append("\n### LoopCD completeness and protocol checks\n")
        lines.extend(f"* {p}" for p in lc_problems)
    return "\n".join(lines)


# ----------------------------------------------------------------------------- GLM-5.4-style arm
def engine_modes(logs: Path, tag: str) -> Dict[str, List[str]]:
    """step -> the distinct `mode=` values in the serving plugin's adapter-load lines of that arm's step logs (`bench_<step>_<tag>*.log`):
    the plugin switches to the checkpoint's mode (`gated_workspace` / `residual_refine`) from the sidecar and reports it there."""
    out: Dict[str, List[str]] = {}
    for p in sorted(logs.glob("bench_*.log")):
        if f"_{tag}" not in p.name:
            continue
        step = p.name[len("bench_"):].split(f"_{tag}", 1)[0]
        vals = sorted(set(re.findall(r"Loaded \S+ adapters from \S+ \(T=\d+, control_t1=\w+, mode=(\w+)", p.read_text(errors="replace"))))
        if vals:
            out[step] = vals
    return out


def glm_sidecar(runs: Path, tag: str) -> Optional[dict]:
    p = runs / GLM_ADAPTER[tag] / "ckpt_best_alesha_v3.json"
    return read_json(p) if p.is_file() else None


def check_glm_summaries(glm: Dict[Tuple[str, str], dict], runs: Path) -> List[str]:
    """Protocol checks of the GLM-style arm: the served file is the arm's own `ckpt_best`, whose sidecar records mode `residual_refine`,
    no mixer layers and the arm's depth; every summary records that file, the arm's depth and LoopCD off."""
    problems: List[str] = []
    for tag, _lab, depth, _pair in GLM_ARMS:
        expected = str(runs / GLM_ADAPTER[tag] / SERVED_CKPT)
        side = glm_sidecar(runs, tag)
        if side is not None:
            cfg = side.get("loop_config") or {}
            if cfg.get("mode") != GLM_MODE:
                problems.append(f"`{tag}`: the served checkpoint's sidecar records mode {cfg.get('mode')!r}; the arm is {GLM_MODE!r}")
            if cfg.get("mixer_layers"):
                problems.append(f"`{tag}`: the served checkpoint's sidecar records mixer layers {cfg.get('mixer_layers')} (the GLM-style arm has none)")
            if int(side.get("T_max") or 0) != depth:
                problems.append(f"`{tag}`: the served checkpoint's sidecar records T_max {side.get('T_max')}; the arm's depth is {depth}")
        for (suite, arm), s in sorted(glm.items()):
            if arm != tag:
                continue
            if float(s.get("cd_omega") or 0.0) != 0.0:
                problems.append(f"`{suite}` / `{arm}`: summary records cd_omega={s.get('cd_omega')} (the GLM-style arm runs with LoopCD off)")
            if str(s.get("ckpt")) != expected:
                problems.append(f"`{suite}` / `{arm}`: adapter `{s.get('ckpt')}` is not the arm's `{expected}`")
            if str(s.get("passes")) != str(depth):
                problems.append(f"`{suite}` / `{arm}`: passes={s.get('passes')}; the arm's depth is {depth}")
    return problems


def glm_training_lines(runs: Path) -> List[str]:
    """The GLM-style adapter's training run in the terms of the main arms' training table (no anchor-only / state-gain columns: the mode
    has no cross-pass channel to shut), plus the damp-gate and LoRA magnitudes the trainer logs at every evaluated step."""
    lines: List[str] = []
    rows = []
    for tag, lab, depth, _pair in GLM_ARMS:
        a = arm_summary(runs / GLM_ADAPTER[tag])
        own = f"nll_t{depth}"
        if not a["exists"]:
            rows.append([lab, "not run"] + ["—"] * 9)
            continue
        b = a.get("best") or {}
        v = b.get("val") or {}
        best_row = next((r for r in a.get("evals") or [] if int(r.get("step", -1)) == b.get("step")), {})
        dur = f"{int(a['seconds'] // 3600)} h {int(a['seconds'] % 3600 // 60)} min" if a.get("seconds") else "—"
        rows.append([lab, str(a["steps"]), dur, fmt(a.get("loss_last20"), 4), str(b.get("step", "—")), fmt(v.get("nll_base_t1"), 5), fmt(v.get(own), 5),
                     fmt(v.get(own.replace("nll", "loop_gain")), 5), fmt(best_row.get("mean_abs_rgate"), 4) + " / " + fmt(best_row.get("max_abs_rgate"), 4),
                     fmt(best_row.get("mean_lora_b_rms"), 5), f"{b.get('num_tensors', '—')} / {b.get('num_parameters', 0):,}" if b else "—"])
    lines.append(md_table(["adapter", "steps done", "wall time", "train loss (last 20)", "selected step", "val nll T=1 (stock)", "val nll at own depth",
                           "loop gain at own depth", "damp gate mean |g| / max |g| (selected step)", "LoRA B rms (selected step)", "tensors / params in the served file"],
                          rows, ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]))
    for tag, lab, depth, _pair in GLM_ARMS:
        a = arm_summary(runs / GLM_ADAPTER[tag])
        if not a["exists"] or not a.get("evals"):
            continue
        best_step = (a.get("best") or {}).get("step")
        erows = []
        for r in a["evals"]:
            st = int(r["step"])
            mark = "**" if st == best_step else ""
            erows.append([f"{mark}{st}{mark}", fmt(r.get("nll_base_t1"), 5), fmt(r.get(f"nll_t{depth}"), 5), fmt(r.get(f"loop_gain_t{depth}"), 5),
                          fmt(r.get(f"nll_t{depth + 1}"), 5), fmt(r.get("mean_abs_rgate"), 4), fmt(r.get("max_abs_rgate"), 4), fmt(r.get("mean_rgate"), 4),
                          fmt(r.get("mean_lora_b_rms"), 5), fmt(r.get("gnorm_lora"), 4)])
        lines.append("")
        lines.append(f"{lab} — evaluated steps (bold = selected `ckpt_best`; `g` is the damp-gate vector of the extra pass, 8,192 entries, zero at step 0; "
                     f"the T={depth + 1} column re-applies the same gate and LoRA for an untrained third pass):")
        lines.append("")
        lines.append(md_table(["step", "nll T=1 (stock)", f"nll T={depth}", f"loop gain T={depth}", f"nll T={depth + 1} (untrained depth)", "mean |g|", "max |g|", "mean g",
                               "LoRA B rms", "grad norm (LoRA)"], erows, ["---:"] * 10))
        bits = [f"checkpoints: {', '.join(a.get('ckpts') or []) or 'none yet'}"]
        if a.get("nonfinite_steps"):
            bits.append(f"NON-FINITE losses at steps {a['nonfinite_steps'][:5]}")
        if a.get("launch"):
            bits.append(f"launch record: {a['launch'].splitlines()[0].lstrip('# ')}")
        lines.append("")
        lines.append(f"* **{lab}** — " + "; ".join(bits))
    return lines


def glm_section(summaries: Dict[Tuple[str, str], dict], glm: Dict[Tuple[str, str], dict], second: Dict[Tuple[str, str], dict],
                glm_second: Dict[Tuple[str, str], dict], all_rows: Sequence[Tuple[str, str, str]], logs: Path, runs: Path, parity: Path,
                glm_problems: List[str]) -> str:
    """RESULTS.md section: the GLM-5.4-style arm beside stock and the 2x open-channel arm of the same depth, with its training run and parity probe."""
    lines: List[str] = []
    lines.append("A **separately trained adapter of a different recurrence**, modelled on GLM-5.4's \"Loop Transformer\" as publicly described (Z.ai has published "
                 "no technical report; the public descriptions agree that the middle block of the network is run twice with shared weights, that each recurrent "
                 "pass's residual update is scaled by a learned \"damp gate\", and that the shared block was trained further for the recurrence). Here the core "
                 "L12..27 runs T=2 times as plain recurrence (pass 2 starts from pass 1's output; no workspace entry, no cross-pass mixers); the damp gate is one "
                 "zero-initialised gate vector per extra pass over the 4 × 2048 residual stream, s₂ = s₁ + g ⊙ (F(s₁) − s₁) (tensor `residual_gates.0`), so the "
                 "step-0 adapter is the stock model exactly as for the main arms; and the recipe's LoRA set (core extra-pass LoRA rank 16 including the MoE router, "
                 "coda LoRA rank 16 on 8 layers) is trained from step 1 as the frozen-base surrogate of GLM's continued training of the shared block. Trainer mode "
                 "`--loop-mode residual_refine` (vendored trainer, local patch), served by the plugin's `residual_refine` mode; the same data, 240 steps × 4 × 8,192 "
                 "tokens, learning rates, schedule, seed and budget guard as the main arms, and the same prompts, seeds, caps, sampling and graders at evaluation. "
                 "Two things differ from the 2x open-channel arm and cannot be separated here: the recurrence mechanism, and that the LoRA tensors are trained (the "
                 "open-channel arms keep them at zero), because a shared block run twice without any weight adaptation has only the 8,192 gate entries to learn with. "
                 "Simplifications of the reconstruction: one gate per pass instead of GLM's (reportedly) per-layer damping; pass 1 is the frozen stock block (GLM trains "
                 "the shared weights themselves); LoRA stands in for continued training; GLM's inference-side KV-cache / sparse-attention index reuse is not reproduced. "
                 "Protocol §1, §3, §7.\n")
    rows = []
    for tag, lab, depth, pair in GLM_ARMS:
        specs = sorted({(str(s.get("mode")), str(s.get("passes")), str(s.get("ckpt"))) for (su, a), s in glm.items() if a == tag})
        n_sum = sum(1 for (su, a) in glm if a == tag)
        if len(specs) > 1:
            glm_problems.append(f"arm `{tag}` mixes several adapters / topologies across its summaries: " + "; ".join("/".join(sp) for sp in specs))
        ck = "—" if not specs else ("**MIXED**" if len(specs) > 1 else f"`{specs[0][2]}`")
        side = glm_sidecar(runs, tag)
        cfg = (side or {}).get("loop_config") or {}
        side_txt = "—" if side is None else (f"mode `{cfg.get('mode')}`, mixer layers {cfg.get('mixer_layers')}, T_max {side.get('T_max')}, LoRA rank {cfg.get('lora_rank')} "
                                             f"(router {cfg.get('router_lora_rank')}), coda LoRA rank {cfg.get('coda_lora_rank')} on {cfg.get('coda_lora_layers')} layers, "
                                             f"step {side.get('step')}, SHA-256 `{str(side.get('sha256', ''))[:16]}…`")
        modes = engine_modes(logs, tag)
        omegas = engine_cd_omegas(logs, tag)
        rows.append([f"`{tag}`", lab, str(depth), f"`{pair}`", ck, side_txt, "; ".join(f"{k}: {','.join(v)}" for k, v in modes.items()) or "—",
                     "; ".join(f"{k}: {','.join(v)}" for k, v in omegas.items()) or "—", str(n_sum)])
    lines.append(md_table(["arm", "label", "passes", "main arm of the same depth", "adapter checkpoint", "served checkpoint's sidecar",
                           "mode in the plugin's load lines (step log)", "cd_omega in the load lines", "summaries found"],
                          rows, ["---", "---", "---:", "---", "---", "---", "---", "---", "---:"]))

    def cell(s: Optional[dict], suite: str) -> str:
        v = score_of(s)
        if v is None:
            return "—"
        flag = ("" if s.get("_complete", True) else " ⚠") + (" (regex)" if (suite in LLM_READ_SUITES and s.get("_llm") is None) else "")
        return f"{v:.1f}{flag}"

    def delta(a: Optional[dict], b: Optional[dict]) -> str:
        va, vb = score_of(a), score_of(b)
        return "—" if va is None or vb is None else f"{vb - va:+.1f}"

    stock_lab = dict(ARMS)["stock"]
    head = ["benchmark", stock_lab]
    for tag, lab, _depth, pair in GLM_ARMS:
        head += [dict(ARMS)[pair], lab, f"Δ {lab} − stock", f"Δ {lab} − {dict(ARMS)[pair]}"]
    rows = []
    for suite, label, _note in all_rows:
        st = summaries.get((suite, "stock"))
        cells = [label, cell(st, suite)]
        for tag, _lab, _depth, pair in GLM_ARMS:
            a, b = summaries.get((suite, pair)), glm.get((suite, tag))
            cells += [cell(a, suite), cell(b, suite), delta(st, b), delta(a, b)]
        rows.append(cells)
    lines.append("\nAccuracy / score (%), pinned grader where one is involved; flags as in the full-protocol table:\n")
    lines.append(md_table(head, rows, ["---"] + ["---:"] * (len(head) - 1)))
    rows = []
    for suite, label, _note in all_rows:
        cells = [label]
        for s in [summaries.get((suite, "stock"))] + [x for tag, _lab, _depth, pair in GLM_ARMS for x in (summaries.get((suite, pair)), glm.get((suite, tag)))]:
            cells.append(len_cell(s, suite))
        rows.append(cells)
    head2 = ["benchmark", stock_lab] + [x for _tag, lab, _depth, pair in GLM_ARMS for x in (dict(ARMS)[pair], lab)]
    lines.append("\nMean new tokens per item / answers cut by the length cap (AutomationBench: tasks aborted):\n")
    lines.append(md_table(head2, rows, ["---"] + ["---:"] * (len(head2) - 1)))
    rows = []
    hb_arms = [("stock", stock_lab)] + [(pair, dict(ARMS)[pair]) for _t, _l, _d, pair in GLM_ARMS] + [(tag, lab) for tag, lab, _d, _p in GLM_ARMS]
    for arm, lab in hb_arms:
        src1 = glm if arm in GLM_ADAPTER else summaries
        src2 = glm_second if arm in GLM_ADAPTER else second
        a, b = src1.get(("healthbench_professional", arm)), src2.get(("healthbench_professional", arm))
        rows.append([lab, fmt(score_of(a)), fmt(score_of(b)), delta(a, b)])
    lines.append("\nHealthBench Professional (%) under both graders:\n")
    lines.append(md_table(["arm", f"{JUDGE_SHORT} (primary)", SG["short"], "Δ second − primary"], rows, ["---"] + ["---:"] * 3))
    rows = []
    for suite in LLM_READ_SUITES:
        for tag, lab, _depth, _pair in GLM_ARMS:
            s = glm.get((suite, tag))
            if not s:
                continue
            k1 = s.get("_llm")
            k2 = glm_second.get((suite, tag))
            rows.append([suite, lab, fmt((k1 or {}).get("llm_acc_pct")), fmt((k2 or {}).get("llm_acc_pct")), fmt(s.get("acc_pct_regex")),
                         "—" if not k1 else f"{k1.get('agreement')}/{k1.get('n')}"])
    if rows:
        lines.append("\nFinal-answer extraction for the GLM-style arm (accuracy %, both readers and the regex scorer):\n")
        lines.append(md_table(["suite", "arm", f"{JUDGE_SHORT} acc", f"{SG['short']} acc", "regex acc", "primary vs regex"], rows, ["---", "---"] + ["---:"] * 4))
    lines.append("\n### GLM-style adapter: training\n")
    lines.extend(glm_training_lines(runs))
    for tag, _lab, _depth, _pair in GLM_ARMS:
        pp = parity / f"summary_{tag}.json"
        x = read_json(pp) if pp.is_file() else None
        if x:
            ck = Path(str(x.get("ckpt", "")))
            lines.append(f"\nTrainer / serving parity for `{ck.parent.name}/{ck.name}` (SHA-256 `{str(x.get('ckpt_sha256', ''))[:16]}…`, "
                         f"{(x.get('trainer_summary') or {}).get('tokens', 0):,} supervised tokens; the probe of the like-for-like section):\n")
            lines.append(x["markdown"])
        else:
            lines.append(f"\n(Parity probe summary for `{tag}` not available at render time.)")
    if glm_problems:
        lines.append("\n### GLM-style arm completeness and protocol checks\n")
        lines.extend(f"* {p}" for p in glm_problems)
    return "\n".join(lines)


# ----------------------------------------------------------------------------- Rapid-MLX ablation
def engine_ablation_lines(logs: Path, bench: Path, tag: str) -> Dict[str, List[str]]:
    """step -> the ablation evidence an arm's engine logs carry: the plugin's `[qwen4_ablation]` lines (logged from the engine
    processes) and bench/common.py's readback line, from the step logs (`bench_<step>_<tag>*.log`) and the AutomationBench serve log."""
    out: Dict[str, List[str]] = {}
    files = [(p.name[len("bench_"):].split(f"_{tag}", 1)[0], p) for p in sorted(logs.glob("bench_*.log")) if f"_{tag}" in p.name]
    serve = bench / tag / "automationbench" / f"serve_{tag}.log"
    if serve.is_file():
        files.append(("ab (serve log)", serve))
    for step, p in files:
        txt = p.read_text(errors="replace")
        vals = set()
        if "qwen4_ablation] PLE n-gram contribution ablated" in txt:
            vals.add("PLE knocked out (plugin)")
        for m in re.finditer(r"qwen4_ablation\] QSA indexer budget (\d+) tokens in effect", txt):
            vals.add(f"QSA budget {m.group(1)} (plugin)")
        for m in re.finditer(r"\[bench\] ablation: QSA indexer budget (\d+) tokens = \d+ blocks; (covers|DOES NOT cover) the engine's max_model_len (\d+)", txt):
            vals.add(f"budget {m.group(1)} {'covers' if m.group(2) == 'covers' else 'DOES NOT cover'} max_model_len {m.group(3)}")
        if vals:
            out[step] = sorted(vals)
    return out


def check_ablation_summaries(summaries: Dict[Tuple[str, str], dict], ab: Dict[Tuple[str, str], dict]) -> List[str]:
    """Protocol checks: each ablation arm's summaries record exactly its own switch (and the arm's budget value for the QSA arm), stock
    mode at one pass, LoopCD off; the main arms' summaries record no switch."""
    problems: List[str] = []
    for tag, _lab, key, val, _desc in ABLATION_ARMS:
        for (suite, arm), s in sorted(ab.items()):
            if arm != tag:
                continue
            ple, budget = s.get("ple", "on"), s.get("qsa_budget")
            if key == "ple":
                if ple != "off":
                    problems.append(f"`{suite}` / `{arm}`: summary records ple={ple!r}, the arm knocks the PLE out")
                if budget:
                    problems.append(f"`{suite}` / `{arm}`: summary records qsa_budget={budget} (this arm changes only the PLE)")
            else:
                if ple != "on":
                    problems.append(f"`{suite}` / `{arm}`: summary records ple={ple!r} (this arm changes only the QSA budget)")
                if not budget:
                    problems.append(f"`{suite}` / `{arm}`: summary records no qsa_budget")
                elif int(budget) != int(val):
                    problems.append(f"`{suite}` / `{arm}`: qsa_budget {budget} != the arm's {val}")
            if float(s.get("cd_omega") or 0.0) != 0.0:
                problems.append(f"`{suite}` / `{arm}`: summary records cd_omega={s.get('cd_omega')} (the ablation arms run with LoopCD off)")
            if (str(s.get("mode")), str(s.get("passes"))) != ("stock", "1"):
                problems.append(f"`{suite}` / `{arm}`: scored as mode={s.get('mode')}, passes={s.get('passes')}; the ablation arms are the stock model")
    for (suite, arm), s in sorted(summaries.items()):
        if s.get("ple", "on") != "on" or s.get("qsa_budget"):
            problems.append(f"`{suite}` / `{arm}`: a main arm's summary records an ablation switch (ple={s.get('ple')}, qsa_budget={s.get('qsa_budget')})")
    return problems


def decode_profile_section(bench: Path, spec: Sequence[Tuple[str, str]] = PROFILE_ROWS, launcher: str = "scripts/study/ablation_arm.sh profile") -> Tuple[str, List[str]]:
    """RESULTS.md sub-section: bench/decode_profile.py's rows (batch-1 decode speed, memory, kernel-time share by component)."""
    d = bench / "decode_profile"
    found: Dict[str, dict] = {}
    for tag, _lab in spec:
        p = d / f"decode_profile_{tag}.json"
        if p.is_file():
            r = read_json(p)
            if r is not None:
                found[tag] = r
    if not found:
        return f"Not run yet: no `decode_profile_*.json` of these rows under `{d}` (`{launcher}`).", []
    problems: List[str] = []
    lines: List[str] = []
    r0 = next(iter(found.values()))
    host, eng = r0.get("host") or {}, r0.get("engine") or {}
    ple_disk = (r0.get("ple_table_on_disk") or {})
    lines.append(f"Measured by `bench/decode_profile.py` on {host.get('gpu', '?')} (driver {host.get('driver', '?')}), vLLM `{eng.get('vllm_version', '?')}`, "
                 f"torch `{eng.get('torch_version', '?')}`, with the study's engine settings (bench/common.py: max_model_len {eng.get('max_model_len')}, CUDA graphs "
                 "for decode, FP8 indexer KV, PLE table on host / disk): batch size 1, greedy, `ignore_eos`, decode ms/token = (wall(prefill + D) − wall(prefill + 1)) / D "
                 "over paired runs, median of the repeats. The post's numbers (48 vs 160 tok/s, 31 GB vs 20 GB) come from Apple silicon through MLX, so only the "
                 f"structure of the breakdown is comparable, not the absolute values. The checkpoint's PLE / n-gram tensors are {ple_disk.get('ple_gib', '?')} GiB on "
                 f"disk ({ple_disk.get('ple_tensors', '?')} tensors, {', '.join(f'{k} {v} GiB' for k, v in (ple_disk.get('ple_dtypes_gib') or {}).items())}) of a "
                 f"{ple_disk.get('checkpoint_gib', '?')} GiB checkpoint.\n")
    rows = []
    for tag, lab in spec:
        r = found.get(tag)
        if not r:
            continue
        for t in r.get("timing") or []:
            ms = t["decode_ms_per_token"]
            rows.append([lab, f"{t['prompt_tokens']:,}", f"{ms['median']:.2f}", f"{ms['min']:.2f}–{ms['max']:.2f}", f"{t['decode_tok_per_s']:.1f}",
                         f"{t['prefill_plus_first_token_s']['median']:.2f}", str(t["repeats"])])
    ds = sorted({t.get("decode_tokens") for r in found.values() for t in (r.get("timing") or [])} - {None})
    lines.append(f"Decode speed at batch 1 (D = {', '.join(str(d) for d in ds) or '?'} generated tokens per run):\n")
    lines.append(md_table(["row", "prompt tokens", "decode ms/token (median)", "min–max", "tok/s", "prefill + first token (s)", "repeats"], rows, ["---"] + ["---:"] * 6))
    rows = []
    for tag, lab in spec:
        r = found.get(tag)
        if not r:
            continue
        m = r.get("memory") or {}
        comp = m.get("model_tensors_by_component") or {}
        ple = comp.get("ple_ngram") or {}
        hc = comp.get("hyper_connections") or {}
        rows.append([lab, f"{m.get('model_tensors_cuda_gib', '—')}", f"{m.get('model_tensors_host_gib', '—')}", f"{ple.get('cuda_gib', 0)} / {ple.get('host_gib', 0)}",
                     f"{hc.get('cuda_gib', '—')}", f"{m.get('allocated_gib', '—')}", f"{m.get('total_gib', '—')}", f"{(r.get('engine') or {}).get('build_s', '—')}"])
    lines.append("\nMemory (GiB) after the engine start (`allocated` includes the KV cache vLLM pre-allocates to its 0.90 utilisation target):\n")
    lines.append(md_table(["row", "model tensors on GPU", "model tensors on host", "PLE / n-gram tensors GPU / host", "Hyper-Connection tensors (GPU)",
                           "allocated after start", "GPU total", "engine build (s)"], rows, ["---"] + ["---:"] * 7))
    labs = [(tag, lab) for tag, lab in spec if tag in found]
    rows = []
    for cat, clab in PROFILE_CATEGORIES:
        cells = [clab]
        for tag, _lab in labs:
            pct = ((found[tag].get("profile") or {}).get("by_category_pct") or {}).get(cat)
            cells.append("—" if pct is None else f"{pct:.1f}")
        rows.append(cells)
    for key, klab, fmtf in (("kernel_ms_per_generated_token", "GPU kernel time per generated token (ms)", lambda v: f"{v:.2f}"),
                            ("gpu_busy_fraction_of_wall", "summed kernel time ÷ wall time (above 100 % when kernels overlap on several streams)", lambda v: f"{100 * v:.0f} %"),
                            ("kernel_launches", "kernel launches in the profiled run", lambda v: f"{v:,}"),
                            ("generated_tokens", "tokens generated in the profiled run", lambda v: f"{v}")):
        cells = [klab]
        for tag, _lab in labs:
            v = (found[tag].get("profile") or {}).get(key)
            cells.append("—" if v is None else fmtf(v))
        rows.append(cells)
    lines.append("\nShare of GPU kernel time by component (%, torch-profiler CUDA kernel durations of a decode run, attributed by kernel name; "
                 "`bench/decode_profile.py` KERNEL_CATEGORIES, every kernel's summed time is kept in the JSON):\n")
    lines.append(md_table(["component"] + [lab for _t, lab in labs], rows, ["---"] + ["---:"] * len(labs)))
    notes = []
    for tag, lab in labs:
        prof = found[tag].get("profile") or {}
        if prof.get("error"):
            problems.append(f"decode profile `{tag}`: {prof['error']}")
        other = (prof.get("by_category_pct") or {}).get("other", 0.0)
        if other and other > 10.0:
            problems.append(f"decode profile `{tag}`: {other:.1f} % of kernel time unattributed (`other`); the largest: "
                            + "; ".join(f"`{k['name'][:60]}` {k['pct']}%" for k in (prof.get("other_top") or [])[:3]))
        if prof.get("other_top"):
            notes.append(f"`{tag}`: " + "; ".join(f"`{k['name'][:50]}` {k['pct']}%" for k in prof["other_top"][:3]))
    if notes:
        lines.append("\nLargest unattributed kernels per row: " + " · ".join(notes) + "\n")
    missing = [lab for tag, lab in spec if tag not in found]
    if missing:
        lines.append(f"\nRows not profiled (yet): {', '.join(missing)}.\n")
    return "\n".join(lines), problems


def ablation_section(summaries: Dict[Tuple[str, str], dict], ab: Dict[Tuple[str, str], dict], second: Dict[Tuple[str, str], dict],
                     ab_second: Dict[Tuple[str, str], dict], all_rows: Sequence[Tuple[str, str, str]], logs: Path, bench: Path,
                     ab_problems: List[str]) -> str:
    """RESULTS.md section: the two inference-time lesions of the stock model beside stock, and the decode profile."""
    lines: List[str] = []
    lines.append("The post this ablation answers (Rapid-MLX, 2026-12-04) attributes Qwen4-35B-A3B's local slowness relative to Qwen3.6-35B to three "
                 "architectural additions: 4-lane Hyper-Connections (\"240 tiny toll booths per token\", 31 % of its profile), the 20-billion-parameter PLE "
                 "n-gram table (\"+11 GB RAM\") and QSA sparse attention (indexer overhead). Two of the three can be switched off at inference without "
                 "retraining, so they are run as **lesions of the stock model** through the study's full protocol -- same prompts, seeds, caps, sampling and "
                 "graders as the main arms -- and compared with stock: `abl_nople` knocks the PLE table's contribution out (the layer still runs; its output is "
                 "replaced by its input), `abl_qsa8k` raises the QSA indexer budget from 2,048 to 8,192 tokens -- the largest this vLLM build's top-k kernels "
                 "support (k = 2,048 blocks of 4; a budget covering the 24,576–69,632-token contexts, the originally intended dense arm, is not possible "
                 "without new kernels) -- so attention is dense for sequences up to 8,192 tokens and four times less sparse beyond (the indexer still "
                 "runs). A lesion measures how much the trained network **depends** on a "
                 "component, not what a model trained without it would score. The Hyper-Connections cannot be removed from a trained network, so their cost "
                 "is measured instead (below), together with the decode cost of the loop arms (T=2, T=3, the GLM-style arm) and of stock with its own MTP head "
                 "as a draft. Everything here is PyTorch (vLLM CUDA kernels on this instance's GPUs; no MLX is used anywhere in the study): "
                 "the post's MLX numbers are the claim under examination, not a measurement reproduced here. Protocol §1, §4, §7.\n")
    rows = []
    for tag, lab, key, val, desc in ABLATION_ARMS:
        specs = sorted({(str(s.get("mode")), str(s.get("passes")), str(s.get("ckpt"))) for (su, a), s in ab.items() if a == tag})
        n_sum = sum(1 for (su, a) in ab if a == tag)
        ples = sorted({str(s.get("ple", "on")) for (su, a), s in ab.items() if a == tag})
        budgets = sorted({f"{s.get('qsa_budget')} (ctx {s.get('max_model_len')})" for (su, a), s in ab.items() if a == tag and s.get("qsa_budget")})
        eng = engine_ablation_lines(logs, bench, tag)
        if len(specs) > 1:
            ab_problems.append(f"arm `{tag}` mixes several topologies across its summaries: " + "; ".join("/".join(sp) for sp in specs))
        rows.append([f"`{tag}`", lab, f"`{key}={val}`", desc, "/".join(ples) or "—", "; ".join(budgets) or "—",
                     "; ".join(f"{k}: {', '.join(v)}" for k, v in eng.items()) or "—", str(n_sum)])
    lines.append(md_table(["arm", "label", "arm option", "what it ablates", "ple recorded", "qsa_budget recorded (engine context)",
                           "engine evidence (plugin / readback lines in the step logs)", "summaries found"], rows, ["---"] * 7 + ["---:"]))
    lines.append("\nThe QSA arm's budget is 8,192 tokens in every engine: this vLLM build's top-k kernels support k = 512, 1,024 or 2,048 blocks of 4 tokens "
                 "only (budgets 2,048 / 4,096 / 8,192), so a budget covering the 24,576–69,632-token contexts is not possible without new kernels; 2,048 is "
                 "the checkpoint's own.\n")

    def cell(s: Optional[dict], suite: str) -> str:
        v = score_of(s)
        if v is None:
            return "—"
        flag = ("" if s.get("_complete", True) else " ⚠") + (" (regex)" if (suite in LLM_READ_SUITES and s.get("_llm") is None) else "")
        return f"{v:.1f}{flag}"

    def delta(a: Optional[dict], b: Optional[dict]) -> str:
        va, vb = score_of(a), score_of(b)
        return "—" if va is None or vb is None else f"{vb - va:+.1f}"

    head = ["benchmark", "stock (1x)"]
    for tag, lab, *_ in ABLATION_ARMS:
        head += [lab, "Δ vs stock"]
    rows = []
    for suite, label, _note in all_rows:
        st = summaries.get((suite, "stock"))
        cells = [label, cell(st, suite)]
        for tag, *_ in ABLATION_ARMS:
            b = ab.get((suite, tag))
            cells += [cell(b, suite), delta(st, b)]
        rows.append(cells)
    lines.append("Accuracy / score (%), pinned grader where one is involved; flags as in the full-protocol table:\n")
    lines.append(md_table(head, rows, ["---"] + ["---:"] * (len(head) - 1)))
    rows = []
    for suite, label, _note in all_rows:
        cells = [label]
        for s in [summaries.get((suite, "stock"))] + [ab.get((suite, tag)) for tag, *_ in ABLATION_ARMS]:
            cells.append(len_cell(s, suite))
        rows.append(cells)
    lines.append("\nMean new tokens per item / answers cut by the length cap (AutomationBench: tasks aborted):\n")
    lines.append(md_table(["benchmark", "stock (1x)"] + [lab for _t, lab, *_ in ABLATION_ARMS], rows, ["---"] + ["---:"] * (1 + len(ABLATION_ARMS))))
    rows = []
    st, st2 = summaries.get(("healthbench_professional", "stock")), second.get(("healthbench_professional", "stock"))
    for tag, lab, *_ in ABLATION_ARMS:
        b, b2 = ab.get(("healthbench_professional", tag)), ab_second.get(("healthbench_professional", tag))
        rows.append([lab, fmt(score_of(st)), fmt(score_of(b)), delta(st, b), fmt(score_of(st2)), fmt(score_of(b2)), delta(st2, b2)])
    lines.append("\nHealthBench Professional (%) under both graders, stock → lesion:\n")
    lines.append(md_table(["lesion", f"{JUDGE_SHORT}: stock", f"{JUDGE_SHORT}: lesion", "Δ", f"{SG['short']}: stock", f"{SG['short']}: lesion", "Δ"], rows, ["---"] + ["---:"] * 6))
    rows = []
    for suite in LLM_READ_SUITES:
        for tag, lab, *_ in ABLATION_ARMS:
            s = ab.get((suite, tag))
            if not s:
                continue
            k1 = s.get("_llm")
            k2 = ab_second.get((suite, tag))
            rows.append([suite, lab, fmt((k1 or {}).get("llm_acc_pct")), fmt((k2 or {}).get("llm_acc_pct")), fmt(s.get("acc_pct_regex", s.get("acc_pct") if k1 is None else None)),
                         "—" if not k1 else f"{k1.get('agreement')}/{k1.get('n')}"])
    if rows:
        lines.append("\nFinal-answer extraction for the lesion arms (accuracy %, both readers and the regex scorer):\n")
        lines.append(md_table(["suite", "arm", f"{JUDGE_SHORT} acc", f"{SG['short']} acc", "regex acc", "primary vs regex"], rows, ["---", "---"] + ["---:"] * 4))
    lines.append("\n### Decode cost and kernel-time breakdown at batch 1\n")
    prof_text, prof_problems = decode_profile_section(bench)
    ab_problems.extend(prof_problems)
    lines.append(prof_text)
    smoke = bench / "_smoke_ablation" / "ablation_smoke.json"
    if smoke.is_file():
        sm = read_json(smoke) or {}
        checks = sm.get("checks") or []
        lines.append(f"\nSwitch verification before the runs (`bench/ablation_smoke.py`, {sm.get('started_utc', '?')}, context {sm.get('max_model_len')}): "
                     + "; ".join(f"{'OK' if c.get('ok') else 'FAIL'} — {c.get('check')}" for c in checks) + (" — passed." if sm.get("passed") else " — **FAILED**.") + "\n")
        if not sm.get("passed"):
            ab_problems.append("the ablation smoke did not pass (see `_smoke_ablation/ablation_smoke.json`)")
    if ab_problems:
        lines.append("\n### Ablation completeness and protocol checks\n")
        lines.extend(f"* {p}" for p in ab_problems)
    return "\n".join(lines)


# ----------------------------------------------------------------------------- FP8 serving pass
def engine_base_lines(logs: Path, bench: Path, tag: str) -> Dict[str, List[str]]:
    """step -> the base evidence an FP8 arm's logs carry: bench/common.py's in-process check (`[bench] base fp8 verified: engine model
    <path>; quantization=fp8`) in the step logs (`bench_<step>_<tag>*.log`) and vLLM's engine-init line in the AutomationBench serve log."""
    out: Dict[str, List[str]] = {}
    files = [(p.name[len("bench_"):].split(f"_{tag}", 1)[0], p) for p in sorted(logs.glob("bench_*.log")) if f"_{tag}" in p.name]
    serve = bench / tag / "automationbench" / f"serve_{tag}.log"
    if serve.is_file():
        files.append(("ab (serve log)", serve))
    for step, p in files:
        txt = p.read_text(errors="replace")
        vals = set()
        for m in re.finditer(r"\[bench\] base (\w+) verified: engine model (\S+); quantization=(\w+)", txt):
            vals.add(f"base {m.group(1)} verified: quantization={m.group(3)}, " + ("FP8 snapshot" if FP8_SNAPSHOT in m.group(2) else f"OTHER PATH {m.group(2)}"))
        if step == "ab (serve log)":
            if "quantization=fp8" in txt:
                vals.add("server quantization=fp8")
            if FP8_SNAPSHOT in txt:
                vals.add("server model = FP8 snapshot")
        if vals:
            out[step] = sorted(vals)
    return out


def _opt(v) -> str:
    return "" if v in (None, "", "none", "None") else str(v)


def check_fp8_summaries(fp8: Dict[Tuple[str, str], dict], bf16: Dict[Tuple[str, str], dict]) -> List[str]:
    """Protocol checks: every FP8 summary records base fp8 and the FP8 snapshot, and the same adapter / topology / switches / caps as
    its BF16 arm's summary of the same suite; no BF16 summary records another base."""
    problems: List[str] = []
    partner = {tag: b for tag, _lab, b in FP8_ARMS}
    for (suite, arm), s in sorted(fp8.items()):
        if s.get("base") != "fp8":
            problems.append(f"`{suite}` / `{arm}`: summary records base={s.get('base')!r}; the arm is served from the FP8 checkpoint")
        md = str(s.get("model_dir") or s.get("model") or "")
        if FP8_SNAPSHOT not in md:
            problems.append(f"`{suite}` / `{arm}`: summary records model `{md or '—'}`, not the FP8 snapshot `{FP8_SNAPSHOT[:8]}…`")
        b = bf16.get((suite, partner.get(arm, "")))
        if b is None:
            problems.append(f"`{suite}` / `{arm}`: no BF16 counterpart summary (`{partner.get(arm)}`) to pair with")
            continue
        for key in ("mode", "passes", "ckpt", "ple", "qsa_budget", "cd_ref", "max_tokens", "n"):
            if _opt(s.get(key, "on" if key == "ple" else None)) != _opt(b.get(key, "on" if key == "ple" else None)):
                problems.append(f"`{suite}` / `{arm}`: {key}={s.get(key)!r} differs from its BF16 arm's {b.get(key)!r}")
        if float(s.get("cd_omega") or 0.0) != float(b.get("cd_omega") or 0.0):
            problems.append(f"`{suite}` / `{arm}`: cd_omega={s.get('cd_omega')} differs from its BF16 arm's {b.get('cd_omega')}")
    for (suite, arm), s in sorted(bf16.items()):
        if s.get("base", "bf16") != "bf16":
            problems.append(f"`{suite}` / `{arm}`: a BF16 arm's summary records base={s.get('base')!r}")
    return problems


def fp8_parity_rows(parity: Path) -> Tuple[List[List[str]], List[str]]:
    """One row per adapter: the trainer's BF16 NLL beside vLLM's NLL on the BF16 and on the FP8 checkpoint, for the stock engine and
    the adapter at its depth (summary_<adapter>.json and summary_<adapter>_fp8.json of bench/parity_summary.py)."""
    def f5(v) -> str:
        return "—" if v is None else f"{float(v):.5f}"

    def dd(a: Optional[dict], b: Optional[dict], key: str = "vllm_nll") -> str:
        va, vb = (a or {}).get(key), (b or {}).get(key)
        return "—" if va is None or vb is None else f"{float(vb) - float(va):+.5f}"

    def pick(x: Optional[dict], stock: bool) -> dict:
        rows = [r for r in ((x or {}).get("rows") or []) if (str(r.get("mode")) == "stock") == stock]
        return rows[0] if rows else {}

    rows, missing = [], []
    for adapter, alab in FP8_PARITY_ADAPTERS:
        pb, pf = parity / f"summary_{adapter}.json", parity / f"summary_{adapter}_fp8.json"
        xb, xf = (read_json(pb) if pb.is_file() else None), (read_json(pf) if pf.is_file() else None)
        if not xf:
            missing.append(alab)
            continue
        sb, ab_, sf, af = pick(xb, True), pick(xb, False), pick(xf, True), pick(xf, False)
        rows.append([alab, str(af.get("depth", ab_.get("depth", "—"))), f"{af.get('tokens', '—'):,}" if isinstance(af.get("tokens"), int) else "—",
                     f5(af.get("trainer_live_nll", ab_.get("trainer_live_nll"))), f5(sb.get("vllm_nll")), f5(sf.get("vllm_nll")), dd(sb, sf),
                     f5(ab_.get("vllm_nll")), f5(af.get("vllm_nll")), dd(ab_, af), dd(ab_, sb), dd(af, sf),
                     f5(ab_.get("per_item_max_abs_diff")), f5(af.get("per_item_max_abs_diff"))])
    return rows, missing


def fp8_section(bf16: Dict[Tuple[str, str], dict], fp8: Dict[Tuple[str, str], dict], second: Dict[Tuple[str, str], dict],
                fp8_second: Dict[Tuple[str, str], dict], all_rows: Sequence[Tuple[str, str, str]], logs: Path, bench: Path, parity: Path,
                fp8_problems: List[str]) -> str:
    """RESULTS.md section: every arm served from the official FP8 checkpoint beside its BF16 run."""
    lines: List[str] = []
    lines.append("Author's instruction of 2026-12-05 (≈ 21:40 UTC): \"Can you run everything in fp8 to compare the results\" -- \"You don't have to train it "
                 "can you just load the trained ones with fp8?\". Every arm of this report is served a second time from the official FP8 checkpoint "
                 f"`Qwen/Qwen4-35B-A3B-FP8` (snapshot `{FP8_SNAPSHOT[:8]}…`: FP8 block-quantized weights in 128 × 128 blocks with dynamic FP8 activations and "
                 "the PLE n-gram table stored in FP8; the embeddings, `lm_head`, the Hyper-Connection mixers, the GatedDeltaNet projections, the shared experts, "
                 "the routers and the QSA projections stay unquantized) with the **same adapters, prompts, seeds, caps, sampling, engine settings and graders** -- "
                 "nothing is retrained. The base is the arm option `base=fp8` (tags `<arm>_fp8`), recorded in every summary as `base` / `model_dir` and verified "
                 "in process (`bench/common.py check_base`: vLLM must have resolved quantization `fp8` from the checkpoint's config and serve that path) and in "
                 "the AutomationBench serve log (vLLM's engine-init `quantization=fp8`); the PLE table is host-offloaded for both bases. Two readings: the "
                 "**stock pair** is the quantization's own effect under this protocol; an **adapter pair** is the same adapter under a train/serve mismatch -- "
                 "every adapter was trained against the BF16 base's activations -- which the parity table below quantifies before the benchmarks. "
                 "Each FP8 arm is one generation run per benchmark like every other arm, and AutomationBench's "
                 "sampling is unpaired. Protocol §1 (FP8 serving pass), §7, §8.\n")
    rows = []
    for tag, lab, partner in FP8_ARMS:
        specs = sorted({(str(s.get("mode")), str(s.get("passes")), Path(str(s.get("ckpt"))).name) for (su, a), s in fp8.items() if a == tag})
        opts = sorted({f"cd_omega={float(s.get('cd_omega') or 0):g}, ple={s.get('ple', 'on')}, qsa_budget={_opt(s.get('qsa_budget')) or '—'}" for (su, a), s in fp8.items() if a == tag})
        bases = sorted({f"{s.get('base')} / " + ("FP8 snapshot" if FP8_SNAPSHOT in str(s.get("model_dir") or s.get("model") or "") else "OTHER") for (su, a), s in fp8.items() if a == tag})
        n_sum, n_b = sum(1 for (su, a) in fp8 if a == tag), sum(1 for (su, a) in bf16 if a == partner)
        eng = engine_base_lines(logs, bench, tag)
        if len(specs) > 1:
            fp8_problems.append(f"arm `{tag}` mixes several topologies across its summaries: " + "; ".join("/".join(sp) for sp in specs))
        rows.append([f"`{tag}`", lab, f"`{partner}`", "; ".join("/".join(sp) for sp in specs) or "—", "; ".join(opts) or "—", "; ".join(bases) or "—",
                     "; ".join(f"{k}: {', '.join(v)}" for k, v in eng.items()) or "—", f"{n_sum} / {n_b}"])
    lines.append(md_table(["FP8 arm", "label", "BF16 arm", "mode / passes / adapter recorded", "switches recorded", "base / model recorded",
                           "engine evidence (in-process check, serve log)", "summaries FP8 / BF16"], rows, ["---"] * 7 + ["---:"]))

    def cell(s: Optional[dict], suite: str) -> str:
        v = score_of(s)
        if v is None:
            return "—"
        flag = ("" if s.get("_complete", True) else " ⚠") + (" (regex)" if (suite in LLM_READ_SUITES and s.get("_llm") is None) else "")
        return f"{v:.1f}{flag}"

    def delta(a: Optional[dict], b: Optional[dict]) -> str:
        va, vb = score_of(a), score_of(b)
        return "—" if va is None or vb is None else f"{vb - va:+.1f}"

    def pair_table(group: Sequence[Tuple[str, str, str]]) -> str:
        head = ["benchmark"]
        for _t, lab, _p in group:
            head += [f"{lab} BF16", f"{lab} FP8", "Δ FP8−BF16"]
        trows = []
        for suite, label, _note in all_rows:
            cells = [label]
            for tag, _lab, partner in group:
                b, f = bf16.get((suite, partner)), fp8.get((suite, tag))
                cells += [cell(b, suite), cell(f, suite), delta(b, f)]
            trows.append(cells)
        return md_table(head, trows, ["---"] + ["---:"] * (len(head) - 1))

    lines.append("\nAccuracy / score (%), pinned grader where one is involved, each arm on the BF16 snapshot and on the FP8 checkpoint; flags as in the full-protocol table.\n")
    lines.append("Main arms:\n")
    lines.append(pair_table(FP8_ARMS[:3]))
    lines.append("\nGLM-style and LoopCD arms:\n")
    lines.append(pair_table(FP8_ARMS[3:6]))
    lines.append("\nRapid-MLX lesions:\n")
    lines.append(pair_table(FP8_ARMS[6:]))
    means = []
    for tag, lab, partner in FP8_ARMS:
        ds = [score_of(fp8[(su, tag)]) - score_of(bf16[(su, partner)]) for su, _l, _n in all_rows
              if (su, tag) in fp8 and (su, partner) in bf16 and score_of(fp8[(su, tag)]) is not None and score_of(bf16[(su, partner)]) is not None]
        if ds:
            means.append(f"{lab}: {sum(ds) / len(ds):+.2f} over {len(ds)} benchmarks (range {min(ds):+.1f} … {max(ds):+.1f})")
    if means:
        lines.append("\nMean Δ FP8−BF16 per arm (percentage points, benchmarks with both runs): " + "; ".join(means) + ".\n")
    pairs = [("loop_t2", "loop_t2_fp8", "2x−stock"), ("loop_t3", "loop_t3_fp8", "3x−stock"), ("glm_t2", "glm_t2_fp8", "GLM−stock"),
             ("loopcd_t2", "loopcd_t2_fp8", "2x+CD−stock"), ("loopcd_t3", "loopcd_t3_fp8", "3x+CD−stock")]
    head = ["benchmark"]
    for _b, _f, lab in pairs:
        head += [f"Δ {lab} BF16", "FP8"]
    rows = []
    for suite, label, _note in all_rows:
        cells = [label]
        for b, f, _lab in pairs:
            cells += [delta(bf16.get((suite, "stock")), bf16.get((suite, b))), delta(fp8.get((suite, "stock_fp8")), fp8.get((suite, f)))]
        rows.append(cells)
    lines.append("\nThe question the pass answers for the adapters -- does each arm's gain over stock hold when both are served in FP8 (percentage points, each base's own stock as the reference):\n")
    lines.append(md_table(head, rows, ["---"] + ["---:"] * (len(head) - 1)))
    rows = []
    for suite, label, _note in all_rows:
        cells = [label]
        for tag, _lab, partner in FP8_ARMS[:3]:
            cells += [len_cell(bf16.get((suite, partner)), suite), len_cell(fp8.get((suite, tag)), suite)]
        rows.append(cells)
    lines.append("\nMean new tokens per item / answers cut by the length cap (AutomationBench: tasks aborted), main arms, BF16 and FP8:\n")
    lines.append(md_table(["benchmark", "stock BF16", "stock FP8", "2x BF16", "2x FP8", "3x BF16", "3x FP8"], rows, ["---"] + ["---:"] * 6))
    rows = []
    for tag, lab, partner in FP8_ARMS:
        b, f = bf16.get(("healthbench_professional", partner)), fp8.get(("healthbench_professional", tag))
        b2, f2 = second.get(("healthbench_professional", partner)), fp8_second.get(("healthbench_professional", tag))
        if b is None and f is None and b2 is None and f2 is None:
            continue
        rows.append([lab, fmt(score_of(b)), fmt(score_of(f)), delta(b, f), fmt(score_of(b2)), fmt(score_of(f2)), delta(b2, f2)])
    if rows:
        lines.append("\nHealthBench Professional (%) under both graders, BF16 → FP8:\n")
        lines.append(md_table(["arm", f"{JUDGE_SHORT}: BF16", f"{JUDGE_SHORT}: FP8", "Δ", f"{SG['short']}: BF16", f"{SG['short']}: FP8", "Δ"], rows, ["---"] + ["---:"] * 6))
    rows = []
    for suite in LLM_READ_SUITES:
        for tag, lab, _partner in FP8_ARMS:
            s = fp8.get((suite, tag))
            if not s:
                continue
            k1, k2 = s.get("_llm"), fp8_second.get((suite, tag))
            rows.append([suite, lab, fmt((k1 or {}).get("llm_acc_pct")), fmt((k2 or {}).get("llm_acc_pct")), fmt(s.get("acc_pct_regex", s.get("acc_pct") if k1 is None else None)),
                         "—" if not k1 else f"{k1.get('agreement')}/{k1.get('n')}"])
    if rows:
        lines.append("\nFinal-answer extraction for the FP8 arms (accuracy %, both readers and the regex scorer):\n")
        lines.append(md_table(["suite", "arm", f"{JUDGE_SHORT} acc", f"{SG['short']} acc", "regex acc", "primary vs regex"], rows, ["---", "---"] + ["---:"] * 4))
    lines.append("\n### Parity under FP8: the BF16-trained adapters on FP8 weights\n")
    prows, pmissing = fp8_parity_rows(parity)
    if prows:
        lines.append("Teacher-forced NLL (nats/token) of the trainer's 48 held-out `val` rows (`scripts/study/parity.sh BASE=fp8`: the trainer's own BF16 "
                     "figure, then vLLM on the BF16 snapshot and on the FP8 checkpoint, for the stock engine and for the adapter at its depth). The adapter's "
                     "FP8 column against the trainer column is the train/serve mismatch; the loop gain is stock minus adapter under each base (positive = the "
                     "adapter lowers the NLL); the last two columns are the largest per-item deviation from the trainer's figure.\n")
        lines.append(md_table(["adapter", "depth", "tokens", "trainer (BF16)", "stock vLLM BF16", "stock vLLM FP8", "Δ stock", "adapter vLLM BF16", "adapter vLLM FP8",
                               "Δ adapter", "loop gain BF16", "loop gain FP8", "max |Δ| item BF16", "max |Δ| item FP8"], prows, ["---"] + ["---:"] * 13))
    else:
        lines.append(f"Not run yet: no `summary_<adapter>_fp8.json` under `{parity}` (`scripts/study/fp8_arm.sh parity <adapter>`).")
    if pmissing and prows:
        lines.append(f"\nFP8 parity not run (yet) for: {', '.join(pmissing)}.")
    lines.append("\n### Decode cost at batch 1 on the FP8 checkpoint\n")
    d = bench / "decode_profile"
    rows, mrows = [], []
    for tag, lab in PROFILE_ROWS:
        pb, pf = d / f"decode_profile_{tag}.json", d / f"decode_profile_{tag}_fp8.json"
        rb, rf = (read_json(pb) if pb.is_file() else None), (read_json(pf) if pf.is_file() else None)
        if not rf:
            continue
        tb = {t.get("prompt_tokens"): t for t in ((rb or {}).get("timing") or [])}
        for tf in rf.get("timing") or []:
            b = tb.get(tf.get("prompt_tokens")) or {}
            mb, mf = (b.get("decode_ms_per_token") or {}).get("median"), (tf.get("decode_ms_per_token") or {}).get("median")
            rows.append([lab, f"{tf['prompt_tokens']:,}", "—" if mb is None else f"{mb:.2f}", "—" if mf is None else f"{mf:.2f}",
                         "—" if mb is None or mf is None or not mb else f"{mf / mb:.3f}"])
        mb_, mf_ = (rb or {}).get("memory") or {}, rf.get("memory") or {}
        mrows.append([lab, f"{mb_.get('model_tensors_cuda_gib', '—')}", f"{mf_.get('model_tensors_cuda_gib', '—')}", f"{mb_.get('model_tensors_host_gib', '—')}",
                      f"{mf_.get('model_tensors_host_gib', '—')}", f"{mb_.get('allocated_gib', '—')}", f"{mf_.get('allocated_gib', '—')}"])
    if rows:
        lines.append("Decode ms/token (median) of each profiled row on the BF16 snapshot and on the FP8 checkpoint, same settings (one GPU, batch 1, PLE table on host):\n")
        lines.append(md_table(["row", "prompt tokens", "BF16 ms/token", "FP8 ms/token", "FP8 / BF16"], rows, ["---"] + ["---:"] * 4))
        lines.append("\nMemory (GiB) after the engine start, BF16 → FP8:\n")
        lines.append(md_table(["row", "model tensors on GPU BF16", "FP8", "model tensors on host BF16", "FP8", "allocated after start BF16", "FP8"], mrows, ["---"] + ["---:"] * 6))
        lines.append("")
    prof_text, prof_problems = decode_profile_section(bench, FP8_PROFILE_ROWS, "scripts/study/fp8_arm.sh profile")
    fp8_problems.extend(prof_problems)
    lines.append(prof_text)
    if fp8_problems:
        lines.append("\n### FP8 pass completeness and protocol checks\n")
        lines.extend(f"* {p}" for p in fp8_problems)
    return "\n".join(lines)


# ----------------------------------------------------------------------------- strict scoring (the published table's rule)
STRICT_DIR = "strict_rescore"
RESCORE_SUITES = (("livecodebench_v6_full", "LiveCodeBench v6 (175)"), ("aime_2024_official", "AIME 2024 (30)"), ("aime_2025_official", "AIME 2025 (30)"),
                  ("humaneval_plus_think", "HumanEval+ think (164)"), ("mbpp_plus_think", "MBPP+ think (378)"), ("humanevalfix_think", "HumanEvalFix (164)"),
                  ("mmlu_pro_500", "MMLU-Pro 500"), ("humaneval_plus_direct", "HumanEval+ direct (164)"), ("mbpp_plus_direct", "MBPP+ direct (378)"))
RESCORE_ARMS = (("stock", "stock (1x)"), ("loop_t2", "2x"), ("loop_t3", "3x"), ("loopcd_t2", "2x + LoopCD"), ("loopcd_t3", "3x + LoopCD"), ("glm_t2", "2x GLM-style"))


def strict_rescore_section(bench: Path) -> Tuple[str, List[str], List[Path]]:
    """RESULTS.md section: this study's reference-suite outputs re-scored under the strict rule of bench/strict_rule.py (a fixed
    thinking budget, stop-only grading) and on the two fixed LiveCodeBench v6 subsets, for the BF16 arms and for the FP8 arms
    (scripts/study/rescore_strict.py).  Returns (markdown, problems, files for results/raw/strict_rescore)."""
    sys.path.insert(0, str(ROOT / "bench"))
    from strict_rule import THINK_CAP  # noqa: E402

    d = bench / STRICT_DIR
    problems: List[str] = []
    raw: List[Path] = []
    lines: List[str] = []
    lines.append(f"The strict rule (`bench/strict_rule.py`): a completion counts only if the suite's own grader accepted it, it stopped by itself and it used at "
                 f"most {THINK_CAP:,} new tokens. This study's own protocol allows 65,536 new tokens on LiveCodeBench and AIME and 32,768 on HumanEvalFix and "
                 "reads AIME's final answer with an LLM grader, so the two numbers of a cell below differ by what the fixed budget discards. LiveCodeBench v6 "
                 "is also scored on two fixed subsets of its 175 problems: a seeded stratified draw of 60 (15 easy / 18 medium / 27 hard) and the vendored "
                 "harness's fixed list of 33 hard problems (8 medium / 25 hard). The re-scoring (`scripts/study/rescore_strict.py`, launcher "
                 "`scripts/study/strict_rescore.sh`) is read-only over the per-item records; only the rule and the subsets change -- temperature (1.0), "
                 "prompts, precision and adapters stay this study's. The published headline table above is drawn from the same JSONs.\n")
    for kind, fn, title in (("bf16", "rescore_bf16_arms.json", "BF16 arms"), ("fp8", "rescore_fp8_arms.json", "FP8 arms (the same adapters served on the official FP8 checkpoint)")):
        rs = read_json(d / fn)
        lines.append(f"\n**{title}.**\n")
        if rs is None:
            lines.append(f"Not re-scored yet (`{fn}` missing; run `scripts/study/strict_rescore.sh` from the main checkout).\n")
            problems.append(f"strict re-scoring JSON `{fn}` missing")
            continue
        raw.append(d / fn)
        suf = "_fp8" if kind == "fp8" else ""
        stock = "stock" + suf
        arms_rs = [(a + suf, lab) for a, lab in RESCORE_ARMS if any((a + suf) in v for v in rs["suites"].values())]
        if not arms_rs:
            lines.append("No arm of this family has reference-suite records yet.\n")
            continue
        rows = []
        for suite, lab in RESCORE_SUITES:
            per = rs["suites"].get(suite, {})
            if not per:
                continue
            row = [lab]
            for a, _l in arms_rs:
                x = per.get(a)
                row.append("—" if not x else (f"{x['passed']} → {x['rescored_passed']}" + (f" (−{x['passed'] - x['rescored_passed']})" if x['passed'] != x['rescored_passed'] else "")))
            rows.append(row)
        lines.append(f"Correct answers at this study's cap → under the strict rule ({THINK_CAP:,} new tokens, stop-only):\n")
        lines.append(md_table(["suite (n)"] + [lab for _a, lab in arms_rs], rows, ["---"] + ["---:"] * len(arms_rs)))
        pv = rs.get("paired_vs_stock", {})
        others = [(a, lab) for a, lab in arms_rs if a != stock]
        if pv and others:
            rows = []
            for suite, lab in RESCORE_SUITES:
                per = pv.get(suite, {})
                if not per:
                    continue
                rows.append([lab] + [("—" if a not in per else f"+{per[a]['wins']} / −{per[a]['losses']} (strict +{per[a]['wins_cap']} / −{per[a]['losses_cap']})") for a, _l in others])
            lines.append("\nPaired against stock on the same items, wins / losses at this study's cap (and under the strict rule):\n")
            lines.append(md_table(["suite (n)"] + [lab for _a, lab in others], rows, ["---"] + ["---:"] * len(others)))
        for key in ("lcb60", "hard33"):
            blk = rs.get(key)
            if not blk:
                continue
            diff = blk.get("difficulty") or {}
            diff_s = " / ".join(f"{diff.get(k, 0)} {k}" for k in ("easy", "medium", "hard")) if isinstance(diff, dict) else str(diff)
            lines.append(f"\n**{blk['label']}** ({blk['n']} of the {blk['file_n']} v6 problems; {diff_s}). This study's outputs on exactly these problems:\n")
            rows = []
            for a, lab in arms_rs:
                x = blk["per_arm"].get(a)
                if not x:
                    continue
                pb = x.get("passes_by_difficulty", {})
                pr = blk.get("paired_vs_stock", {}).get(a)
                rows.append([lab, f"{x['passed']} ({fmt(x['acc_pct'])} %)", f"{x['rescored_passed']} ({fmt(x['rescored_acc_pct'])} %)", str(x["over_cap"]), str(x["length_truncated"]),
                             nfmt(x["mean_tokens"]), f"{pb.get('easy', '—')} / {pb.get('medium', '—')} / {pb.get('hard', '—')}",
                             "—" if pr is None else f"+{pr['wins']} / −{pr['losses']} (strict +{pr['wins_cap']} / −{pr['losses_cap']})"])
            lines.append(md_table(["arm", "correct at 65,536", "correct under the strict rule", f"> {THINK_CAP:,} tok", "truncated at 65,536",
                                   "mean tokens", "passes easy / medium / hard", "paired vs stock"], rows, ["---"] + ["---:"] * 7))
    return "\n".join(lines), problems, raw


# ----------------------------------------------------------------------------- the published headline table (the Hub model card)
# Author's decision of 2026-12-06 ≈ 02:05 UTC ("this is the exact table we are going to publish with our hugging face card"); from ≈ 02:40 UTC every
# published figure is this study's own measurement.  Rows = six suites; columns = per precision family the stock model measured here under the
# strict rule, then this study's T=2 and T=3 adapters, plain and with inference-time LoopCD.  Every cell is read from the JSONs of
# scripts/study/rescore_strict.py (this study's own outputs scored under bench/strict_rule.py on the fixed subsets); nothing is typed in.
HUB_ROWS = (("lcb60", "LiveCodeBench v6, stratified 60", 60), ("hard33", "LiveCodeBench v6, hard 33", 33), ("aime24", "AIME 2024 (30)", 30),
            ("aime25", "AIME 2025 (30)", 30), ("he", "HumanEval+ direct (164)", 164), ("hefix", "HumanEvalFix think (164)", 164))
HUB_SUITE_OF = {"aime24": "aime_2024_official", "aime25": "aime_2025_official", "he": "humaneval_plus_direct", "hefix": "humanevalfix_think"}
# (arm tag in the re-scoring JSON, column label, JSON family, the baseline arm -- None for the stock column itself).  One baseline for every
# column: the stock model served from the official FP8 checkpoint (author's order of 2026-12-06, "Stock should be fp8": the model as released for
# serving); the BF16 snapshot's own figures under the same rule go into the table's notes for the like-for-like reading of the BF16 columns.
HUB_COLS = (("stock_fp8", "stock FP8", "fp8", None),
            ("loop_t2", "BF16 2x", "bf16", "stock_fp8"), ("loop_t3", "BF16 3x", "bf16", "stock_fp8"),
            ("loopcd_t2", "BF16 2x + LoopCD", "bf16", "stock_fp8"), ("loopcd_t3", "BF16 3x + LoopCD", "bf16", "stock_fp8"),
            ("loop_t2_fp8", "FP8 2x", "fp8", "stock_fp8"), ("loop_t3_fp8", "FP8 3x", "fp8", "stock_fp8"),
            ("loopcd_t2_fp8", "FP8 2x + LoopCD", "fp8", "stock_fp8"), ("loopcd_t3_fp8", "FP8 3x + LoopCD", "fp8", "stock_fp8"))
HUB_RESCORE = {"bf16": "rescore_bf16_arms.json", "fp8": "rescore_fp8_arms.json"}
EXPECTED_N_HUB = {k: n for k, _l, n in HUB_ROWS}


def hub_cell(rs: Optional[dict], arm: str, key: str) -> Optional[Tuple[int, int]]:
    """(correct under the strict rule, n) of `arm` on row `key` from a re-scoring JSON, or None when not re-scored."""
    if rs is None:
        return None
    if key in ("lcb60", "hard33"):
        x = ((rs.get(key) or {}).get("per_arm") or {}).get(arm)
        n = (rs.get(key) or {}).get("n")
    else:
        x = (rs.get("suites", {}).get(HUB_SUITE_OF[key]) or {}).get(arm)
        n = x.get("n") if x else None
    if not x or not n or int(n) != EXPECTED_N_HUB[key]:
        return None
    return int(x["rescored_passed"]), int(n)


def hub_table_data(bench: Path) -> Dict[str, Any]:
    """Everything the published headline table and its chart are drawn from: per row each column's (correct, n) or None, the
    percentages, the macro row, the pending cells and the re-scoring files to copy."""
    sys.path.insert(0, str(ROOT / "bench"))
    from strict_rule import THINK_CAP  # noqa: E402

    d = bench / STRICT_DIR
    rs = {kind: read_json(d / fn) for kind, fn in HUB_RESCORE.items()}
    raw = [d / fn for kind, fn in HUB_RESCORE.items() if rs[kind] is not None]
    pct = lambda c: 100.0 * c[0] / c[1]
    rows: List[Dict[str, Any]] = []
    pending: List[str] = []
    for key, lab, n in HUB_ROWS:
        cells: Dict[str, Optional[Tuple[int, int]]] = {}
        for arm, clab, kind, _base in HUB_COLS:
            c = hub_cell(rs[kind], arm, key)
            cells[arm] = c
            if c is None:
                pending.append(f"{clab} / {lab}")
        rows.append({"key": key, "label": lab, "n": n, "cells": cells, "pct": {arm: (pct(c) if c else None) for arm, c in cells.items()}})
    macro = {arm: (None if any(r["pct"][arm] is None for r in rows) else sum(r["pct"][arm] for r in rows) / len(rows)) for arm, _l, _k, _b in HUB_COLS}
    sb = {key: (pct(c) if (c := hub_cell(rs["bf16"], "stock", key)) else None) for key, _l, _n in HUB_ROWS}   # the BF16 snapshot, for the notes
    sb_macro = None if any(v is None for v in sb.values()) else sum(sb.values()) / len(sb)
    return {"rows": rows, "macro": macro, "pending": pending, "raw": raw, "cap": THINK_CAP, "cols": HUB_COLS, "stock_bf16": {"rows": sb, "macro": sb_macro}}


def hub_headline_markdown(data: Dict[str, Any]) -> str:
    """The published headline table with its footnotes, from hub_table_data()."""
    cell = lambda v: "pending" if v is None else f"{v:.1f}"
    rows = [[r["label"]] + [cell(r["pct"][arm]) for arm, _l, _k, _b in HUB_COLS] for r in data["rows"]]
    rows.append(["6-suite macro"] + [cell(data["macro"][arm]) for arm, _l, _k, _b in HUB_COLS])
    table = md_table(["suite"] + [clab for _a, clab, _k, _b in HUB_COLS], rows, ["---"] + ["---:"] * len(HUB_COLS))
    cap = data["cap"]
    sb = data.get("stock_bf16") or {}
    sb_cells = " / ".join(cell((sb.get("rows") or {}).get(k)) for k, _l, _n in HUB_ROWS)
    one = "; ".join(f"{r['label'].split(',')[0].split(' (')[0]}{' ' + r['label'].split(', ')[1] if ', ' in r['label'] else ''} {100.0 / r['n']:.1f}" for r in data["rows"])
    notes = ("Every number is this study's own measurement: one generation run per cell on this machine (NVIDIA RTX PRO 6000 Blackwell, vLLM dev build "
             "`0.1.dev26393+gf247de72b`), scored under the strict rule of `bench/strict_rule.py` -- a completion counts only if the suite's grader accepted it "
             "(execution for the code suites, the regex reader for AIME), it stopped by itself and it used at most "
             f"{cap:,} new tokens. LiveCodeBench v6 is scored on a seeded stratified 60 of its 175 problems (15 easy / 18 medium / 27 hard) and on a fixed "
             "list of 33 hard problems (8 medium / 25 hard); AIME 2024 and 2025 are the 30 official problems of each year; HumanEval+ direct and HumanEvalFix "
             "are the full 164-problem sets. **stock FP8**, the baseline of every column: the unmodified official `Qwen/Qwen4-35B-A3B-FP8` checkpoint, no "
             "adapter -- the stock model as released for serving. For a like-for-like reading of the BF16 columns, the unmodified BF16 snapshot "
             f"`Qwen/Qwen4-35B-A3B` scores {sb_cells} on the six rows under the same rule (macro {cell(sb.get('macro'))}). **BF16 2x / 3x**: this study's "
             "adapters (one per depth, trained on self-distilled data, LoRA frozen at zero) served on the BF16 base at the depth they were trained for; "
             "**FP8 2x / 3x**: the same adapters served on the FP8 checkpoint, nothing retrained; **+ LoopCD**: the same adapters with inference-time "
             "LoopCD-Hidden (ω 0.20 at 2x, 0.15 at 3x, reference pass first). Sampling for "
             "every cell: temperature 1.0 / top_p 0.95 / top_k 20 (the model card's thinking-mode settings), seed 42 + item index, reasoning effort xhigh "
             "(HumanEval+ direct: greedy, no thinking); the generation cap was 65,536 new tokens on LiveCodeBench and AIME and 32,768 on HumanEvalFix, and "
             f"the strict rule is applied afterwards to the recorded token counts. One problem is worth {one} points. The 6-suite macro is the unweighted "
             "mean of the six rows. Under this study's own scoring rule (its larger caps, AIME read by an LLM grader) the same outputs give the full-protocol "
             "table below. Qwen's model card publishes no figure for these six suites (the benchmarks it does report are compared with their published figures "
             "in the first part of this section). The chart `chart_strict.png` draws this table: the adapters served in BF16 and in FP8 (one panel each), five bars per suite (looped 2 passes, "
             "looped 3 passes, each with and without LoopCD, and stock FP8) with the difference to stock FP8 above every looped bar; a cell not yet re-scored is marked pending. Full "
             "protocol: `results/PROTOCOL_adapter_study.md`; the re-scoring JSONs are under `results/raw/strict_rescore/`.")
    return table + "\n\n" + notes + "\n"


def hub_headline_table(bench: Path) -> Tuple[str, List[str], List[Path]]:
    """(markdown, pending cells, files to copy) of the published headline table."""
    data = hub_table_data(bench)
    return hub_headline_markdown(data), data["pending"], data["raw"]


SVG_W = 1060
# ---- chart style: the look of the Qwen team's release charts (the QwQ-32B and Qwen2.5-Max posts) -- white ground, the legend in a
# thin boxed strip at the top, grouped vertical bars with the value printed above each bar, the models under test in warm
# top-to-bottom gradients with their values in the same tone, the comparison bars flat, a 0-100 axis in a thin frame, the benchmark
# names in bold under the groups with a grey sub-label.  The colours were sampled from those charts; no logo or wordmark is drawn
# (the style is borrowed, not the brand).  Every measured arm is drawn: the two looped arms are the models under test (2 passes
# red-orange, 3 passes amber), their LoopCD variants take the flat, lighter tone of the same hue, the GLM-style adapter a blue
# gradient, the two Rapid-MLX ablations tan / cream, and the stock model is the flat grey comparison bar; above each non-stock bar
# its difference to stock is printed in green / red, which is what the charts are for.  A cell not measured yet is marked
# "pending" where its bar would stand, never left blank.  Where the model card's chart reports a benchmark, Qwen's published figure
# is a flat cool-grey bar with a dashed outline (an external figure, not a run of this study) and no difference is printed against it.
QS = dict(bg="#ffffff", frame="#d4d4d4", ink="#111111", axis="#878787", sub="#9a9a9a", stock="#d3d3d3", stock_text="#333333",
          t2_top="#de2d04", t2_mid="#e78659", t2_bot="#fae8d2", t2_text="#cb3208", cd2="#f3a27f", cd2_text="#c94a22",
          t3_top="#e39b1c", t3_mid="#efc36b", t3_bot="#fbf0d6", t3_text="#b0750a", cd3="#f3d078", cd3_text="#a37a12",
          glm_top="#3b4fd8", glm_mid="#8b97f5", glm_bot="#e3e6fb", glm_text="#3346c9", nople="#d6c48c", nople_text="#7a6a2e",
          qsa="#e9dfb9", qsa_text="#6e6a58",
          pub="#c9cdd6", pub_text="#4b5160", pub_stroke="#6b7280",
          up="#2a8a3c", down="#d13b2b", flat="#8a8a8a", zebra="#f7f7f7", band="#f2f2f2")
# The PNGs are rendered by rsvg-convert, which takes its fonts from fontconfig: Figtree (OFL; an Avenir-like geometric sans close to
# those charts' lettering) is installed under ~/.local/share/fonts/ on the rendering machine; without it the stack falls through to
# Ubuntu Sans / DejaVu Sans. Single-quoted stack: it sits inside double-quoted SVG attributes.
FONT_SANS = "'Figtree', 'Ubuntu Sans', 'DejaVu Sans', Arial, sans-serif"


def _grad(gid: str, top: str, mid: str, bot: str) -> str:
    return (f'<linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{top}"/>'
            f'<stop offset="0.45" stop-color="{mid}"/><stop offset="1" stop-color="{bot}"/></linearGradient>')


def svg_defs() -> str:
    """Shared <defs>: the hero gradients (top-to-bottom, saturated to pale, as in the reference charts)."""
    return "\n    ".join([_grad("gradT2", QS["t2_top"], QS["t2_mid"], QS["t2_bot"]), _grad("gradT3", QS["t3_top"], QS["t3_mid"], QS["t3_bot"]),
                          _grad("gradGLM", QS["glm_top"], QS["glm_mid"], QS["glm_bot"])])


def _series(key: str, label: str, fill: str, swatch: str, text: str, *, hero: bool = False, weight: Optional[int] = None,
            no_delta: bool = False, stroke: Optional[str] = None) -> Dict[str, Any]:
    return dict(key=key, label=label, fill=fill, swatch=swatch, text=text, hero=hero, weight=weight if weight is not None else (700 if hero else 400),
                no_delta=no_delta, stroke=stroke)


def hero_series(stock_label: str = "Stock Qwen4-35B-A3B", *, loopcd: bool = True, stock: bool = True) -> List[Dict[str, Any]]:
    """The series of the published charts, in drawing order (left to right within a group): looped 2 passes (hero gradient), its
    LoopCD variant (flat, lighter, same hue), looped 3 passes, its variant, then the stock comparison bar (stock=False: none -- the
    comparison against Qwen's figures, whose only reference is the published figure).  The keys are generic (t2 / cd2 / t3 / cd3 / stock);
    family_arms() maps them to the arm tags of a precision family."""
    s = [_series("t2", "Looped 2 passes", "url(#gradT2)", QS["t2_top"], QS["t2_text"], hero=True)]
    if loopcd:
        s.append(_series("cd2", "2 passes + LoopCD", QS["cd2"], QS["cd2"], QS["cd2_text"], weight=600))
    s.append(_series("t3", "Looped 3 passes", "url(#gradT3)", QS["t3_top"], QS["t3_text"], hero=True))
    if loopcd:
        s.append(_series("cd3", "3 passes + LoopCD", QS["cd3"], QS["cd3"], QS["cd3_text"], weight=600))
    if stock:
        s.append(_series("stock", stock_label, QS["stock"], QS["stock"], QS["stock_text"]))
    return s


def other_series(stock_label: str = "Stock Qwen4-35B-A3B") -> List[Dict[str, Any]]:
    """The series of the other-arms chart: the GLM-style adapter (hero gradient, blue), the two Rapid-MLX ablations of the stock
    model (flat tan / cream) and stock."""
    return [_series("glm", "GLM-style adapter, 2 passes", "url(#gradGLM)", QS["glm_top"], QS["glm_text"], hero=True),
            _series("nople", "Stock, PLE knocked out", QS["nople"], QS["nople"], QS["nople_text"], weight=600),
            _series("qsa8k", "Stock, QSA budget 8,192", QS["qsa"], QS["qsa"], QS["qsa_text"], weight=600),
            _series("stock", stock_label, QS["stock"], QS["stock"], QS["stock_text"])]


PUBLISHED_LABEL = "Qwen's published figure"
OFFICIAL_STOCK_LABEL = "Stock (FP8), measured here"


def published_series(label: str = PUBLISHED_LABEL) -> Dict[str, Any]:
    """The bar of Qwen's published figure: flat cool grey with a dashed outline (an external figure, not a run of this study) and no
    difference printed above it -- the full-protocol charts print their differences to the stock bar measured here under the same protocol,
    the comparison against Qwen's figures prints them to this bar."""
    return _series("published", label, QS["pub"], QS["pub"], QS["pub_text"], weight=600, no_delta=True, stroke=QS["pub_stroke"])


# ---- the arm tags behind the generic series keys, per precision family
HUB_FAMILIES = {"bf16": ("BF16", "stock_fp8", "loop_t2", "loop_t3", "loopcd_t2", "loopcd_t3"),                  # label = the adapters' serving precision, then the
                "fp8": ("FP8", "stock_fp8", "loop_t2_fp8", "loop_t3_fp8", "loopcd_t2_fp8", "loopcd_t3_fp8")}    # arms in SERIES_KEYS order; stock = the FP8 release in both
SERIES_KEYS = ("stock", "t2", "t3", "cd2", "cd3")
OTHER_FAMILIES = {"bf16": {"stock": "stock", "glm": "glm_t2", "nople": "abl_nople", "qsa8k": "abl_qsa8k"},
                  "fp8": {"stock": "stock_fp8", "glm": "glm_t2_fp8", "nople": "abl_nople_fp8", "qsa8k": "abl_qsa8k_fp8"}}
HUB_PANEL = {"bf16": ("Adapters served in BF16", "Qwen/Qwen4-35B-A3B, the checkpoint the adapters were trained on; the stock bar is the FP8 release"),
             "fp8": ("Adapters served in FP8", "the official Qwen/Qwen4-35B-A3B-FP8 checkpoint, the same adapters, nothing retrained; the stock bar is that checkpoint without them")}


def family_arms(family: str) -> Dict[str, str]:
    """Generic series key -> arm tag, for the five published arms of a precision family."""
    return dict(zip(SERIES_KEYS, HUB_FAMILIES[family][1:]))


PROTOCOL_STOCK = {"bf16": "stock", "fp8": "stock_fp8"}


def protocol_arms(family: str) -> Dict[str, str]:
    """Generic series key -> arm tag for the full-protocol charts: each precision family against its own stock run (the study's own
    protocol section compares like with like; the published tables compare every column with the FP8 release)."""
    return {**family_arms(family), "stock": PROTOCOL_STOCK[family]}


CATEGORY = {
    "gpqa_diamond": "PhD science", "healthbench_professional": "Health rubric†", "automationbench_public": "Agentic tools‡",
    "terminal_bench_4_1": "Terminal agent§", "deepswe_1_1": "SWE agent¶",
    "humaneval_plus_direct": "No-think code", "mbpp_plus_direct": "No-think code", "humaneval_plus_think": "CoT code",
    "mbpp_plus_think": "CoT code", "humanevalfix_think": "Bug repair", "mmlu_pro_500": "Knowledge",
    "livecodebench_v6_full": "Competitive coding", "aime_2024_official": "Math", "aime_2025_official": "Math",
}

# ---- Qwen's published figures for Qwen4-35B-A3B (author's order of 2026-12-06 05:18 UTC, sent with a screenshot of the model card's
# benchmark chart: "Ie stock should be the actual 35b results from the charts here").  Transcribed from the chart of the model card's
# "Benchmark Results" section (Qwen/Qwen4-35B-A3B, snapshot 849378c8db0d4537b7c6731738147378729d8920; the Qwen4-35B-A3B-FP8 card embeds
# the same chart), read on 2026-12-06 from the image the card links; the figures agree with the table on unsloth.ai/docs/models/qwen4.
# The card's notes: Terminal Bench 4.1, FrontierCode-AA 2.0, AA-Briefcase v1.1 and AutomationBench-AA are cited from Artificial
# Analysis, APEX-Agents v1.1 from the Mercor leaderboard, Work360 is Qwen's built-in benchmark, Chartography was run with min_pixels
# 4096x32x32; the card states neither the precision of the evaluated checkpoint nor the harness, sampling or output budget.  `suite`
# names the suite of this study that runs the same benchmark (None: not run here, see the not-run list); `note` says how the runs differ.
OFFICIAL_SOURCE = {"model": "Qwen4-35B-A3B", "card": "https://huggingface.co/Qwen/Qwen4-35B-A3B", "snapshot": "849378c8db0d4537b7c6731738147378729d8920",
                   "chart": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png", "read": "2026-12-06"}
OFFICIAL_QWEN4_35B: List[Dict[str, Any]] = [
    dict(key="deepswe", label="DeepSWE v1.1", category="Software Engineering", value=61.8, unit="%", suite="deepswe_1_1",
         note="the card names no source; this study: the same 113 tasks (datacurve/deep-swe-1-1 through Pier, Datacurve's harness behind the public leaderboard), "
              "mini-swe-agent 2.4.6, 1 attempt per task (pass@1), reasoning xhigh, one 65,536-token context per trial (the agent has no summarisation), sandboxes on Modal; the model is not on the public "
              "leaderboard, so the protocol behind the published figure is unknown"),
    dict(key="terminalbench", label="Terminal Bench 4.1", category="Terminal Agent", value=21.2, unit="%", suite="terminal_bench_4_1",
         note="cited from Artificial Analysis; this study: the same 66 tasks (terminal-bench@4.1.0 through Harbor), Terminus 2 agent with context summarisation off, 3 attempts per task averaged "
              "per task then across tasks (Artificial Analysis's protocol), reasoning xhigh, one 65,536-token context per trial, sandboxes on Modal"),
    dict(key="frontiercode", label="FrontierCode-AA 2.0", category="Software Engineering", value=16.1, unit="%", suite=None, note="cited from Artificial Analysis"),
    dict(key="nl2repo", label="NL2Repo", category="Repository Development", value=51.7, unit="%", suite=None, note=""),
    dict(key="work360", label="Work360", category="Professional Work", value=42.9, unit="%", suite=None, note="Qwen's built-in benchmark"),
    dict(key="apex", label="APEX Agents v1.1", category="Professional Agent Tasks", value=59.0, unit="%", suite=None, note="cited from the Mercor leaderboard"),
    dict(key="briefcase", label="AA-Briefcase v1.1 (Elo)", category="Professional Work", value=1486, unit="Elo", suite=None, note="cited from Artificial Analysis"),
    dict(key="automationbench", label="AutomationBench-AA", category="Task Automation", value=57.9, unit="%", suite="automationbench_public",
         note="cited from Artificial Analysis; AutomationBench-AA is Artificial Analysis's private variant, this study ran the public set (600 tasks, 6 domains)"),
    dict(key="healthbench", label="HealthBench Professional", category="Healthcare Reasoning", value=47.4, unit="%", suite="healthbench_professional",
         note="this study: the public set (525 conversations), the simple-evals rubric template answered by its non-official LLM grader, thinking high, 16,384-token cap"),
    dict(key="gpqa", label="GPQA", category="Graduate-Level Reasoning", value=86.9, unit="%", suite="gpqa_diamond",
         note="this study: GPQA Diamond, 198 questions, thinking xhigh, 32,768-token cap, the final answer read by the LLM grader"),
    dict(key="chartography", label="Chartography", category="Chart Understanding", value=27.8, unit="%", suite=None, note="min_pixels 4096×32×32 (card note)"),
    dict(key="videoindex", label="VideoIndex", category="Video Understanding", value=52.9, unit="%", suite=None, note=""),
]
OFFICIAL_BY_SUITE = {o["suite"]: o for o in OFFICIAL_QWEN4_35B if o["suite"]}
OFFICIAL_GROUP = {   # suite -> (group label, sub-label) under the bars of the comparison against Qwen's figures
    "gpqa_diamond": ("GPQA", "GPQA Diamond here · 198 Q"),
    "healthbench_professional": ("HealthBench Professional", "525 conversations · grader differs†"),
    "automationbench_public": ("AutomationBench", "AA variant published · public set here‡"),
    "terminal_bench_4_1": ("Terminal-Bench 4.1", "66 tasks · Terminus 2 · 3 attempts§"),
    "deepswe_1_1": ("DeepSWE v1.1", "113 tasks · mini-swe-agent · pass@1¶"),
}


def _esc(s: str) -> str:
    import html

    return html.escape(str(s), quote=True)


def _fmt_tok(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"{v / 1000:.1f}k" if v >= 10000 else f"{v:,.0f}"


def grouped_bars_svg(panels: List[Dict[str, Any]], series: List[Dict[str, Any]], *, title: str = "", subtitle: str = "",
                     per_row: Optional[int] = None, width: int = SVG_W, height: Optional[int] = None, deltas_vs: Optional[str] = None,
                     notes: Tuple[str, ...] = (), footer_left: str = "", footer_right: str = "", y_max: float = 100.0,
                     plot_h: int = 360, title_size: int = 22, label_size: float = 15, pending: str = "pending") -> str:
    """Grouped vertical bars in the release-chart style.  panels: [{"title", "sub", "groups": [{"label", "sub", "values": {series
    key: pct or None}}]}] -- a panel with a title gets a bold caption, and its groups are split into rows of per_row groups, each
    row with its own frame and axis (one untitled panel is the plain chart).  series: hero_series() / other_series() dicts in
    drawing order (left to right within a group).  deltas_vs names the series the others are compared with (a group's own "deltas_vs" key overrides it): their signed
    difference is printed above their value (not above a series whose "no_delta" is set).  A group's optional "flags" ({series key:
    suffix}) is appended to that bar's value (protocol_groups: "*" for a regex-read score, "⚠" for a partial run).  A None value
    draws no bar: `pending` (or the group's own "pending" text) is written upright where the bar would stand; a series key absent
    from a group's values gets no slot in that group (its bars are centred), so a series may appear in some groups only.  A series
    with a "stroke" is drawn with a dashed outline (bar and legend swatch).
    height forces the SVG height (the plots shrink to fit); otherwise the height follows the content.  Bar widths follow the
    group width, and the value / difference type sizes step down with narrower bars so neighbouring labels never touch."""
    m = 36
    chunks: List[Tuple[str, str, List[Dict[str, Any]]]] = []
    for p in panels:
        gs = p["groups"]
        for i, c in enumerate([gs] if not per_row else [gs[k:k + per_row] for k in range(0, len(gs), per_row)]):
            chunks.append((p.get("title", "") if i == 0 else "", p.get("sub", "") if i == 0 else "", c))
    n_rows = len(chunks)
    caption_h = 26
    n_caps = sum(1 for cap, _s, _c in chunks if cap)
    note_lines = [l for n_ in notes for l in textwrap.wrap(n_, max(80, int((width - 2 * m - 4) / 6.0)), break_on_hyphens=False)]
    parts: List[str] = []
    top = 0
    if title:
        parts.append(f'<text x="{m}" y="{title_size + 16}" font-family="{FONT_SANS}" font-size="{title_size}" font-weight="700" fill="{QS["ink"]}">{_esc(title)}</text>')
        top = title_size + 26
        if subtitle:
            for sl in textwrap.wrap(subtitle, max(60, int((width - 2 * m) / 6.6)), break_on_hyphens=False):
                parts.append(f'<text x="{m}" y="{top + 16}" font-family="{FONT_SANS}" font-size="13" fill="{QS["sub"]}">{_esc(sl)}</text>')
                top += 20
            top += 4
    ly = top + 14                                              # the boxed legend strip
    parts.append(f'<rect x="{m}" y="{ly}" width="{width - 2 * m}" height="32" rx="4" fill="{QS["bg"]}" stroke="{QS["frame"]}" stroke-width="1"/>')
    x = m + 16.0
    for s in series:
        sw = f' stroke="{s["stroke"]}" stroke-width="1" stroke-dasharray="3,2"' if s.get("stroke") else ""
        parts.append(f'<rect x="{x:.1f}" y="{ly + 10}" width="26" height="12" rx="1" fill="{s["swatch"]}"{sw}/>')
        parts.append(f'<text x="{x + 34:.1f}" y="{ly + 21}" font-family="{FONT_SANS}" font-size="14" font-weight="600" fill="{QS["ink"]}">{_esc(s["label"])}</text>')
        x += 34 + 7.4 * len(s["label"]) + 36
    top = ly + 32
    panel_extra = 44 + 58                                      # room above the frame for the labels of tall bars + the group labels below
    notes_h = 17 * len(note_lines) + (14 if note_lines else 0)
    footer_h = 36 if (footer_left or footer_right) else 16
    if height is not None:
        plot_h = int((height - top - n_rows * panel_extra - n_caps * caption_h - notes_h - footer_h) / n_rows)
        if plot_h < 120:
            raise ValueError(f"height {height} leaves {plot_h} px for each plot")
    H = height if height is not None else top + n_rows * (panel_extra + plot_h) + n_caps * caption_h + notes_h + footer_h
    plot_l, plot_r = m + 46, width - m - 10
    plot_w = plot_r - plot_l
    present = lambda g: [s for s in series if s["key"] in g["values"]]   # noqa: E731  (a series absent from a group's values has no slot there)
    cursor = top
    for cap, cap_sub, chunk in chunks:
        if cap:
            span = f'<tspan dx="9" font-weight="400" font-size="12.5" fill="{QS["sub"]}">·\u00a0{_esc(cap_sub)}</tspan>' if cap_sub else ""   # dx: a leading space in a tspan is collapsed
            parts.append(f'<text class="caption" x="{m}" y="{cursor + 20}" font-family="{FONT_SANS}" font-size="14.5" font-weight="700" fill="{QS["ink"]}">{_esc(cap)}{span}</text>')
            cursor += caption_h
        pt = cursor + 44
        pb = pt + plot_h
        parts.append(f'<rect x="{plot_l}" y="{pt}" width="{plot_w}" height="{plot_h}" fill="none" stroke="{QS["frame"]}" stroke-width="1"/>')
        for t in (0, 20, 40, 60, 80, 100):
            yy = pb - t / 100.0 * plot_h
            parts.append(f'<line x1="{plot_l - 5}" y1="{yy:.1f}" x2="{plot_l}" y2="{yy:.1f}" stroke="{QS["frame"]}" stroke-width="1"/>')
            parts.append(f'<text x="{plot_l - 10}" y="{yy + 4.5:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="12.5" fill="{QS["axis"]}">{t * y_max / 100:g}</text>')
        gw = plot_w / (per_row or len(chunk))
        n_s = max(len(present(g)) for g in chunk)                 # one bar width per row: the widest group's slot count
        bw = min(44.0, gw * 0.72 / n_s)
        gap = 3.0
        vs_hero, vs_other, ds = (13, 12, 11) if bw >= 36 else ((12, 11, 10.5) if bw >= 30 else (11, 10, 9.5))
        for i, g in enumerate(chunk):
            cx = plot_l + gw * (i + 0.5)
            ss = present(g)
            x0 = cx - (len(ss) * bw + (len(ss) - 1) * gap) / 2
            dv = g.get("deltas_vs", deltas_vs)                     # a group may name its own reference series
            base_v = g["values"].get(dv) if dv else None
            for j, s in enumerate(ss):
                bx = x0 + j * (bw + gap)
                v = g["values"].get(s["key"])
                if v is None:
                    tx = bx + bw / 2 + 3.4                     # the glyphs of a rotated text sit left of its baseline: shift it so they centre on the bar's axis
                    parts.append(f'<text class="missing" x="{tx:.1f}" y="{pb - 8}" transform="rotate(-90 {tx:.1f} {pb - 8})" font-family="{FONT_SANS}" '
                                 f'font-size="9.5" fill="{QS["sub"]}">{_esc(g.get("pending", pending))}</text>')
                    continue
                h = max(1.0, v / y_max * plot_h)
                by = pb - h
                vs = vs_hero if s["hero"] else vs_other
                sw = f' stroke="{s["stroke"]}" stroke-width="1" stroke-dasharray="3,2"' if s.get("stroke") else ""
                parts.append(f'<rect class="bar" x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{s["fill"]}"{sw}/>')
                parts.append(f'<text class="value" x="{bx + bw / 2:.1f}" y="{by - 7:.1f}" text-anchor="middle" font-family="{FONT_SANS}" '
                             f'font-size="{vs}" font-weight="{s["weight"]}" fill="{s["text"]}">{v:.1f}{_esc(g.get("flags", {}).get(s["key"], ""))}</text>')
                if dv and s["key"] != dv and base_v is not None and not s.get("no_delta"):
                    d = v - base_v
                    col = QS["up"] if d >= 0.05 else (QS["down"] if d <= -0.05 else QS["flat"])
                    parts.append(f'<text class="delta" x="{bx + bw / 2:.1f}" y="{by - 11 - vs:.1f}" text-anchor="middle" font-family="{FONT_SANS}" '
                                 f'font-size="{ds}" font-weight="600" fill="{col}">{d:+.1f}</text>')
            parts.append(f'<text x="{cx:.1f}" y="{pb + 26}" text-anchor="middle" font-family="{FONT_SANS}" font-size="{label_size}" font-weight="700" fill="{QS["ink"]}">{_esc(g["label"])}</text>')
            if g.get("sub"):
                parts.append(f'<text x="{cx:.1f}" y="{pb + 44}" text-anchor="middle" font-family="{FONT_SANS}" font-size="12" fill="{QS["sub"]}">{_esc(g["sub"])}</text>')
        cursor = pb + 58
    y = cursor + 10
    for nl in note_lines:
        y += 17
        parts.append(f'<text x="{m + 2}" y="{y}" font-family="{FONT_SANS}" font-size="11.5" fill="{QS["sub"]}">{_esc(nl)}</text>')
    if footer_left:
        parts.append(f'<text x="{m + 2}" y="{H - 14}" font-family="{FONT_SANS}" font-size="11.5" fill="{QS["sub"]}">{_esc(footer_left)}</text>')
    if footer_right:
        parts.append(f'<text x="{width - m - 2}" y="{H - 14}" text-anchor="end" font-family="{FONT_SANS}" font-size="11.5" fill="{QS["sub"]}">{_esc(footer_right)}</text>')
    body = "\n  ".join(parts)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{H}" viewBox="0 0 {width} {H}">
  <defs>
    {svg_defs()}
  </defs>
  <rect width="{width}" height="{H}" fill="{QS["bg"]}"/>
  {body}
</svg>
"""


def svg_to_png(svg: str, out_svg: Path, out_png: Path, zoom: float = 2.0) -> None:
    out_svg.write_text(svg, encoding="utf-8")
    if shutil.which("rsvg-convert") is None:
        raise SystemExit("rsvg-convert not found (apt-get install -y librsvg2-bin); the SVG was written but no PNG")
    subprocess.run(["rsvg-convert", "-z", str(zoom), str(out_svg), "-o", str(out_png)], check=True)


# ----------------------------------------------------------------------------- the full-protocol charts (13 benchmarks x every measured arm)

PROTOCOL_GROUP_LABELS = {   # full-protocol row label -> the shorter group label under the bars (six groups share a row)
    "HealthBench Professional †": "HealthBench Pro", "AutomationBench (public) ‡": "AutomationBench", "HumanEval+ (direct)": "HumanEval+ direct",
    "MBPP+ (direct)": "MBPP+ direct", "HumanEval+ (think)": "HumanEval+ think", "MBPP+ (think)": "MBPP+ think", "HumanEvalFix (think)": "HumanEvalFix think",
    "MMLU-Pro (500)": "MMLU-Pro",
}
PROTOCOL_FOOTER = "Looped Qwen4-35B-A3B · open-channel loop adapters · huggingface.co/Msip/Looped-Qwen4-35B-A3B"
PUBLISHED_NOTE = ("Dashed bar: Qwen4-35B-A3B's published figure on the benchmarks the model card's chart reports (read 2026-12-06; Qwen's own harness, so no difference is "
                  "printed against it): GPQA (published as GPQA, run here as GPQA Diamond), HealthBench Professional, AutomationBench (published: the AA variant).")


def protocol_groups(rows: List[Tuple[str, str, str]], summaries: Dict[Tuple[str, str], dict], arm_of: Dict[str, str]) -> List[Dict[str, Any]]:
    """One group per benchmark: the score of each arm behind arm_of (generic series key -> arm tag; None where no summary exists),
    the category and item count as the sub-label, and per bar a flag appended to its value: "*" when an LLM-read suite has only the
    regex score of that arm so far (its LLM read is pending), "⚠" when that arm's run is partial.  Where the model card's chart reports
    the benchmark, Qwen's published figure is added under the key "published" (drawn dashed, no difference printed)."""
    groups = []
    for suite, label, _note in rows:
        label = PROTOCOL_GROUP_LABELS.get(label, label)
        present = {k: s for k, a in arm_of.items() if (s := summaries.get((suite, a))) is not None}
        vals = {k: score_of(present.get(k)) for k in arm_of}
        ns = {s.get("n") for s in present.values()}
        n = EXPECTED_N.get(suite) or (next(iter(ns)) if ns else None)
        flags = {}
        for k, s in present.items():
            f = ("*" if suite in LLM_READ_SUITES and s.get("_llm") is None else "") + ("" if s.get("_complete", True) else "⚠")
            if f:
                flags[k] = f
        if (o := OFFICIAL_BY_SUITE.get(suite)) is not None and o["unit"] == "%":
            vals["published"] = float(o["value"])
        sub = CATEGORY.get(suite, "") + (f" · {n} items" if n else "")
        groups.append({"label": label, "sub": sub.strip(" ·"), "values": vals, "flags": flags})
    return groups


def render_protocol_chart(rows: List[Tuple[str, str, str]], summaries: Dict[Tuple[str, str], dict], out_svg: Path, out_png: Path, *,
                          family: str = "bf16", demo: bool = False) -> None:
    """results/chart_full_protocol.png (BF16) and chart_full_protocol_fp8.png: the benchmarks of the full-protocol table outside
    CHART_OMIT_SUITES x the five published arms of one precision family (stock, 2 and 3 passes, each with and without LoopCD); summaries
    holds the (suite, arm) summaries of those arms."""
    all_in, rows = rows, charted(rows)                            # the two agentic suites are drawn in no chart (author's order of 2026-12-06 ≈ 22:40 UTC)
    flab = HUB_FAMILIES[family][0]
    served = "BF16 (Qwen/Qwen4-35B-A3B)" if family == "bf16" else "the official FP8 checkpoint (Qwen/Qwen4-35B-A3B-FP8) with the same adapters, nothing retrained"
    svg = grouped_bars_svg(
        [{"groups": protocol_groups(rows, summaries, protocol_arms(family))}], hero_series(stock_label=f"Stock ({flab}), measured here") + [published_series()],
        per_row=6, plot_h=280, width=1400, deltas_vs="stock", label_size=13.5,
        title=f"Full protocol on {flab}: {len(rows)} benchmarks, stock vs 2 and 3 passes, with and without LoopCD" + (" (demo layout, synthetic numbers)" if demo else ""),
        subtitle=f"This study's own protocol, every arm served from {served} · {JUDGE_SHORT} reads the GPQA / MMLU-Pro / AIME answers, code is run · one run per cell",
        notes=("Looped 2 / 3 passes: two isolated adapters (T=2, T=3; entry + 4 mixers, no LoRA) on the unchanged stock weights, the same self-distilled data, recipe, base and sampling · "
               "+ LoopCD: the same adapters with inference-time LoopCD-Hidden (ω 0.20 at 2 passes, 0.15 at 3; nothing retrained) · above each non-stock bar: its difference to stock in points.",
               PUBLISHED_NOTE,
               f"† HealthBench: non-official grader ({JUDGE_SHORT}) · ‡ AutomationBench: public Zapier set, not AutomationBench-AA"
               + (" · Terminal-Bench 4.1 and DeepSWE v1.1: in the full-protocol table of RESULTS.md, not drawn" if len(all_in) > len(rows) else "")
               + " · pending: the cell is not measured yet "
               "(its sweep or its grading still runs) · * after a value: regex-read score, the LLM read of that arm's answers is still pending · ⚠ after a value: partial run."),
        footer_left=PROTOCOL_FOOTER, footer_right=f"results/RESULTS.md · commit {git_rev()}",
    )
    svg_to_png(svg, out_svg, out_png)


def render_other_arms_chart(rows: List[Tuple[str, str, str]], summaries: Dict[Tuple[str, str], dict], out_svg: Path, out_png: Path, *, demo: bool = False) -> None:
    """results/chart_full_protocol_other_arms.png: the benchmarks of the full-protocol table outside CHART_OMIT_SUITES x the GLM-style
    adapter, the two Rapid-MLX ablations and stock, one panel per precision family (the FP8 panel fills in as its sweeps finish); summaries
    holds the (suite, arm) summaries of those arms."""
    all_in, rows = rows, charted(rows)                            # the two agentic suites are drawn in no chart (author's order of 2026-12-06 ≈ 22:40 UTC)
    panels = [{"title": HUB_PANEL["bf16"][0], "sub": "Qwen/Qwen4-35B-A3B", "groups": protocol_groups(rows, summaries, OTHER_FAMILIES["bf16"])},
              {"title": HUB_PANEL["fp8"][0], "sub": "the official Qwen/Qwen4-35B-A3B-FP8 checkpoint, the same adapter and switches, nothing retrained",
               "groups": protocol_groups(rows, summaries, OTHER_FAMILIES["fp8"])}]
    svg = grouped_bars_svg(
        panels, other_series() + [published_series()], per_row=6, plot_h=215, width=1400, deltas_vs="stock", label_size=13.5,
        title="Full protocol: the GLM-style adapter and the Rapid-MLX ablations vs stock" + (" (demo layout, synthetic numbers)" if demo else ""),
        subtitle=f"This study's own protocol · {JUDGE_SHORT} reads the GPQA / MMLU-Pro / AIME answers, code is run · one run per cell",
        notes=("GLM-style adapter, 2 passes: a separately trained adapter of a different recurrence (plain recurrence with damp gates and LoRA, mode residual_refine), the same "
               "self-distilled data and recipe · PLE knocked out: the stock model with the PLE n-gram table's contribution dropped at inference (the layer runs, its output is replaced "
               "by its input) · QSA budget 8,192: the stock model with the sparse-attention indexer budget raised from 2,048 to 8,192 tokens (the largest the shipped kernels support).",
               PUBLISHED_NOTE,
               f"† HealthBench: non-official grader ({JUDGE_SHORT}) · ‡ AutomationBench: public Zapier set, not AutomationBench-AA · above each non-stock bar: its difference to stock "
               "in points · pending: the cell is not measured yet (its sweep or its grading still runs) · * after a value: regex-read score, the LLM read of that arm's answers is "
               "still pending · ⚠ after a value: partial run."),
        footer_left=PROTOCOL_FOOTER, footer_right=f"results/RESULTS.md · commit {git_rev()}",
    )
    svg_to_png(svg, out_svg, out_png)


# ----------------------------------------------------------------------------- the published comparison (the Hub card's chart)

HUB_GROUP_LABELS = {   # published-table row label -> (group label, sub-label) under the bars
    "LiveCodeBench v6, stratified 60": ("LiveCodeBench", "v6, stratified 60"), "LiveCodeBench v6, hard 33": ("LiveCodeBench", "v6, hard 33"),
    "AIME 2024 (30)": ("AIME 2024", "30 problems"), "AIME 2025 (30)": ("AIME 2025", "30 problems"),
    "HumanEval+ direct (164)": ("HumanEval+", "direct · 164"), "HumanEvalFix think (164)": ("HumanEvalFix", "think · 164"),
}


def hub_chart_families(data: Dict[str, Any]) -> List[str]:
    """The serving precisions whose stock FP8 / 2x / 3x cells are all measured: the summary card is drawn only for those (chart_strict.png
    always draws both panels, a cell not yet re-scored marked pending)."""
    return [f for f, (_lab, *arms) in HUB_FAMILIES.items() if all(data["macro"].get(a) is not None for a in arms[:3])]


def hub_chart_groups(data: Dict[str, Any], family: str) -> List[Dict[str, Any]]:
    """The 6-suite macro first, then each published row, with the family's five arms under the generic series keys."""
    arm_of = family_arms(family)
    pick = lambda pct: {k: pct.get(a) for k, a in arm_of.items()}   # noqa: E731
    groups = [{"label": "6-suite macro", "sub": "unweighted mean", "values": pick(data["macro"])}]
    for r in data["rows"]:
        lab, sub = HUB_GROUP_LABELS.get(r["label"], (r["label"], ""))
        groups.append({"label": lab, "sub": sub, "values": pick(r["pct"])})
    return groups


def build_hub_chart_svg(data: Dict[str, Any], *, title: str, subtitle: str, footer_left: str, footer_right: str, notes: Tuple[str, ...],
                        families: Tuple[str, ...] = ("bf16", "fp8"), captions: bool = True, width: int = 1400, **kw: Any) -> str:
    """The published table as grouped bars: one panel per precision family (the 6-suite macro, then the six suites; the five arms of
    the family side by side per group, the difference to stock above each looped bar, pending cells marked).  kw goes to
    grouped_bars_svg (height, plot_h, title_size)."""
    panels = [{"title": HUB_PANEL[f][0] if captions else "", "sub": HUB_PANEL[f][1] if captions else "", "groups": hub_chart_groups(data, f)} for f in families]
    stock_label = "Stock Qwen4-35B-A3B (FP8)"                     # one baseline for every column: the official FP8 checkpoint, no adapter
    return grouped_bars_svg(panels, hero_series(stock_label=stock_label), deltas_vs="stock", width=width, title=title, subtitle=subtitle, notes=notes,
                            footer_left=footer_left, footer_right=footer_right, **kw)


def render_hub_chart(data: Dict[str, Any], out_svg: Path, out_png: Path, *, demo: bool = False) -> None:
    """results/chart_strict.png: the strict six-suite table as a chart -- both precision families, every arm, every suite and the macro
    (Qwen's model card publishes no figure for these suites, so their only baseline is the stock model measured here)."""
    svg = build_hub_chart_svg(
        data,
        title="Looped Qwen4-35B-A3B vs stock under strict scoring: six public suites the model card does not report" + (" (demo layout, synthetic numbers)" if demo else ""),
        subtitle=f"Strict scoring (correct, stopped by itself, at most {data['cap']:,} new tokens) · one run per cell, every cell measured here (Qwen publishes no "
                 "figure for these suites) · each adapter trained at one depth and served at that depth",
        notes=("Looped = this study's open-channel adapters (one per depth) on the unchanged stock weights, the core layers run 2 or 3 times per token; + LoopCD = the same adapters "
               "with inference-time LoopCD-Hidden (ω 0.20 at 2 passes, 0.15 at 3; nothing retrained); stock = the unmodified official FP8 checkpoint (Qwen/Qwen4-35B-A3B-FP8), "
               "no adapter, measured the same way: the baseline of both panels (the BF16 snapshot under the same rule is in the table's notes). Above each looped bar: its "
               "difference to stock in points; pending = not yet re-scored under the strict rule.",
               "Sampling for every cell: temperature 1.0 / top_p 0.95 / top_k 20, seed 42 + item, effort xhigh (HumanEval+ direct greedy); caps 65,536 (LCB, AIME) / "
               "32,768 (HumanEvalFix) before the strict rule. One problem = 1.7 (stratified 60), 3.0 (hard 33), 3.3 (AIME), 0.6 (HumanEval+ / HumanEvalFix) points; a one-problem move is noise."),
        footer_left=PROTOCOL_FOOTER, footer_right=f"results/RESULTS.md · commit {git_rev()}", plot_h=250,
    )
    svg_to_png(svg, out_svg, out_png)


# ----------------------------------------------------------------------------- the comparison against Qwen's published figures

OFFICIAL_PANEL = {"bf16": ("Adapters served in BF16", "Qwen/Qwen4-35B-A3B, the checkpoint the adapters were trained on"),
                  "fp8": ("Adapters served in FP8", "the official Qwen/Qwen4-35B-A3B-FP8 checkpoint, the same adapters, nothing retrained")}
CARD_PANELS = {"official": ("Against Qwen's published figures", "the model card's benchmarks this study ran · dashed bar: Qwen's figure, the reference · differences: to Qwen's figure"),
               "strict": ("Strict scoring, six public suites", "no published figure for these · correct, stopped by itself, within the token budget · stock: the FP8 release, measured here")}


def _arm_flag(suite: str, s: Optional[dict]) -> str:
    """The flag appended to a value: "*" when an LLM-read suite has only the regex score so far, "⚠" when the run is partial."""
    if s is None:
        return ""
    return ("*" if suite in LLM_READ_SUITES and s.get("_llm") is None else "") + ("" if s.get("_complete", True) else "⚠")


def official_comparison_data(bf16: Dict[Tuple[str, str], dict], fp8: Dict[Tuple[str, str], dict], second: Optional[Dict[Tuple[str, str], dict]] = None,
                             fp8_second: Optional[Dict[Tuple[str, str], dict]] = None) -> Dict[str, Any]:
    """The published comparison against Qwen's figures: for every benchmark of the model card's chart that this study ran, Qwen's
    published figure, the stock model measured here (the FP8 release, as in the strict table; the BF16 run, flagged, while the FP8
    pass's run of the suite is still in progress) and the four adapter arms of each serving precision under this study's own protocol (full-protocol scores, pinned
    grader; per cell a flag as in protocol_groups).  bf16: the (suite, arm) summaries of the BF16 arms (stock, loop_t2, loop_t3,
    loopcd_t2, loopcd_t3); fp8: those of the FP8 arms; second / fp8_second: the second grader's summaries, quoted in the notes."""
    second, fp8_second = second or {}, fp8_second or {}
    rows: List[Dict[str, Any]] = []
    pending: List[str] = []
    for suite, label, _note in CHART_BENCHMARKS:
        o = OFFICIAL_BY_SUITE.get(suite)
        if o is None:
            continue
        st_fp8, st_bf16 = fp8.get((suite, "stock_fp8")), bf16.get((suite, "stock"))
        st = st_fp8 if st_fp8 is not None else st_bf16
        fams: Dict[str, Dict[str, Any]] = {}
        for family, (flab, _stock, *arm_tags) in HUB_FAMILIES.items():
            src = bf16 if family == "bf16" else fp8
            vals: Dict[str, Optional[float]] = {}
            flags: Dict[str, str] = {}
            for k, a in zip(SERIES_KEYS[1:], arm_tags):
                s = src.get((suite, a))
                vals[k] = score_of(s)
                if (f := _arm_flag(suite, s)):
                    flags[k] = f
                if s is None:
                    pending.append(f"{flab} {k} / {label}")
            fams[family] = {"values": vals, "flags": flags}
        if st is None:
            pending.append(f"stock / {label}")
        rows.append({"suite": suite, "label": label, "official": o, "stock": score_of(st), "stock_flag": _arm_flag(suite, st),
                     "stock_src": "fp8" if st_fp8 is not None else ("bf16" if st_bf16 is not None else None),
                     "stock_bf16": score_of(st_bf16), "stock_fp8": score_of(st_fp8), "families": fams,
                     "second": {"bf16": score_of(second.get((suite, "stock"))), "fp8": score_of(fp8_second.get((suite, "stock_fp8")))}})
    return {"rows": rows, "pending": pending, "source": OFFICIAL_SOURCE, "all": OFFICIAL_QWEN4_35B}


NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}


def _short(label: str) -> str:
    """'HealthBench Professional †' -> 'HealthBench Professional'; 'AutomationBench (public) ‡' -> 'AutomationBench'; 'Terminal-Bench 4.1 §' -> 'Terminal-Bench 4.1';
    'DeepSWE v1.1 ¶' -> 'DeepSWE v1.1'."""
    return label.split(" (")[0].rstrip(" †‡§¶")


def _stocks(r: Dict[str, Any]) -> str:
    return " / ".join(f"{v:.1f} {lab}" for v, lab in ((r["stock_bf16"], "BF16"), (r["stock_fp8"], "FP8")) if v is not None) or "pending"


def chart_rows(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The rows of the comparison that the graphs draw: those outside CHART_OMIT_SUITES (the two agentic suites stay in the tables)."""
    return [r for r in data["rows"] if r["suite"] not in CHART_OMIT_SUITES]


def stock_note(data: Dict[str, Any], where: str = "") -> str:
    """The sentence that stands in for the stock bar the comparison charts no longer draw (author's order of 2026-12-06 ≈ 22:40 UTC): the
    unmodified stock model measured here under this study's protocol on the drawn benchmarks and, in parentheses, its difference to Qwen's
    figure -- the protocol gap that every adapter bar carries (`pending` while the stock run of a benchmark has not ended).  where: e.g.
    " in the top row" for the summary card, whose strict row does draw the stock bar."""
    parts, bf16_run = [], False
    for r in chart_rows(data):
        if r["stock"] is None:
            parts.append(f"{_short(r['label'])} pending")
            continue
        bf16_run = bf16_run or r["stock_src"] == "bf16"
        parts.append(f"{_short(r['label'])} {r['stock']:.1f}{r['stock_flag']} ({r['stock'] - float(r['official']['value']):+.1f}"
                     + (", BF16 run" if r["stock_src"] == "bf16" else "") + ")")
    which = "the official FP8 checkpoint, no adapter" + ("; BF16 run: the BF16 snapshot, while the FP8 pass's run of that benchmark is still in progress" if bf16_run else "")
    return (f"Not drawn{where}: the unmodified stock model measured here under the same protocol ({which}) scores " + "; ".join(parts)
            + " -- in parentheses its difference to Qwen's figure, the protocol gap, which every adapter bar carries; an adapter's own effect is its bar minus the stock figure.")


def official_groups(data: Dict[str, Any], family: str) -> List[Dict[str, Any]]:
    """One group per benchmark the comparison charts draw (chart_rows: the rows outside CHART_OMIT_SUITES): the family's four adapter arms
    and Qwen's published figure (keys t2 / cd2 / t3 / cd3 / published; the group's reference is the published figure).  No bar for the stock
    measured here (author's order of 2026-12-06 ≈ 22:40 UTC): stock_note() states its figures.  A cell the FP8 pass has not produced yet is
    None and draws as pending."""
    groups = []
    for r in chart_rows(data):
        lab, sub = OFFICIAL_GROUP.get(r["suite"], (_short(r["label"]), ""))
        f = r["families"][family]
        groups.append({"label": lab, "sub": sub, "values": {"published": float(r["official"]["value"]), **f["values"]}, "flags": dict(f["flags"]),
                       "deltas_vs": "published"})
    return groups


def mixed_reading(official: Dict[str, Any], hub: Dict[str, Any]) -> Dict[str, Any]:
    """The reading of the two published tables against the stock model measured here (author's direction of 2026-12-07: the moral of the post
    is that the results are mixed): every adapter cell's difference to the stock -- in the comparison the stock measured here (the adapter's own
    effect, the protocol gap cancelled), in the strict table the stock FP8 release -- counted as above, below or level; the range of the strict
    6-suite macro's moves across the adapter columns; the largest single moves; and the arms, if any, above or below the stock on every row.
    A pending cell is counted as pending and left out."""
    by_arm: Dict[str, List[float]] = {}
    pending = 0
    for r in official["rows"]:
        for family, (_flab, _stock, *arm_tags) in HUB_FAMILIES.items():
            vals = r["families"].get(family, {}).get("values", {})
            for key, tag in zip(SERIES_KEYS[1:], arm_tags):
                v = vals.get(key)
                if v is None or r["stock"] is None:
                    pending += 1
                    continue
                by_arm.setdefault(tag, []).append(v - r["stock"])
    for r in hub["rows"]:
        st = r["pct"].get("stock_fp8")
        for arm, _lab, _fam, base in HUB_COLS:
            if base is None:
                continue
            v = r["pct"].get(arm)
            if v is None or st is None:
                pending += 1
                continue
            by_arm.setdefault(arm, []).append(v - st)
    eps = 1e-9
    moves = [d for ds in by_arm.values() for d in ds]
    st_macro = hub["macro"].get("stock_fp8")
    macro_moves = [hub["macro"][arm] - st_macro for arm, _l, _f, base in HUB_COLS
                   if base is not None and hub["macro"].get(arm) is not None and st_macro is not None]
    signs = [round(d, 1) for d in moves]                      # the sign is read at the tables' own precision: a 0.04 difference is level, not above
    return {"up": sum(s > eps for s in signs), "down": sum(s < -eps for s in signs), "level": sum(abs(s) <= eps for s in signs),
            "n": len(moves), "pending": pending, "max_up": max(moves, default=None), "max_down": min(moves, default=None),
            "macro_lo": min(macro_moves, default=None), "macro_hi": max(macro_moves, default=None), "n_macro": len(macro_moves),
            "always_up": [a for a, ds in by_arm.items() if ds and all(round(d, 1) > eps for d in ds)],
            "always_down": [a for a, ds in by_arm.items() if ds and all(round(d, 1) < -eps for d in ds)]}


def mixed_sentence(official: Dict[str, Any], hub: Dict[str, Any], *, style: str = "markdown") -> str:
    """The reading of mixed_reading() as one paragraph: style "markdown" (bold lead, for RESULTS.md and the launch tables), "plain" (for the
    thread and the blurb) or "short" (one line, for the cards' subtitles)."""
    m = mixed_reading(official, hub)
    labels = {arm: lab for arm, lab, _f, _b in HUB_COLS}
    lab = lambda arms: ", ".join(labels.get(a, a) for a in arms)   # noqa: E731
    macro = f"the strict 6-suite macro moves between {m['macro_lo']:+.1f} and {m['macro_hi']:+.1f} points across the {m['n_macro']} adapter columns" if m["n_macro"] else ""
    pend = "" if not m["pending"] else (f" {m['pending']} pending cell is left out of the count." if m["pending"] == 1 else f" {m['pending']} pending cells are left out of the count.")
    if style == "short":
        return (f"Mixed result: of {m['n']} adapter cells, {m['up']} above the stock model measured here, {m['down']} below, {m['level']} level"
                + (f"; strict macro {m['macro_lo']:+.1f} to {m['macro_hi']:+.1f} points" if m["n_macro"] else "") + "; one run per cell"
                + (f"; {m['pending']} pending" if m["pending"] else ""))
    if not m["always_up"] and not m["always_down"]:
        cons = "no arm is above the stock on every row and none is below it on every row"
    else:
        cons = "; ".join(p for p in [f"above the stock on every row: {lab(m['always_up'])}" if m["always_up"] else "",
                                     f"below it on every row: {lab(m['always_down'])}" if m["always_down"] else ""] if p)
    lead = "**Reading: the results are mixed.**" if style == "markdown" else "The moral: the results are mixed."
    big = f"the largest single moves are {m['max_up']:+.1f} and {m['max_down']:+.1f} points" if m["n"] else ""
    return (f"{lead} Of the {m['n']} adapter cells in these two tables, {m['up']} land above the stock model measured here, {m['down']} below it and "
            f"{m['level']} level with it (in the comparison the adapter's own effect, its cell minus the stock's, so the protocol gap cancels; in the strict table "
            f"the difference to the stock FP8 release); " + "; ".join(p for p in [macro, big] if p) + f"; each cell is one run; and {cons}. "
            "Running the core layers two or three times per token with these adapters neither clearly helps nor clearly hurts the scores measured here." + pend)


def official_markdown(data: Dict[str, Any], *, launch: bool = False) -> str:
    """The comparison against Qwen's published figures as a markdown table with its notes, from official_comparison_data().  launch=True
    is the launch kit's table (author's order of 2026-12-06 ≈ 22:40 UTC): only the benchmarks the graphs draw (chart_rows) and no stock
    column -- the stock figures stand in its notes as the protocol gap; the full comparison stays in RESULTS.md."""
    src = data["source"]
    rows_in = chart_rows(data) if launch else data["rows"]
    head = (["benchmark", "Qwen's published figure (reference)"] + ([] if launch else ["stock, measured here"])
            + [f"{HUB_FAMILIES[fam][0]} {lab}" for fam in ("bf16", "fp8") for lab in ("2x", "3x", "2x + LoopCD", "3x + LoopCD")])
    rows = []
    for r in rows_in:
        o = r["official"]
        pub = f"**{o['value']:.1f}**" + (f" ({o['label']})" if o["label"] != _short(r["label"]) else "")
        ref = float(o["value"])                                              # the reference of every difference: Qwen's figure
        st = "pending" if r["stock"] is None else f"{r['stock']:.1f}{r['stock_flag']} ({r['stock'] - ref:+.1f}" + (", BF16 run" if r["stock_src"] == "bf16" else "") + ")"
        cells = [pub] + ([] if launch else [st])
        for fam in ("bf16", "fp8"):
            f = r["families"][fam]
            for k in ("t2", "t3", "cd2", "cd3"):
                v = f["values"].get(k)
                if v is None:
                    cells.append("pending")
                else:
                    cells.append(f"{v:.1f}{f['flags'].get(k, '')} ({v - ref:+.1f})")
        rows.append([r["label"]] + cells)
    table = md_table(head, rows, ["---"] + ["---:"] * (len(head) - 1))
    hb = next((r for r in data["rows"] if r["suite"] == "healthbench_professional"), None)
    sg = ""
    if hb is not None and any(v is not None for v in hb["second"].values()):
        sg = (" (under the official judge model, GPT-5.4 low -- this study's second grader on the same public template -- the stock model scores "
              + " / ".join(f"{v:.1f} {lab}" for v, lab in ((hb["second"]["bf16"], "BF16"), (hb["second"]["fp8"], "FP8")) if v is not None) + ")")
    stocks = "; ".join(f"{_short(r['label'])} {_stocks(r)}" for r in data["rows"])
    n_not = sum(1 for o in data["all"] if o["suite"] is None)
    provenance = (f"**Qwen's published figure**: Qwen4-35B-A3B's score in the benchmark chart of its model card ({src['card']}, snapshot `{src['snapshot'][:12]}`; the chart "
                  f"image {src['chart']}, read {src['read']}; the FP8 checkpoint's card embeds the same chart). The card states neither the precision of the evaluated "
                  "checkpoint nor the harness, sampling or output budget behind the figures, and cites AutomationBench-AA from Artificial Analysis: these figures are "
                  "Qwen's, not measurements of this study, and they are transcribed, not re-run. ")
    gap_intro = "The gap between a published figure and the stock measured here is the difference between the two protocols, not a property of the adapters: "
    gap_three = ("GPQA is published as \"GPQA\" and run here as GPQA Diamond (198 questions, thinking xhigh, "
                 f"32,768-token cap, the final answer read by {JUDGE_LABEL}); HealthBench Professional is the public set (525 conversations) graded here by {JUDGE_LABEL} on the "
                 f"simple-evals rubric template, thinking high, 16,384-token cap{sg}; AutomationBench-AA is Artificial Analysis's private variant, this study ran the public "
                 "set (600 tasks in 6 domains, `api` toolset, step cap 50)")
    gap_agentic = ("; Terminal-Bench 4.1 is published from Artificial Analysis's run and run here on the same 66 tasks "
                   "(terminal-bench@4.1.0 through Harbor, the sandboxes on Modal) with the Terminus 2 agent, 3 attempts per task averaged per task then across tasks -- Artificial "
                   "Analysis's protocol, whose methodology page states the three-attempt average but names no agent for 4.1 -- reasoning xhigh, one 65,536-token context per trial with the agent's context summarisation off (a trial that fills the window is graded as it stands); "
                   "DeepSWE v1.1 is run here on the same 113 tasks (datacurve/deep-swe-1-1 through Pier, Datacurve's Harbor fork and the harness behind the public "
                   "leaderboard, the sandboxes on Modal) with mini-swe-agent 2.4.6, one attempt per task (the leaderboard's pass@1), reasoning xhigh, one 65,536-token context per trial (the agent has no summarisation) "
                   "-- the card names no source for its DeepSWE figure and the model is not on the public leaderboard, so the protocol behind the published figure is unknown")
    if not any(r["suite"] in AGENTIC_SUITES for r in data["rows"]):
        gap_agentic = ""                                                  # the agentic rows are withheld (WITHHELD_SUITES)
    withheld_labels = [OFFICIAL_BY_SUITE[s]["label"] for s in WITHHELD_SUITES if s in OFFICIAL_BY_SUITE]
    withheld_txt = ("" if not withheld_labels else
                    f", as are the {NUM_WORDS.get(len(withheld_labels), str(len(withheld_labels)))} whose runs the author stopped unfinished (2026-12-06 23:23 UTC) and whose rows are withheld from this "
                    f"document for now ({', '.join(withheld_labels)}; author's order of 2026-12-06 ≈ 23:00 UTC)")
    adapters = ("**The adapter columns** are the full-protocol scores of this study's adapters (pinned grader) "
                "served in BF16 and in FP8 -- 2x / 3x: one adapter per depth, trained and served at that depth; + LoopCD: the same adapters with inference-time "
                "LoopCD-Hidden -- and in parentheses the difference to Qwen's published figure, the reference of this comparison (author's order of 2026-12-06 ≈ 11:05 UTC). ")
    flags = "`*`: regex-read score, the LLM read is pending; `⚠`: partial run; `pending`: not run or not graded yet. "
    if launch:
        notes = (provenance + adapters + stock_note(data) + " " + gap_intro + gap_three + ". " + flags
                 + ("The full comparison -- the stock column and the two agentic suites, Terminal-Bench 4.1 and DeepSWE v1.1, which the graphs do not draw (author's order of "
                    "2026-12-06 ≈ 22:40 UTC) -- is the headline table of results/RESULTS.md." if any(r["suite"] in AGENTIC_SUITES for r in data["rows"]) else
                    "The full comparison, with the stock column, is the headline table of results/RESULTS.md."))
    else:
        notes = (provenance + "**stock, measured here**: the unmodified stock model under this study's own "
                 "protocol -- the official FP8 checkpoint `Qwen/Qwen4-35B-A3B-FP8` (the baseline of the strict table below), or, flagged `BF16 run`, the BF16 snapshot "
                 f"while the FP8 pass's run of a benchmark is still in progress; both snapshots: {stocks} (BF16 / FP8); in parentheses its difference to Qwen's figure. "
                 + gap_intro + gap_three + gap_agentic + ". " + adapters
                 + "That figure comes from Qwen's own harness, so every difference carries the protocol gap printed in the stock column; an adapter's own effect is its cell "
                 "minus the stock cell. " + flags
                 + f"The {NUM_WORDS.get(n_not, str(n_not))} benchmarks of the card's chart that this study "
                 "did not run are listed with their published figures under \"Benchmarks deliberately not run\"" + withheld_txt + ". The chart `chart.png` draws this table "
                 "without the stock column (author's order of 2026-12-06 ≈ 22:40 UTC; the two agentic suites, when reported, are drawn in no chart): one panel per serving "
                 "precision of the adapters, the dashed bar Qwen's figure, the reference, the difference above every adapter bar to that figure, and the stock figures in "
                 "the chart's notes as the protocol gap.")
    return table + "\n\n" + notes + "\n"


def official_in_protocol_table(data: Dict[str, Any]) -> str:
    """The line under the full-protocol table: Qwen's published figures for its benchmarks beside this study's stock."""
    parts = [f"{r['official']['label']} {r['official']['value']:.1f} (this study's stock on {_short(r['label'])}: {_stocks(r)})" for r in data["rows"]]
    return (f"Qwen's published figures for the benchmarks of this table that the model card's chart reports (read {data['source']['read']}; Qwen's own harness, "
            "not this protocol): " + "; ".join(parts) + ". The headline table sets them beside the adapters; the charts draw them as a dashed bar.\n")


def published_figures_markdown(data: Dict[str, Any]) -> str:
    """Qwen's published figures for the benchmarks of the card's chart that this study did not run, for the record (the not-run section) --
    and, with a note, those of the suites withheld from the document (WITHHELD_SUITES; their runs stopped unfinished on the author's order, 2026-12-06 23:23 UTC)."""
    src = data["source"]
    items, n_withheld = [], 0
    for o in data["all"]:
        unit = " " + o["unit"] if o["unit"] != "%" else ""
        if o["suite"] is None:
            items.append(f"{o['label']} {o['value']:g}{unit}" + (f" ({o['note']})" if o["note"] else ""))
        elif o["suite"] in WITHHELD_SUITES:
            n_withheld += 1
            items.append(f"{o['label']} {o['value']:g}{unit} (run here from 2026-12-06 with the sandboxes on Modal until the author stopped both suites unfinished at 23:23 UTC; its row is withheld from this document, "
                         "author's order of 2026-12-06 ≈ 23:00 UTC)")
    ran = [OFFICIAL_GROUP.get(s, (_short(l), ""))[0] for s, l, _n in CHART_BENCHMARKS if s in OFFICIAL_BY_SUITE]   # in the order of the comparison's rows
    none_txt = "this study ran none of them" + (f", except the {NUM_WORDS.get(n_withheld, str(n_withheld))} marked withheld, whose runs were stopped unfinished" if n_withheld else "")
    return (f"Qwen's published figures for these benchmarks, for the record (the chart of the Qwen/Qwen4-35B-A3B model card, read {src['read']}; {none_txt}): "
            + "; ".join(items) + f". The {NUM_WORDS.get(len(ran), str(len(ran)))} benchmarks of that chart that this study did run ({', '.join(ran)}) are "
            "compared with their published figures in the headline table.")


def build_official_chart_svg(data: Dict[str, Any], *, title: str, subtitle: str, footer_left: str, footer_right: str, notes: Tuple[str, ...],
                             families: Tuple[str, ...] = ("bf16", "fp8"), captions: bool = True, width: int = 1400, **kw: Any) -> str:
    """The comparison against Qwen's published figures as grouped bars: one panel per serving precision of the adapters, five bars per
    benchmark (looped 2 passes, 2 passes + LoopCD, looped 3 passes, 3 passes + LoopCD, Qwen's figure dashed) on the benchmarks the graphs
    draw (official_groups: CHART_OMIT_SUITES left out, no stock bar), the difference to Qwen's figure above every adapter bar (official_groups
    sets the reference).  kw goes to grouped_bars_svg (height, plot_h, title_size)."""
    panels = [{"title": OFFICIAL_PANEL[f][0] if captions else "", "sub": OFFICIAL_PANEL[f][1] if captions else "", "groups": official_groups(data, f)} for f in families]
    return grouped_bars_svg(panels, hero_series(stock=False) + [published_series()], deltas_vs="published", width=width, title=title,
                            subtitle=subtitle, notes=notes, footer_left=footer_left, footer_right=footer_right, **kw)


def render_official_chart(data: Dict[str, Any], out_svg: Path, out_png: Path, *, demo: bool = False) -> None:
    """results/chart.png: the comparison against Qwen's published figures (the Hub card's hero chart)."""
    src = data["source"]
    svg = build_official_chart_svg(
        data,
        title="Looped Qwen4-35B-A3B against Qwen's published figures: the model card's benchmarks this study ran" + (" (demo layout, synthetic numbers)" if demo else ""),
        subtitle=f"Qwen4-35B-A3B's published scores (its model card's chart, read {src['read']}) beside this study's runs of "
                 + ", ".join(OFFICIAL_GROUP.get(r["suite"], (_short(r["label"]), ""))[0] for r in chart_rows(data))
                 + " under the adapters' own protocol: the adapters at 2 and 3 passes, with and without LoopCD, served in BF16 and in FP8 · one run per cell",
        notes=("Dashed bar: Qwen's published figure, the reference of this chart (Qwen's own harness; the card states neither precision nor budget). Above every adapter bar: its "
               "difference to that figure, in points. " + stock_note(data),
               f"Protocol here: GPQA = GPQA Diamond, 198 questions, thinking xhigh, 32k cap, final answer read by {JUDGE_SHORT}; † HealthBench Professional: 525 public "
               f"conversations, simple-evals rubric template graded by {JUDGE_SHORT} (non-official grader), thinking high, 16k cap; ‡ AutomationBench: the public set, "
               "not the AA variant Qwen cites. * regex-read score (LLM read pending) · ⚠ partial run · pending: not graded yet."),
        footer_left=PROTOCOL_FOOTER, footer_right=f"results/RESULTS.md · commit {git_rev()}", plot_h=250,
    )
    svg_to_png(svg, out_svg, out_png)


def build_card_svg(official: Dict[str, Any], hub: Dict[str, Any], family: str, *, title: str, subtitle: str, footer_left: str, footer_right: str,
                   notes: Tuple[str, ...], width: int = 1600, height: int = 900, **kw: Any) -> str:
    """A 16:9 summary card of one serving precision: the comparison against Qwen's published figures on top (the four adapter arms and,
    dashed, Qwen's figure, its reference; no stock bar), the strict six-suite comparison below (every arm against the stock FP8 release
    measured here, drawn there), one legend."""
    panels = [{"title": CARD_PANELS["official"][0], "sub": CARD_PANELS["official"][1], "groups": official_groups(official, family)},
              {"title": CARD_PANELS["strict"][0], "sub": CARD_PANELS["strict"][1], "groups": hub_chart_groups(hub, family)}]
    return grouped_bars_svg(panels, hero_series(stock_label=OFFICIAL_STOCK_LABEL) + [published_series()], deltas_vs="stock", width=width, height=height,
                            title=title, subtitle=subtitle, notes=notes, footer_left=footer_left, footer_right=footer_right, **kw)


def hub_demo_data(rng) -> Dict[str, Any]:
    """Synthetic data in hub_table_data()'s shape for --demo-layout (never for the real chart)."""
    sys.path.insert(0, str(ROOT / "bench"))
    from strict_rule import THINK_CAP  # noqa: E402

    rows = []
    for key, lab, n in HUB_ROWS:
        base = int(round(n * rng.uniform(0.45, 0.9)))
        cells = {}
        for i, (arm, _l, _k, _b) in enumerate(HUB_COLS):
            cells[arm] = None if (i == len(HUB_COLS) - 1 and key == "hard33") else (min(n, max(0, base + int(round(rng.uniform(-0.12, 0.2) * n)))), n)
        rows.append({"key": key, "label": lab, "n": n, "cells": cells, "pct": {a: (None if c is None else 100.0 * c[0] / c[1]) for a, c in cells.items()}})
    macro = {a: (None if any(r["pct"][a] is None for r in rows) else sum(r["pct"][a] for r in rows) / len(rows)) for a, _l, _k, _b in HUB_COLS}
    return {"rows": rows, "macro": macro, "pending": ["demo"], "raw": [], "cap": THINK_CAP, "cols": HUB_COLS, "stock_bf16": {"rows": {k: None for k, _l, _n in HUB_ROWS}, "macro": None}}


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
    ap.add_argument("--data", default="/dev/shm/data/self_distill")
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
    loopcd_arms = [t for t, *_ in LOOPCD_ARMS]
    glm_arms = [t for t, *_ in GLM_ARMS]
    abl_arms = [t for t, *_ in ABLATION_ARMS]
    fp8_arms = [t for t, *_ in FP8_ARMS]
    summaries, problems = load_summaries(bench, arms, quiet_skip=loopcd_arms + glm_arms + abl_arms + fp8_arms)
    second, second_problems = load_second_grader(bench, arms)
    problems.extend(second_problems)
    for (suite, arm), s in sorted(summaries.items()):   # the three main arms always run with LoopCD off
        if float(s.get("cd_omega") or 0.0) != 0.0:
            problems.append(f"`{suite}` / `{arm}`: summary records cd_omega={s.get('cd_omega')} (the main arms run with LoopCD off)")
    lc, lc_problems = load_summaries(bench, loopcd_arms, quiet_skip=arms + glm_arms + abl_arms + fp8_arms)
    lc_second, lc_second_problems = load_second_grader(bench, loopcd_arms)
    lc_problems.extend(lc_second_problems)
    lc_problems.extend(check_loopcd_summaries(summaries, lc))
    glm, glm_problems = load_summaries(bench, glm_arms, quiet_skip=arms + loopcd_arms + abl_arms + fp8_arms)
    glm_second, glm_second_problems = load_second_grader(bench, glm_arms)
    glm_problems.extend(glm_second_problems)
    glm_problems.extend(check_glm_summaries(glm, runs))
    abl, abl_problems = load_summaries(bench, abl_arms, quiet_skip=arms + loopcd_arms + glm_arms + fp8_arms)
    abl_second, abl_second_problems = load_second_grader(bench, abl_arms)
    abl_problems.extend(abl_second_problems)
    abl_problems.extend(check_ablation_summaries(summaries, abl))
    fp8, fp8_problems = load_summaries(bench, fp8_arms, quiet_skip=arms + loopcd_arms + glm_arms + abl_arms)
    strict_md, strict_problems, strict_raw = strict_rescore_section(bench)
    hub_data = hub_table_data(bench)
    hub_md, hub_problems = hub_headline_markdown(hub_data), hub_data["pending"]
    strict_raw = strict_raw + [f for f in hub_data["raw"] if f not in strict_raw]
    problems = problems + hub_problems
    fp8_second, fp8_second_problems = load_second_grader(bench, fp8_arms)
    fp8_problems.extend(fp8_second_problems)
    bf16_all = {**summaries, **lc, **glm, **abl}            # every BF16 arm, the FP8 arms' counterparts
    bf16_second_all = {**second, **lc_second, **glm_second, **abl_second}
    fp8_problems.extend(check_fp8_summaries(fp8, bf16_all))
    official = official_comparison_data({**summaries, **lc}, fp8, second, fp8_second)   # against Qwen's published figures (the model card's chart)
    official_md = official_markdown(official)
    chart_rows, ref_rows = benchmark_rows(summaries)
    all_rows = chart_rows + ref_rows

    if args.demo_layout:
        import random

        rng = random.Random(0)
        demo: Dict[Tuple[str, str], dict] = {}
        for suite, _l, _n in all_rows:
            base = rng.uniform(35, 92)
            for a in arms + loopcd_arms:
                demo[(suite, a)] = {"suite": suite, "arm": a, "acc_pct": round(min(100.0, base + rng.uniform(-6, 6)), 2), "_llm": {},
                                    "mean_tokens": round(rng.uniform(300, 30000), 1), "n": EXPECTED_N.get(suite, 100), "_path": "demo", "_complete": True}
        render_protocol_chart(all_rows, demo, out / "chart_demo.svg", out / "chart_demo.png", demo=True)
        render_hub_chart(hub_demo_data(rng), out / "chart_demo_published.svg", out / "chart_demo_published.png", demo=True)
        print(f"[results] demo layouts written to {out / 'chart_demo.png'} and {out / 'chart_demo_published.png'} (synthetic numbers; no RESULTS.md, chart.png untouched)")
        return

    # ---- raw copies (summaries, LLM grade summaries, training logs, judge summaries, manifests, parity)
    raw = out / "raw"
    for (suite, arm), s in sorted(summaries.items()):
        dst = raw / arm / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
        if s.get("_llm_path"):
            shutil.copy2(s["_llm_path"], dst.parent / Path(s["_llm_path"]).name)
    for (suite, arm), s in sorted(second.items()):
        dst = raw / arm / f"second_grader_{SECOND_GRADER}" / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
    for (suite, arm), s in sorted(lc.items()):
        dst = raw / arm / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
        if s.get("_llm_path"):
            shutil.copy2(s["_llm_path"], dst.parent / Path(s["_llm_path"]).name)
    for (suite, arm), s in sorted(lc_second.items()):
        dst = raw / arm / f"second_grader_{SECOND_GRADER}" / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
    for (suite, arm), s in sorted(glm.items()):
        dst = raw / arm / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
        if s.get("_llm_path"):
            shutil.copy2(s["_llm_path"], dst.parent / Path(s["_llm_path"]).name)
    for (suite, arm), s in sorted(glm_second.items()):
        dst = raw / arm / f"second_grader_{SECOND_GRADER}" / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
    for (suite, arm), s in sorted(abl.items()):
        dst = raw / arm / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
        if s.get("_llm_path"):
            shutil.copy2(s["_llm_path"], dst.parent / Path(s["_llm_path"]).name)
    for (suite, arm), s in sorted(abl_second.items()):
        dst = raw / arm / f"second_grader_{SECOND_GRADER}" / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
    for (suite, arm), s in sorted(fp8.items()):
        dst = raw / arm / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
        if s.get("_llm_path"):
            shutil.copy2(s["_llm_path"], dst.parent / Path(s["_llm_path"]).name)
    for (suite, arm), s in sorted(fp8_second.items()):
        dst = raw / arm / f"second_grader_{SECOND_GRADER}" / Path(s["_path"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["_path"], dst)
    for src in strict_raw:   # the strict re-scoring JSONs (the published table's cells)
        dst = raw / STRICT_DIR / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    for src in sorted((bench / "decode_profile").glob("decode_profile_*.json")) + [bench / "_smoke_ablation" / "ablation_smoke.json"]:
        if src.is_file():
            (raw / "decode_profile").mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, raw / "decode_profile" / src.name)
    # Superseded measurements travel with the raw artefacts for the audit trail but are never read for the tables: the
    # first decode-profile pass (before the profiler's untimed warm-up) and the failed first ablation smoke.
    for src in sorted((bench / "decode_profile" / "_superseded").glob("*.json")):
        (raw / "decode_profile" / "_superseded").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, raw / "decode_profile" / "_superseded" / src.name)
    for src in sorted((bench / "_smoke_ablation").glob("ablation_smoke.failed_*.json")):
        (raw / "decode_profile").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, raw / "decode_profile" / src.name)
    for adapter, _lab in ADAPTERS + [(GLM_ADAPTER[t], lab) for t, lab, *_ in GLM_ARMS]:
        sd = runs / adapter
        if not sd.is_dir():
            continue
        for src in [sd / "metrics.jsonl", sd / "launch_command.txt"] + sorted(sd.glob("ckpt_*.json")):
            if src.is_file():
                dst = raw / "training" / adapter / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    for src in [data / "manifest.json", data / "rows_summary.json", data / "anchors_summary.json", Path(args.teacher_dir) / "manifest.json"]:
        if src and Path(src).is_file():
            (raw / "data").mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, raw / "data" / Path(src).name)
    if parity.is_dir():
        for extra in sorted(parity.glob("*.json")):
            if not re.search(r"_(loop_t[23]|glm_t2)(_fp8)?\.json$", extra.name):   # only the study's own adapters' probes
                continue
            if extra.name.startswith("summary_") or extra.name.startswith("vllm_"):   # the torch_*.json files carry the token ids (large); summaries + vllm per-item NLLs suffice
                (raw / "parity").mkdir(parents=True, exist_ok=True)
                shutil.copy2(extra, raw / "parity" / extra.name)

    render_protocol_chart(all_rows, {**summaries, **lc}, out / "chart_full_protocol.svg", out / "chart_full_protocol.png")          # this study's own protocol, 12 benchmarks x the five BF16 arms
    render_protocol_chart(all_rows, fp8, out / "chart_full_protocol_fp8.svg", out / "chart_full_protocol_fp8.png", family="fp8")   # the same five arms served from the FP8 checkpoint (pending cells marked)
    render_other_arms_chart(all_rows, {**summaries, **glm, **abl, **fp8}, out / "chart_full_protocol_other_arms.svg", out / "chart_full_protocol_other_arms.png")   # GLM-style adapter + ablations vs stock, both families
    render_official_chart(official, out / "chart.svg", out / "chart.png")                                                            # against Qwen's published figures (the Hub card's hero chart)
    render_hub_chart(hub_data, out / "chart_strict.svg", out / "chart_strict.png")                                                   # the strict six-suite table as a chart
    for stale in ("chart_fp8.svg", "chart_fp8.png"):                                                                                 # superseded: chart_strict.png carries the FP8 family itself
        (out / stale).unlink(missing_ok=True)

    # ---- markdown
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    md: List[str] = []
    md.append("# Looped Qwen4-35B-A3B: stock / 2x / 3x open-channel loop adapters — results\n")
    md.append(f"Generated {now} by `scripts/make_results.py` at commit `{git_rev()}` from the summaries under `{bench}` (copies in `results/raw/`). "
              f"Model: `Qwen/Qwen4-35B-A3B` (BF16, 40 layers; prelude 0-11 once, core 12-27 looped T times, coda 28-39 once); the FP8 serving pass section "
              "serves every arm from `Qwen/Qwen4-35B-A3B-FP8` with the same adapters. "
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
    md.append("\n`stock` is the base model, served by vLLM's own Qwen4 implementation (a zero adapter at T=1 is the stock network; the parity section "
              "checks the plugin's T=1 path against it). `loop_t2` and `loop_t3` are **separate adapters**, each trained at a single depth (every step at "
              "T=2, respectively T=3) with the recipe recorded in the vendored code on the same self-distilled data and served at that depth. The base weights are "
              "untouched and no LoRA is trained, so every arm-vs-stock difference is the effect of the trained recurrence (workspace entry + four "
              "cross-pass mixers at L15/19/23/27) at that depth. One vLLM engine per topology; LoopCD omega 0.0 for these three arms (plain T-pass "
              "refinement, what was trained); the LoopCD arms, the same adapters with inference-time LoopCD-Hidden on, have a section of their own below, "
              "and so does the GLM-5.4-style arm, a separately trained adapter of a different recurrence (plain recurrence with damp gates and trained LoRA, "
              "the plugin's `residual_refine` mode). The Rapid-MLX ablation section runs two inference-time lesions of the stock model (PLE table knocked out; "
              "QSA budget raised to 8,192 tokens) and a batch-1 decode profile of every topology. The FP8 serving pass section repeats every arm on the official "
              "FP8 checkpoint with the same adapters (nothing retrained) beside its BF16 run.\n")

    md.append("## Headline table (the published comparison)\n")
    md.append("### Against Qwen's published figures: the benchmarks of the model card's chart that this study reports (%)\n")
    md.append("![results chart: against Qwen's published figures](chart.png)\n")
    md.append(official_md)
    md.append("")
    md.append("### Strict scoring on six public suites the model card does not report (stock measured here, %)\n")
    md.append("![strict-scoring chart](chart_strict.png)\n")
    md.append(hub_md)
    md.append("")
    md.append(mixed_sentence(official, hub_data) + "\n")   # the reading of both tables (author's direction of 2026-12-07)
    md.append("")
    md.append("## Full-protocol table (accuracy / score, %)\n")
    md.append("![full-protocol chart](chart_full_protocol.png)\n")
    head = ["benchmark", "protocol"] + [lab for _a, lab in ARMS] + ["Δ 2x−stock", "Δ 3x−stock", "Δ 3x−2x"]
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

        rows.append([label, note] + cells + [d("loop_t2", "stock"), d("loop_t3", "stock"), d("loop_t3", "loop_t2")])
    md.append(md_table(head, rows, ["---", "---"] + ["---:"] * (len(head) - 2)))
    md.append(f"\nGPQA Diamond, MMLU-Pro and AIME: the score is the accuracy of the **final answer read off by {JUDGE_LABEL}** (extraction only, exact match "
              "with the gold key; a completion whose `<think>` never closes has no answer); the regex scorer's accuracy and the agreement between the two "
              "readers are in the like-for-like section. \"(regex)\" marks a cell whose LLM grade was missing at render time. "
              f"† HealthBench Professional: non-official grader — {JUDGE_LABEL} answers the simple-evals rubric template verbatim, one call per rubric item "
              "(official grader: GPT-5.4 low, internal implementation); paired across arms, not comparable with the published chart. "
              "‡ AutomationBench: public Zapier set (6 domains × 100 tasks, `api` toolset, step cap 50, `reasoning_effort=xhigh`), not the private "
              "AutomationBench-AA variant; the harness sends no seed, so its sampling is unpaired across arms, unlike the offline suites (seed 42+i per item). "
              "Code suites are scored by execution in the grader sandbox. Reference-suite rows follow the vendored `vllm_eval_uncapped` full-external protocol "
              "(thinking suites at `reasoning_effort=xhigh` with the protocol's cap, direct suites greedy at 2k). ⚠ marks a summary that does not cover the full suite.\n")
    md.append(official_in_protocol_table(official))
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
            if suite in AGENTIC_SUITES:
                cells.append(len_cell(s, suite))
                continue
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
              "length cap; its 65,536-token context is the only cap."
              + (" Terminal-Bench and DeepSWE cells are mean output tokens per trial (whole episode) and the number of trials that ended without a reward "
                 "(excluded from the mean); their 65,536-token context is the only cap: neither agent summarises, so a trial that fills it ends there, graded as it stands."
                 if any(s in AGENTIC_SUITES for s, _l, _n in all_rows) else "") + "\n")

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
    for suite, head, desc in (("terminal_bench_4_1", "Terminal-Bench 4.1", "a trial = one attempt at one task; the score is the mean reward over graded trials, the per-task mean beside it"),
                              ("deepswe_1_1", "DeepSWE v1.1", "one attempt per task; pass@1 = the mean reward over graded trials, its 95% Wilson interval beside it")):
        if suite in WITHHELD_SUITES:
            continue
        ag_ = [(a, summaries.get((suite, a))) for a in arms]
        if not any(s for _a, s in ag_):
            continue
        rows = [[lab, str(s.get("n")), str(s.get("n_trials")), str(s.get("n_valid")), str(s.get("n_errors")), str(s.get("n_agent_timeouts", "—")),
                 str(s.get("n_context_wall", "—")), str(s.get("resolved")),
                 fmt(s.get("acc_pct")), fmt(s.get("acc_pct_task_mean")), ("–".join(f"{x:.1f}" for x in s["ci95_pct"]) if s.get("ci95_pct") else "—"),
                 str(s.get("mean_agent_seconds", "—")), str(s.get("mean_output_tokens", "—")), str(s.get("concurrency", "—"))]
                for (a, lab), (_a2, s) in zip(ARMS, ag_) if s]
        md.append(f"{head} ({desc}; a trial whose agent timed out or exited non-zero is verified and graded; errored = ended without a reward; "
                  "context wall = ended at the 65,536-token window, graded as it stands):\n")
        md.append(md_table(["arm", "tasks", "trials", "graded", "errored", "agent timeouts", "context wall", "resolved", "mean reward %", "per-task mean %", "95% CI",
                            "mean agent s", "mean output tokens", "concurrency"], rows, ["---"] + ["---:"] * 13))
        md.append("")
        h = next((s.get("harness") for _a, s in ag_ if s and s.get("harness")), None)
        if h:
            md.append(f"Harness: {h}. " + next((s.get("protocol") for _a, s in ag_ if s and s.get("protocol")), "") + "\n")

    md.append("## Training\n")
    md.append(training_section(runs, logs))
    md.append("")
    md.append("## Data\n")
    md.append(data_section(data, Path(args.teacher_dir)))
    md.append("")
    md.append("## Like-for-like evidence\n")
    md.append(parity_section(bench, parity, runs, summaries, arms))
    md.append("")
    md.append(f"## Second grader ({SG['label']})\n")
    md.append(second_grader_section(summaries, second, bench, arms))
    md.append("")
    md.append("## LoopCD arms (inference-time LoopCD-Hidden on the trained adapters)\n")
    md.append(loopcd_section(summaries, lc, second, lc_second, all_rows, logs, lc_problems))
    md.append("")
    md.append("## GLM-5.4-style arm (plain recurrence with damp gates and LoRA, trained separately)\n")
    md.append("![full-protocol chart: the GLM-style adapter and the Rapid-MLX ablations vs stock](chart_full_protocol_other_arms.png)\n")
    md.append(glm_section(summaries, glm, second, glm_second, all_rows, logs, runs, parity, glm_problems))
    md.append("")
    md.append("## Rapid-MLX ablation (PLE table knocked out, QSA budget 8,192; batch-1 decode profile)\n")
    md.append(ablation_section(summaries, abl, second, abl_second, all_rows, logs, bench, abl_problems))
    md.append("")
    md.append("## FP8 serving pass (every arm served from the official FP8 checkpoint with the same adapters)\n")
    md.append("![full-protocol chart on FP8](chart_full_protocol_fp8.png)\n")
    md.append(fp8_section(bf16_all, fp8, bf16_second_all, fp8_second, all_rows, logs, bench, parity, fp8_problems))
    md.append("")
    md.append(f"## Strict scoring: every reference-suite output under a {hub_data['cap']:,}-token budget, stop-only, and the two fixed LiveCodeBench subsets\n")
    md.append(strict_md)
    if strict_problems:
        md.append("⚠ " + "\n⚠ ".join(strict_problems) + "\n")
    md.append("")
    md.append("## Protocol\n")
    md.append("* Sampling follows the Qwen4-35B-A3B model card: thinking mode temperature 1.0 / top_p 0.95 / top_k 20; direct (non-thinking) mode "
              "temperature 0.7 / top_p 0.80 / top_k 20 / presence 1.5; reference suites use the vendored suite's own temperature (greedy for direct suites). "
              "Caps: GPQA 32,768 new tokens; HealthBench 16,384; reference thinking suites 32,768 (HumanEval+/MBPP+ think, HumanEvalFix, MMLU-Pro) or "
              "65,536 (LiveCodeBench, AIME); direct suites 2,048; AutomationBench 65,536-token context, no per-turn cap.")
    md.append("* Engine (identical for every arm): vLLM `qwen4` build, BF16 weights (the FP8 serving pass: the official FP8 checkpoint, every other setting identical), one GPU, `compilation_config={mode:0, cudagraph_mode:FULL_DECODE_ONLY}`, "
              "`gdn_prefill_backend=triton`, FP8 indexer KV, PLE n-gram table on host/disk, no prefix caching, seed 0; the OpenAI server runs with "
              "`--tokenizer-mode qwen4` for every arm. The loop arms load the vendored `LoopedQwen4MoeForCausalLM` plugin (upstream 33bc0da) "
              "(`VLLM_LOOPED_CKPT`, `VLLM_LOOPED_NUM_PASSES`, `VLLM_LOOPED_CD_OMEGA=0.0`; the LoopCD arms start with the arm's omega and "
              "`VLLM_LOOPED_CD_REF=first` and set omega per batch, thinking-mode generation only; the GLM-style arm's checkpoint switches the plugin to its "
              "`residual_refine` mode through the sidecar, omega 0.0); the stock arm runs vLLM's own Qwen4 classes. The ablation arms run the stock classes with the "
              "vendored plugin's env-guarded `qwen4_ablation` switches (`VLLM_QWEN4_ABLATE_PLE=1`; `hf_overrides text_config.indexer_budget` verified through "
              "`VLLM_QWEN4_QSA_BUDGET`), bit-exact stock when unset.")
    md.append(f"* LLM grading: `{JUDGE_MODEL}` via OpenRouter, provider pinned to {JUDGE_PROVIDER}, `reasoning_effort={JUDGE_EFFORT}` (the highest level), "
              "endpoint-default sampling, a deterministic seed per call, every call logged with response id, usage and cost; the key is handed to processes on "
              "stdin and never enters the grader sandbox. No verdict anywhere in this study comes from Qwen4, and no model other than the stock Qwen4-35B-A3B "
              "itself produced training data (self-distillation).")
    md.append("* Code grading (reference suites) and the distillation's execution verification run as the unprivileged `grader` user; every generated-code interpreter is capped "
              "at 4 GiB address space, 30 s CPU, 64 MiB files, one BLAS/OpenMP thread (`scripts/as_grader.sh`, `scripts/sandbox_sitecustomize.py`).")
    md.append("* Nothing in the recipe, the sampling or the caps differs between arms; each arm is one topology in its own engine.\n")
    md.append("## Benchmarks deliberately not run\n")
    md.append(not_run_text(Path(args.handoff)))
    md.append("\n" + published_figures_markdown(official) + "\n")
    notes = out / "NOTES.md"
    if notes.is_file():
        md.append("## Run notes\n")
        md.append(notes.read_text(encoding="utf-8").rstrip())
        md.append("")
    (out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[results] wrote {out / 'RESULTS.md'}, {out / 'chart.png'} (vs Qwen's published figures), {out / 'chart_strict.png'}, {out / 'chart_full_protocol.png'} (+ _fp8, _other_arms), {len(list(raw.rglob('*')))} raw files; {len(summaries)} (suite, arm) summaries "
          f"over {len(all_rows)} benchmarks x {len(ARMS)} arms; {len(problems)} completeness / protocol problem(s); LoopCD arms: {len(lc)} summaries, "
          f"{len(lc_problems)} problem(s); GLM-style arm: {len(glm)} summaries, {len(glm_problems)} problem(s); ablation arms: {len(abl)} summaries, "
          f"{len(abl_problems)} problem(s); FP8 pass: {len(fp8)} summaries, {len(fp8_problems)} problem(s); strict re-scoring: "
          f"{len(strict_problems)} problem(s); published headline table: {len(hub_problems)} pending cell(s) in the strict part, {len(official['pending'])} in the "
          f"comparison against Qwen's figures" + (f" ({'; '.join(official['pending'])})" if official["pending"] else ""))


if __name__ == "__main__":
    main()
