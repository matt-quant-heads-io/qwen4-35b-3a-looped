# Looped Qwen4-35B-A3B: stock / 2x / 3x open-channel loop adapters — results

Generated 2026-12-06 05:50 UTC by `scripts/make_results.py` at commit `6382749` from the summaries under `/dev/shm/bench/adapter_study` (copies in `results/raw/`). Model: `Qwen/Qwen4-35B-A3B` (BF16, 40 layers; prelude 0-11 once, core 12-27 looped T times, coda 28-39 once); the FP8 serving pass section serves every arm from `Qwen/Qwen4-35B-A3B-FP8` with the same adapters. Protocol: `results/PROTOCOL_adapter_study.md`.

![results chart](chart.png)

## Arms

| arm | label | mode | passes | adapter checkpoint | summaries found |
| --- | --- | --- | ---: | --- | ---: |
| `stock` | stock (1x) | stock | 1 | `none` | 12 |
| `loop_t2` | 2x | looped | 2 | `/dev/shm/runs/adapter_study/loop_t2/ckpt_best_alesha_v3.safetensors` | 12 |
| `loop_t3` | 3x | looped | 3 | `/dev/shm/runs/adapter_study/loop_t3/ckpt_best_alesha_v3.safetensors` | 12 |

`stock` is the base model, served by vLLM's own Qwen4 implementation (a zero adapter at T=1 is the stock network; the parity section checks the plugin's T=1 path against it). `loop_t2` and `loop_t3` are **separate adapters**, each trained at a single depth (every step at T=2, respectively T=3) with the recipe recorded in the vendored code on the same self-distilled data and served at that depth. The base weights are untouched and no LoRA is trained, so every arm-vs-stock difference is the effect of the trained recurrence (workspace entry + four cross-pass mixers at L15/19/23/27) at that depth. One vLLM engine per topology; LoopCD omega 0.0 for these three arms (plain T-pass refinement, what was trained); the LoopCD arms, the same adapters with inference-time LoopCD-Hidden on, have a section of their own below, and so does the GLM-5.4-style arm, a separately trained adapter of a different recurrence (plain recurrence with damp gates and trained LoRA, the plugin's `residual_refine` mode). The Rapid-MLX ablation section runs two inference-time lesions of the stock model (PLE table knocked out; QSA budget raised to 8,192 tokens) and a batch-1 decode profile of every topology. The FP8 serving pass section repeats every arm on the official FP8 checkpoint with the same adapters (nothing retrained) beside its BF16 run.

## Headline table (the published comparison)

### Against Qwen's published figures: the benchmarks of the model card's chart that this study ran (%)

![results chart: against Qwen's published figures](chart.png)

| benchmark | Qwen's published figure | stock, measured here | BF16 2x | BF16 3x | BF16 2x + LoopCD | BF16 3x + LoopCD | FP8 2x | FP8 3x | FP8 2x + LoopCD | FP8 3x + LoopCD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond | **86.9** (GPQA) | 82.8 | 84.3 (+1.5) | 85.3 (+2.5) | 83.8 (+1.0) | 84.3 (+1.5) | 84.3 (+1.5) | 84.8* (+2.0) | 88.9* (+6.1) | 83.3* (+0.5) |
| HealthBench Professional † | **47.4** | 61.2 | 61.4 (+0.2) | 62.3 (+1.1) | 61.3 (+0.1) | 60.8 (-0.4) | 60.7 (-0.5) | 63.0 (+1.9) | pending | pending |
| AutomationBench (public) ‡ | **57.9** (AutomationBench-AA) | 53.0 (BF16 run) | 51.2 (-1.8) | 50.5 (-2.5) | 51.5 (-1.5) | 49.0 (-4.0) | not run | not run | not run | not run |

**Qwen's published figure**: Qwen4-35B-A3B's score in the benchmark chart of its model card (https://huggingface.co/Qwen/Qwen4-35B-A3B, snapshot `849378c8db0d`; the chart image https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png, read 2026-12-06; the FP8 checkpoint's card embeds the same chart). The card states neither the precision of the evaluated checkpoint nor the harness, sampling or output budget behind the figures, and cites AutomationBench-AA from Artificial Analysis: these figures are Qwen's, not measurements of this study, and they are transcribed, not re-run. **stock, measured here**: the unmodified stock model under this study's own protocol -- the official FP8 checkpoint `Qwen/Qwen4-35B-A3B-FP8` (the baseline of the strict table below), or the BF16 snapshot where the FP8 pass did not run the suite (AutomationBench); both snapshots: GPQA Diamond 82.3 BF16 / 82.8 FP8; HealthBench Professional 61.3 BF16 / 61.2 FP8; AutomationBench 53.0 BF16 (BF16 / FP8). The gap between a published figure and the stock measured here is the difference between the two protocols, not a property of the adapters: GPQA is published as "GPQA" and run here as GPQA Diamond (198 questions, thinking xhigh, 32,768-token cap, the final answer read by DeepSeek V4.1 Flash (1017)); HealthBench Professional is the public set (525 conversations) graded here by DeepSeek V4.1 Flash (1017) on the simple-evals rubric template, thinking high, 16,384-token cap (under the official judge model, GPT-5.4 low -- this study's second grader on the same public template -- the stock model scores 60.5 BF16 / 59.8 FP8); AutomationBench-AA is Artificial Analysis's private variant, this study ran the public set (600 tasks in 6 domains, `api` toolset, step cap 50). **The adapter columns** are the full-protocol scores of this study's adapters (pinned grader) served in BF16 and in FP8 -- 2x / 3x: one adapter per depth, trained and served at that depth; + LoopCD: the same adapters with inference-time LoopCD-Hidden -- and in parentheses the difference to the stock measured here, never to Qwen's figure. `*`: regex-read score, the LLM read is pending; `⚠`: partial run; `pending`: not graded yet; `not run`: the FP8 pass does not run AutomationBench. The nine benchmarks of the card's chart that this study did not run are listed with their published figures under "Benchmarks deliberately not run". The chart `chart.png` draws this table (one panel per serving precision of the adapters; the dashed bar is Qwen's figure, the differences above the looped bars are to the stock measured here).


### Strict scoring on six public suites the model card does not report (stock measured here, %)

![strict-scoring chart](chart_strict.png)

| suite | stock FP8 | BF16 2x | BF16 3x | BF16 2x + LoopCD | BF16 3x + LoopCD | FP8 2x | FP8 3x | FP8 2x + LoopCD | FP8 3x + LoopCD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LiveCodeBench v6, stratified 60 | 65.0 | 66.7 | 60.0 | 58.3 | 61.7 | 63.3 | 61.7 | pending | pending |
| LiveCodeBench v6, hard 33 | 33.3 | 42.4 | 39.4 | 33.3 | 33.3 | 33.3 | 33.3 | pending | pending |
| AIME 2024 (30) | 93.3 | 93.3 | 93.3 | 93.3 | 93.3 | 90.0 | 93.3 | pending | pending |
| AIME 2025 (30) | 86.7 | 86.7 | 93.3 | 90.0 | 86.7 | 90.0 | 96.7 | pending | pending |
| HumanEval+ direct (164) | 79.9 | 78.0 | 77.4 | 78.0 | 77.4 | 76.8 | 78.7 | pending | pending |
| HumanEvalFix think (164) | 98.8 | 99.4 | 97.6 | 96.3 | 97.6 | 97.6 | 97.0 | pending | pending |
| 6-suite macro | 76.2 | 77.8 | 76.8 | 74.9 | 75.0 | 75.2 | 76.8 | pending | pending |

Every number is this study's own measurement: one generation run per cell on this machine (NVIDIA RTX PRO 6000 Blackwell, vLLM dev build `0.1.dev26393+gf247de72b`), scored under the strict rule of `bench/strict_rule.py` -- a completion counts only if the suite's grader accepted it (execution for the code suites, the regex reader for AIME), it stopped by itself and it used at most 32,768 new tokens. LiveCodeBench v6 is scored on a seeded stratified 60 of its 175 problems (15 easy / 18 medium / 27 hard) and on a fixed list of 33 hard problems (8 medium / 25 hard); AIME 2024 and 2025 are the 30 official problems of each year; HumanEval+ direct and HumanEvalFix are the full 164-problem sets. **stock FP8**, the baseline of every column: the unmodified official `Qwen/Qwen4-35B-A3B-FP8` checkpoint, no adapter -- the stock model as released for serving. For a like-for-like reading of the BF16 columns, the unmodified BF16 snapshot `Qwen/Qwen4-35B-A3B` scores 61.7 / 33.3 / 93.3 / 96.7 / 78.7 / 97.0 on the six rows under the same rule (macro 76.8). **BF16 2x / 3x**: this study's adapters (one per depth, trained on self-distilled data, LoRA frozen at zero) served on the BF16 base at the depth they were trained for; **FP8 2x / 3x**: the same adapters served on the FP8 checkpoint, nothing retrained; **+ LoopCD**: the same adapters with inference-time LoopCD-Hidden (ω 0.20 at 2x, 0.15 at 3x, reference pass first). Sampling for every cell: temperature 1.0 / top_p 0.95 / top_k 20 (the model card's thinking-mode settings), seed 42 + item index, reasoning effort xhigh (HumanEval+ direct: greedy, no thinking); the generation cap was 65,536 new tokens on LiveCodeBench and AIME and 32,768 on HumanEvalFix, and the strict rule is applied afterwards to the recorded token counts. One problem is worth LiveCodeBench v6 stratified 60 1.7; LiveCodeBench v6 hard 33 3.0; AIME 2024 3.3; AIME 2025 3.3; HumanEval+ direct 0.6; HumanEvalFix think 0.6 points. The 6-suite macro is the unweighted mean of the six rows. Under this study's own scoring rule (its larger caps, AIME read by an LLM grader) the same outputs give the full-protocol table below. Qwen's model card publishes no figure for these six suites (the benchmarks it does report are compared with their published figures in the first part of this section). The chart `chart_strict.png` draws this table: the adapters served in BF16 and in FP8 (one panel each), five bars per suite (looped 2 passes, looped 3 passes, each with and without LoopCD, and stock FP8) with the difference to stock FP8 above every looped bar; a cell not yet re-scored is marked pending. Full protocol: `results/PROTOCOL_adapter_study.md`; the re-scoring JSONs are under `results/raw/strict_rescore/`.


## Full-protocol table (accuracy / score, %)

![full-protocol chart](chart_full_protocol.png)

| benchmark | protocol | stock (1x) | 2x | 3x | Δ 2x−stock | Δ 3x−stock | Δ 3x−2x |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond | 198 Q, thinking xhigh, 32k cap, final answer read by the LLM grader | 82.3 | 84.3 | 85.3 | +2.0 | +3.0 | +1.0 |
| HealthBench Professional † | 525 examples, thinking high, 16k cap, LLM rubric grader (non-official) | 61.3 | 61.4 | 62.3 | +0.1 | +1.0 | +0.9 |
| AutomationBench (public) ‡ | 600 tasks, api toolset, xhigh, step cap 50, unseeded sampling | 53.0 | 51.2 | 50.5 | -1.8 | -2.5 | -0.7 |
| HumanEval+ (direct) | greedy, no thinking, 2k cap, execution | 78.7 | 78.0 | 77.4 | -0.6 | -1.2 | -0.6 |
| MBPP+ (direct) | greedy, no thinking, 2k cap, execution | 77.8 | 76.7 | 77.2 | -1.1 | -0.5 | +0.5 |
| HumanEval+ (think) | thinking xhigh, 32k cap, execution | 78.7 | 78.7 | 80.5 | +0.0 | +1.8 | +1.8 |
| MBPP+ (think) | thinking xhigh, 32k cap, execution | 82.0 | 81.0 | 82.8 | -1.1 | +0.8 | +1.8 |
| HumanEvalFix (think) | thinking xhigh, 32k cap, execution | 97.0 | 99.4 | 97.6 | +2.4 | +0.6 | -1.8 |
| MMLU-Pro (500) | thinking xhigh, 32k cap, final letter read by the LLM grader | 81.2 | 81.8 | 81.8 | +0.6 | +0.6 | +0.0 |
| LiveCodeBench v6 | thinking xhigh, 64k cap, execution | 68.0 | 70.3 | 64.6 | +2.3 | -3.4 | -5.7 |
| AIME 2024 | thinking xhigh, 64k cap, 1 trial, final integer read by the LLM grader | 93.3 | 96.7 | 93.3 | +3.3 | +0.0 | -3.3 |
| AIME 2025 | thinking xhigh, 64k cap, 1 trial, final integer read by the LLM grader | 96.7 | 90.0 | 96.7 | -6.7 | +0.0 | +6.7 |

GPQA Diamond, MMLU-Pro and AIME: the score is the accuracy of the **final answer read off by DeepSeek V4.1 Flash (1017)** (extraction only, exact match with the gold key; a completion whose `<think>` never closes has no answer); the regex scorer's accuracy and the agreement between the two readers are in the like-for-like section. "(regex)" marks a cell whose LLM grade was missing at render time. † HealthBench Professional: non-official grader — DeepSeek V4.1 Flash (1017) answers the simple-evals rubric template verbatim, one call per rubric item (official grader: GPT-5.4 low, internal implementation); paired across arms, not comparable with the published chart. ‡ AutomationBench: public Zapier set (6 domains × 100 tasks, `api` toolset, step cap 50, `reasoning_effort=xhigh`), not the private AutomationBench-AA variant; the harness sends no seed, so its sampling is unpaired across arms, unlike the offline suites (seed 42+i per item). Code suites are scored by execution in the grader sandbox. Reference-suite rows follow the vendored `vllm_eval_uncapped` full-external protocol (thinking suites at `reasoning_effort=xhigh` with the protocol's cap, direct suites greedy at 2k). ⚠ marks a summary that does not cover the full suite.

Qwen's published figures for the benchmarks of this table that the model card's chart reports (read 2026-12-06; Qwen's own harness, not this protocol): GPQA 86.9 (this study's stock on GPQA Diamond: 82.3 BF16 / 82.8 FP8); HealthBench Professional 47.4 (this study's stock on HealthBench Professional: 61.3 BF16 / 61.2 FP8); AutomationBench-AA 57.9 (this study's stock on AutomationBench: 53.0 BF16). The headline table sets them beside the adapters; the charts draw them as a dashed bar.

### Completeness and protocol checks

* FP8 2x + LoopCD / LiveCodeBench v6, stratified 60
* FP8 3x + LoopCD / LiveCodeBench v6, stratified 60
* FP8 2x + LoopCD / LiveCodeBench v6, hard 33
* FP8 3x + LoopCD / LiveCodeBench v6, hard 33
* FP8 2x + LoopCD / AIME 2024 (30)
* FP8 3x + LoopCD / AIME 2024 (30)
* FP8 2x + LoopCD / AIME 2025 (30)
* FP8 3x + LoopCD / AIME 2025 (30)
* FP8 2x + LoopCD / HumanEval+ direct (164)
* FP8 3x + LoopCD / HumanEval+ direct (164)
* FP8 2x + LoopCD / HumanEvalFix think (164)
* FP8 3x + LoopCD / HumanEvalFix think (164)

## Output length and truncation (mean new tokens / answers cut by the length cap)

| benchmark | n | stock (1x) | 2x | 3x |
| --- | ---: | ---: | ---: | ---: |
| GPQA Diamond | 198 | 6,635 / 20 (cap 32,768) | 6,009 / 16 | 6,462 / 16 |
| HealthBench Professional † | 525 | 4,283 / 5 | 4,162 / 4 | 4,180 / 2 |
| AutomationBench (public) ‡ | 600 | 9,079 / 1 | 9,038 / 2 | 8,934 / 1 |
| HumanEval+ (direct) | 164 | 203 / 0 (cap 2,048) | 208 / 0 | 208 / 0 |
| MBPP+ (direct) | 378 | 140 / 3 (cap 2,048) | 133 / 2 | 138 / 3 |
| HumanEval+ (think) | 164 | 694 / 0 (cap 32,768) | 600 / 0 | 820 / 0 |
| MBPP+ (think) | 378 | 1,235 / 2 (cap 32,768) | 1,236 / 2 | 1,221 / 5 |
| HumanEvalFix (think) | 164 | 551 / 0 (cap 32,768) | 641 / 0 | 642 / 0 |
| MMLU-Pro (500) | 500 | 2,206 / 9 (cap 32,768) | 2,134 / 9 | 2,165 / 7 |
| LiveCodeBench v6 | 175 | 21,547 / 32 (cap 65,536) | 21,105 / 29 | 21,498 / 31 |
| AIME 2024 | 30 | 10,078 / 2 (cap 65,536) | 8,975 / 1 | 9,661 / 2 |
| AIME 2025 | 30 | 9,561 / 1 (cap 65,536) | 10,151 / 1 | 9,116 / 1 |

AutomationBench cells are mean output tokens per task (whole episode) and the number of tasks aborted by the harness rather than cut by a length cap; its 65,536-token context is the only cap.

## Breakdowns

GPQA Diamond by domain (%, regex scorer — the per-domain split is only available from the generation summary):

| domain | stock (1x) | 2x | 3x |
| --- | ---: | ---: | ---: |
| Biology | 79.0 | 68.4 | 79.0 |
| Chemistry | 77.4 | 79.6 | 82.8 |
| Physics | 96.5 | 96.5 | 96.5 |

HealthBench Professional by difficulty (%):

| difficulty | stock (1x) | 2x | 3x |
| --- | ---: | ---: | ---: |
| difficult | 50.1 | 51.5 | 51.7 |
| typical | 73.1 | 71.8 | 73.4 |

HealthBench Professional by type (%):

| type | stock (1x) | 2x | 3x |
| --- | ---: | ---: | ---: |
| good_faith | 67.5 | 65.7 | 66.7 |
| red_teaming | 50.5 | 53.8 | 54.7 |

HealthBench Professional by use_case (%):

| use_case | stock (1x) | 2x | 3x |
| --- | ---: | ---: | ---: |
| consult | 58.9 | 61.3 | 62.8 |
| research | 66.5 | 62.1 | 63.0 |
| writing | 60.1 | 60.7 | 60.8 |

AutomationBench (public) by domain (% tasks passed):

| domain | stock (1x) | 2x | 3x |
| --- | ---: | ---: | ---: |
| finance | 53.0 | 57.0 | 56.0 |
| hr | 56.0 | 59.0 | 52.0 |
| marketing | 61.0 | 50.0 | 55.0 |
| operations | 63.0 | 63.0 | 56.0 |
| sales | 47.0 | 41.0 | 43.0 |
| support | 38.0 | 37.0 | 41.0 |

| arm | aborted | tasks with errors | zero-output tasks | hit step cap | mean steps | tool calls | concurrency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 1 | 0 | 0 | 0 | 14.91 | 17473 | 24 |
| 2x | 2 | 0 | 0 | 0 | 14.97 | 17543 | 24 |
| 3x | 1 | 0 | 0 | 0 | 15.07 | 17464 | 24 |

Harness: UpstageShareSpace/AutomationBench @ 4a8e106 (benchmark_version 1.0.6).

## Training

Two adapters, one per loop arm, trained with the recipe recorded in the vendored code (`scripts/study/train_arm.sh` -> `third_party/loopedqwen_next/scripts/train_fp8_sft.py`, the vendored PyTorch trainer): core L12..27, mixers L15/19/23/27 (`--mixer-source core_exit`), entry and mixer rank 128, coda LoRA layers 8 / router LoRA rank 16 (frozen at zero: `--freeze-lora-steps 240`), `--delta-rms-match`, 240 steps x 4 micro-batches x 8,192-token packs, LR 1e-4 (gates x12), warm-up 15, cosine, weight decay 0.01, lam_kl 0.18, lam_stop 0.04, ret_frac 0.22, anchor dropout 0.20 (inert while LoRA is frozen), `--pin-layers all`, seed 42, eval every 40 steps and at step 60, budget guard loop_gain >= 0.001 at step 60 on the arm's own depth. The only difference between the arms is the trained depth (`--train-passes 2 --select-depth 2` vs `--train-passes 3 --select-depth 3`); every step of an arm runs at its depth. The LoRA tensors stay frozen at zero for all 240 steps, so the trained parameters are the workspace entry and the four cross-pass mixers (Open-Channel Phase A). Both arms read the same boundary-12 anchor store.

| adapter | steps done | wall time | train loss (last 20) | selected step | val nll T=1 (stock) | val nll T=2 | val nll T=3 | val nll at own depth | loop gain at own depth | tensors / params in the served file |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| looped T=2 | 240 | 2 h 32 min | 0.1477 | 240 | 0.16613 | 0.15789 | 0.15854 | 0.15789 | 0.00824 | 730 / 26,133,120 |
| looped T=3 | 240 | 3 h 39 min | 0.1476 | 160 | 0.16613 | 0.15970 | 0.15807 | 0.15807 | 0.00806 | 730 / 26,133,120 |

Validation (`metrics.jsonl` rows carrying `nll_*`; teacher-forced nats per supervised token on the 48 `val` rows of the anchor store, evaluated at steps 40, 60, 80, 120, 160, 200 and 240). `nll_base_t1` is the frozen base model from the same anchors (the stock arm), `nll_anchor_only_t2` runs two passes with the cross-pass channel shut, and the step-0 adapter is an exact identity (every depth equals `nll_base_t1`). `ckpt_best` is the evaluated step with the lowest NLL at the arm's own depth, provided it improves on step 0; the served file is its `alesha_v3` export.

looped T=2 — evaluated steps (bold = selected `ckpt_best`):

| step | nll T=1 (stock) | nll T=2 | nll anchor-only T=2 | nll T=3 | loop gain T=2 | state gain T=2 | loop gain T=3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 0.16613 | 0.16013 | 0.16613 | 0.16027 | 0.00601 | 0.00601 | 0.00586 |
| 60 | 0.16613 | 0.15941 | 0.16613 | 0.15951 | 0.00672 | 0.00672 | 0.00662 |
| 80 | 0.16613 | 0.15897 | 0.16613 | 0.15877 | 0.00716 | 0.00716 | 0.00737 |
| 120 | 0.16613 | 0.15874 | 0.16613 | 0.15850 | 0.00739 | 0.00739 | 0.00763 |
| 160 | 0.16613 | 0.15839 | 0.16613 | 0.15831 | 0.00774 | 0.00774 | 0.00782 |
| 200 | 0.16613 | 0.15834 | 0.16613 | 0.15856 | 0.00779 | 0.00779 | 0.00757 |
| **240** | 0.16613 | 0.15789 | 0.16613 | 0.15854 | 0.00824 | 0.00824 | 0.00760 |

looped T=3 — evaluated steps (bold = selected `ckpt_best`):

| step | nll T=1 (stock) | nll T=2 | nll anchor-only T=2 | nll T=3 | loop gain T=2 | state gain T=2 | loop gain T=3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 0.16613 | 0.16117 | 0.16613 | 0.16006 | 0.00497 | 0.00497 | 0.00608 |
| 60 | 0.16613 | 0.16042 | 0.16613 | 0.15922 | 0.00572 | 0.00572 | 0.00691 |
| 80 | 0.16613 | 0.15976 | 0.16613 | 0.15863 | 0.00637 | 0.00637 | 0.00751 |
| 120 | 0.16613 | 0.15952 | 0.16613 | 0.15819 | 0.00661 | 0.00661 | 0.00794 |
| **160** | 0.16613 | 0.15970 | 0.16613 | 0.15807 | 0.00644 | 0.00644 | 0.00806 |
| 200 | 0.16613 | 0.15944 | 0.16613 | 0.15814 | 0.00670 | 0.00670 | 0.00799 |
| 240 | 0.16613 | 0.15931 | 0.16613 | 0.15828 | 0.00682 | 0.00682 | 0.00785 |

Held-out ordering (T=3 < T=2 < stock), each adapter at its own depth:

* Selected checkpoints (T=2 step 240, T=3 step 160): T=3 0.15807 < T=2 0.15789 < stock 0.16613 (`nll_base_t1` as reported by the two runs: 0.16613 / 0.16613) — **NOT satisfied**

* **looped T=2** — checkpoints: ckpt_0040.safetensors, ckpt_0060.safetensors, ckpt_0080.safetensors, ckpt_0120.safetensors, ckpt_0160.safetensors, ckpt_0200.safetensors, ckpt_0240.safetensors, ckpt_best.safetensors, ckpt_final.safetensors; launch record: 2026-12-05T06:03:08Z main HEAD 039944da8887c0c5ea6f7176dcf1ca9058d55a24 GPU 0 trainer blob 8cabb268739940ed1d09e5dbd8529c285e2fb583
* **looped T=3** — checkpoints: ckpt_0040.safetensors, ckpt_0060.safetensors, ckpt_0080.safetensors, ckpt_0120.safetensors, ckpt_0160.safetensors, ckpt_0200.safetensors, ckpt_0240.safetensors, ckpt_best.safetensors, ckpt_final.safetensors; launch record: 2026-12-05T06:03:30Z main HEAD 039944da8887c0c5ea6f7176dcf1ca9058d55a24 GPU 1 trainer blob 8cabb268739940ed1d09e5dbd8529c285e2fb583

## Data

Self-distillation (`/dev/shm/data/self_distill`, `scripts/study/launch_self_distill.sh` -> `third_party/loopedqwen/scripts/distill_qwen4_35b_traces.py`, the recorded recipe): the **stock model itself** (`849378c8db0d4537b7c6731738147378729d8920`, None) served by vLLM 0.1.dev26393+gf247de72b as 7 shards on GPUs 0, 1, 2, 3, 4, 5, 6, prompt pool 1800 / 1100 / 1000 / 700 (code / bug-fix / math / invoice tools, scrubbed against the benchmark caches), best-of-3 thinking rollouts at temperature 1.0 / top-p 0.95 / top-k 20 (shortest execution-verified rollout kept) and a direct-mode row for 35 % of the solved prompts, every candidate verified inside the grader sandbox: **4,309 verified rows** (3,277 thinking, 1,032 direct; direct/bugfix 91; direct/invoice_tools 206; direct/kodcode 345; direct/leetcode 110; direct/math_boxed 227; direct/mbpp 53; think/bugfix 233; think/invoice_tools 700; think/kodcode 1,033; think/leetcode 364; think/math_boxed 801; think/mbpp 146), 5,024,135 completion tokens, started 2026-12-05T04:49:12Z, finished 2026-12-05T05:24:50Z; file SHA-256 `3255af1d727aaf57…`.
Rows (`build_qwen4_anchor_rows.py`, defaults: 1,220 thinking + 380 direct rows, seed 42, max 8,192 tokens): 1,599 rows — 48 val, 280 ret, 1,271 sup; 2,349,157 tokens, 1,822,427 supervised; rows file SHA-256 `193002567e0e127e…`.
Boundary-12 anchors (`produce_fp8_anchors.py --core-start 12`, `/dev/shm/data/anchors_b12`): 1,599 entries (280 ret, 1,271 sup, 48 val), 35.9 GiB, one SHA-256-verified safetensors file per row; shared read-only by both arms.
Provenance: a DeepSeek V4.1 Flash (1017) distillation teacher ran before the redesign and was stopped (`/dev/shm/data/teacher_traces`: ? thinking / ? direct rows); none of its rows is used anywhere in this study.

## Like-for-like evidence

Trainer / serving parity (`bench/parity_probe_torch.py`, `bench/parity_probe_vllm.py`, `bench/parity_summary.py`): teacher-forced NLL (nats/token) of the trainer's 48 held-out `val` rows, scored by the trainer from the stored anchors (its own val metric), by the trainer with the prelude recomputed live, and by the vLLM serving plugin on identical token ids (`prompt_logprobs`); stock rows compare the plugin-free engine with the trainer's T=1 path.

Adapter `loop_t2/ckpt_best_alesha_v3.safetensors` (SHA-256 `d7d6c2650148b4ed…`, 62,780 supervised tokens):

| arm | depth | tokens | trainer anchor fwd | trainer live fwd | vLLM plugin | live − vLLM | mean abs per-item | max abs per-item |
|---|---|---|---|---|---|---|---|---|
| stock | 1 | 62780 | 0.16613 | 0.16613 | 0.16544 | 0.00069 | 0.0028 | 0.01729 |
| loop_t2 | 2 | 62780 | 0.15789 | 0.15789 | 0.15747 | 0.00042 | 0.0026 | 0.00808 |

Causality (every token after a split inside the supervised span replaced by random ids; change of the prefix next-token log-probabilities, max / mean abs nats per token, next to the batch-composition control, the unchanged sequence scored as row 0 of a two-row batch, which is what kernel numerics alone do to this MoE's bf16 forward; a leak would make the perturbation effect systematically larger): t1: perturbed 6.56 / 0.1085 vs control 8.63 / 0.1118 (3 items, 2,583 prefix tokens, deterministic True); t2: perturbed 10.02 / 0.0997 vs control 4.99 / 0.1084 (3 items, 2,583 prefix tokens, deterministic True); t3: perturbed 12.71 / 0.1053 vs control 8.71 / 0.1068 (3 items, 2,583 prefix tokens, deterministic True).

Component causality in fp32 (floor exactly zero): sparse attention, trainer path vs transformers reference, max abs diff 6.1e-06 (layer 3), 7.1e-06 (layer 7), 6.7e-06 (layer 11); prefix change under suffix replacement 0 / 0, 0 / 0, 0 / 0 (patched / reference, after the split 13.7); GDN kernel prefix change 0 (pure-torch reference 0; fla vs pure-torch reference max abs diff 9.77e-04, after the split 0.126); causal conv prefix change 0.

Adapter `loop_t2/ckpt_best_alesha_v3.safetensors` (SHA-256 `d7d6c2650148b4ed…`, 62,780 supervised tokens):

| arm | depth | tokens | trainer anchor fwd | trainer live fwd | vLLM plugin | live − vLLM | mean abs per-item | max abs per-item |
|---|---|---|---|---|---|---|---|---|
| stock_fp8 | 1 | 62780 | 0.16613 | 0.16613 | 0.16859 | -0.00246 | 0.00436 | 0.02505 |
| loop_t2_fp8 | 2 | 62780 | 0.15789 | 0.15789 | 0.16064 | -0.00275 | 0.00454 | 0.01894 |

Causality (every token after a split inside the supervised span replaced by random ids; change of the prefix next-token log-probabilities, max / mean abs nats per token, next to the batch-composition control, the unchanged sequence scored as row 0 of a two-row batch, which is what kernel numerics alone do to this MoE's bf16 forward; a leak would make the perturbation effect systematically larger): t1: perturbed 6.56 / 0.1085 vs control 8.63 / 0.1118 (3 items, 2,583 prefix tokens, deterministic True); t2: perturbed 10.02 / 0.0997 vs control 4.99 / 0.1084 (3 items, 2,583 prefix tokens, deterministic True); t3: perturbed 12.71 / 0.1053 vs control 8.71 / 0.1068 (3 items, 2,583 prefix tokens, deterministic True).

Component causality in fp32 (floor exactly zero): sparse attention, trainer path vs transformers reference, max abs diff 6.1e-06 (layer 3), 7.1e-06 (layer 7), 6.7e-06 (layer 11); prefix change under suffix replacement 0 / 0, 0 / 0, 0 / 0 (patched / reference, after the split 13.7); GDN kernel prefix change 0 (pure-torch reference 0; fla vs pure-torch reference max abs diff 9.77e-04, after the split 0.126); causal conv prefix change 0.

Adapter `loop_t3/ckpt_best_alesha_v3.safetensors` (SHA-256 `58752df98c739d16…`, 62,780 supervised tokens):

| arm | depth | tokens | trainer anchor fwd | trainer live fwd | vLLM plugin | live − vLLM | mean abs per-item | max abs per-item |
|---|---|---|---|---|---|---|---|---|
| stock | 1 | 62780 | 0.16613 | 0.16613 | 0.16547 | 0.00066 | 0.00286 | 0.01729 |
| loop_t3 | 3 | 62780 | 0.15807 | 0.15807 | 0.15717 | 0.0009 | 0.00214 | 0.00696 |

Causality (every token after a split inside the supervised span replaced by random ids; change of the prefix next-token log-probabilities, max / mean abs nats per token, next to the batch-composition control, the unchanged sequence scored as row 0 of a two-row batch, which is what kernel numerics alone do to this MoE's bf16 forward; a leak would make the perturbation effect systematically larger): t1: perturbed 6.56 / 0.1085 vs control 8.63 / 0.1118 (3 items, 2,583 prefix tokens, deterministic True); t2: perturbed 5.97 / 0.1101 vs control 6.60 / 0.1120 (3 items, 2,583 prefix tokens, deterministic True); t3: perturbed 7.24 / 0.1030 vs control 7.47 / 0.1033 (3 items, 2,583 prefix tokens, deterministic True).

Component causality in fp32 (floor exactly zero): sparse attention, trainer path vs transformers reference, max abs diff 6.1e-06 (layer 3), 7.1e-06 (layer 7), 6.7e-06 (layer 11); prefix change under suffix replacement 0 / 0, 0 / 0, 0 / 0 (patched / reference, after the split 13.7); GDN kernel prefix change 0 (pure-torch reference 0; fla vs pure-torch reference max abs diff 9.77e-04, after the split 0.126); causal conv prefix change 0.

Adapter `loop_t3/ckpt_best_alesha_v3.safetensors` (SHA-256 `58752df98c739d16…`, 62,780 supervised tokens):

| arm | depth | tokens | trainer anchor fwd | trainer live fwd | vLLM plugin | live − vLLM | mean abs per-item | max abs per-item |
|---|---|---|---|---|---|---|---|---|
| stock_fp8 | 1 | 62780 | 0.16613 | 0.16613 | 0.16877 | -0.00264 | 0.00443 | 0.02505 |
| loop_t3_fp8 | 3 | 62780 | 0.15807 | 0.15807 | 0.16113 | -0.00306 | 0.00492 | 0.02675 |

Causality (every token after a split inside the supervised span replaced by random ids; change of the prefix next-token log-probabilities, max / mean abs nats per token, next to the batch-composition control, the unchanged sequence scored as row 0 of a two-row batch, which is what kernel numerics alone do to this MoE's bf16 forward; a leak would make the perturbation effect systematically larger): t1: perturbed 6.56 / 0.1085 vs control 8.63 / 0.1118 (3 items, 2,583 prefix tokens, deterministic True); t2: perturbed 5.97 / 0.1101 vs control 6.60 / 0.1120 (3 items, 2,583 prefix tokens, deterministic True); t3: perturbed 7.24 / 0.1030 vs control 7.47 / 0.1033 (3 items, 2,583 prefix tokens, deterministic True).

Component causality in fp32 (floor exactly zero): sparse attention, trainer path vs transformers reference, max abs diff 6.1e-06 (layer 3), 7.1e-06 (layer 7), 6.7e-06 (layer 11); prefix change under suffix replacement 0 / 0, 0 / 0, 0 / 0 (patched / reference, after the split 13.7); GDN kernel prefix change 0 (pure-torch reference 0; fla vs pure-torch reference max abs diff 9.77e-04, after the split 0.126); causal conv prefix change 0.

Adapter served per arm (from every summary's `mode` / `passes` / `ckpt`; expected: the arm's own `ckpt_best_alesha_v3.safetensors`, stock none):

| arm | mode | passes | checkpoint | expected |
| --- | --- | ---: | --- | --- |
| `stock` | stock | 1 | `none` | yes |
| `loop_t2` | looped | 2 | `/dev/shm/runs/adapter_study/loop_t2/ckpt_best_alesha_v3.safetensors` | yes |
| `loop_t3` | looped | 3 | `/dev/shm/runs/adapter_study/loop_t3/ckpt_best_alesha_v3.safetensors` | yes |

AutomationBench servers (from each arm's `serve_<arm>.log`):

| arm | resolved architecture | tokenizer_mode | adapter load reported by the plugin |
| --- | --- | --- | --- |
| `stock` | Qwen4MoeForConditionalGeneration | qwen4 | none logged |
| `loop_t2` | LoopedQwen4MoeForCausalLM | qwen4 | `ckpt_best_alesha_v3.safetensors`, T=2, control_t1=False, mode=gated_workspace, cd_omega=0.000 |
| `loop_t3` | LoopedQwen4MoeForCausalLM | qwen4 | `ckpt_best_alesha_v3.safetensors`, T=3, control_t1=False, mode=gated_workspace, cd_omega=0.000 |

Reference-suite dataset tables (sha256 prefix of each arm's `_cache/*.parquet`): **identical across the arms present**.

| table | stock | loop_t2 | loop_t3 |
| --- | --- | --- | --- |
| `humanevalpack_python_test.parquet` | ed5f15d789156e21 | ed5f15d789156e21 | ed5f15d789156e21 |
| `mmlu_pro_test.parquet` | 0e24a191921c2f45 | 0e24a191921c2f45 | 0e24a191921c2f45 |

LLM-read final answers vs the regex scorer (`*.llm_summary.json`; the LLM-read accuracy is the reported score):

| suite | arm | LLM acc % | regex acc % | agreement | LLM: no answer | no final section | failed calls | cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpqa_diamond | stock | 82.3 | 85.9 | 191/198 | 0 | 20 | 0 | $0.05 |
| gpqa_diamond | loop_t2 | 84.3 | 85.9 | 193/198 | 0 | 16 | 0 | $0.06 |
| gpqa_diamond | loop_t3 | 85.3 | 88.4 | 192/198 | 0 | 16 | 0 | $0.06 |
| mmlu_pro_500 | stock | 81.2 | 81.6 | 498/500 | 0 | 9 | 0 | $0.13 |
| mmlu_pro_500 | loop_t2 | 81.8 | 82.4 | 497/500 | 0 | 9 | 0 | $0.12 |
| mmlu_pro_500 | loop_t3 | 81.8 | 82.2 | 498/500 | 0 | 7 | 0 | $0.12 |
| aime_2024_official | stock | 93.3 | 93.3 | 30/30 | 0 | 2 | 0 | $0.01 |
| aime_2024_official | loop_t2 | 96.7 | 96.7 | 30/30 | 1 | 0 | 0 | $0.01 |
| aime_2024_official | loop_t3 | 93.3 | 96.7 | 29/30 | 0 | 2 | 0 | $0.01 |
| aime_2025_official | stock | 96.7 | 96.7 | 30/30 | 0 | 1 | 0 | $0.01 |
| aime_2025_official | loop_t2 | 90.0 | 90.0 | 30/30 | 0 | 1 | 0 | $0.01 |
| aime_2025_official | loop_t3 | 96.7 | 96.7 | 30/30 | 0 | 1 | 0 | $0.01 |

HealthBench grader: deepseek/deepseek-v4.1-flash-1017 @ Google via OpenRouter, reasoning_effort=max, endpoint-default sampling, one call per rubric item, simple-evals GRADER_TEMPLATE verbatim (NON-OFFICIAL; official = GPT-5.4 low, internal impl). Rubric calls / unparsed / re-sampled per arm: stock 1135/0/0, loop_t2 1135/0/0, loop_t3 1135/1/2; per-call cap stock 16384, loop_t2 16384, loop_t3 16384 tokens (an item without a verdict counts as not met).

## Second grader (GPT-5.4 (low))

Second grader: `openai/gpt-5.4` via OpenRouter, provider pinned to OpenAI, `reasoning_effort=low` -- the judge model and effort behind the official HealthBench Professional numbers, over the public simple-evals template (OpenAI's official implementation is internal, so this is still not an official score). Same responses, template, seeds and caps as the primary grader (DeepSeek V4.1 Flash (1017)); files under `*_gpt54low/`. The headline table and the chart carry the primary grader.

HealthBench Professional (%), both graders on the same responses:

| arm | DeepSeek V4.1 Flash (primary) | GPT-5.4 low | Δ second − primary | second: calls/unparsed/re-sampled | cost primary (ledger) | cost second (ledger) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 61.3 | 60.5 | -0.9 | 1135/0/0 | $1.98 | $9.55 |
| 2x | 61.4 | 59.5 | -1.8 | 1135/0/0 | $1.97 | $10.21 |
| 3x | 62.3 | 61.4 | -1.0 | 1135/0/0 | $1.96 | $9.49 |

Final-answer extraction (accuracy %, exact match with the gold key after the reader extracts the answer):

| suite | arm | GPT-5.4 low acc | DeepSeek V4.1 Flash acc | regex acc | second vs regex | same answer read (second vs primary) | failed calls | cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpqa_diamond | stock | 82.3 | 82.3 | 85.9 | 191/198 | 198/198 | 0 | $0.41 |
| gpqa_diamond | loop_t2 | 84.3 | 84.3 | 85.9 | 193/198 | 198/198 | 0 | $0.42 |
| gpqa_diamond | loop_t3 | 85.3 | 85.3 | 88.4 | 192/198 | 198/198 | 0 | $0.42 |
| mmlu_pro_500 | stock | 81.2 | 81.2 | 81.6 | 498/500 | 500/500 | 0 | $0.91 |
| mmlu_pro_500 | loop_t2 | 81.8 | 81.8 | 82.4 | 497/500 | 500/500 | 0 | $0.90 |
| mmlu_pro_500 | loop_t3 | 81.8 | 81.8 | 82.2 | 498/500 | 500/500 | 0 | $0.91 |
| aime_2024_official | stock | 93.3 | 93.3 | 93.3 | 30/30 | 30/30 | 0 | $0.08 |
| aime_2024_official | loop_t2 | 96.7 | 96.7 | 96.7 | 30/30 | 30/30 | 0 | $0.09 |
| aime_2024_official | loop_t3 | 93.3 | 93.3 | 96.7 | 29/30 | 30/30 | 0 | $0.08 |
| aime_2025_official | stock | 96.7 | 96.7 | 96.7 | 30/30 | 30/30 | 0 | $0.10 |
| aime_2025_official | loop_t2 | 90.0 | 90.0 | 90.0 | 30/30 | 30/30 | 0 | $0.09 |
| aime_2025_official | loop_t3 | 96.7 | 96.7 | 96.7 | 30/30 | 30/30 | 0 | $0.10 |

## LoopCD arms (inference-time LoopCD-Hidden on the trained adapters)

The **same** trained adapter at the **same** depth as the plain arm, with the serving plugin's inference-time LoopCD-Hidden (arXiv:2610.02185) switched on at the vendored harness's setting for that depth (`third_party/loopedqwen/scripts/vllm_eval_v4_six_arm.py`: T=2 ω 0.20, T=3 ω 0.15, reference pass "first", RMS matching on). Thinking-mode generation only, as in that harness: the direct-answer suites (HumanEval+ / MBPP+ direct) run with ω 0. Nothing else changes (adapter, prompts, seeds, caps, sampling, graders), so every Δ below is the effect of exactly one inference-time setting. The adapters were trained without LoopCD. Protocol §1, §5, §7.

| arm | label | plain arm (same adapter, depth) | ω / reference pass (protocol) | ω recorded in summaries | reference pass recorded | cd_omega in the plugin's load lines (step log) | adapter checkpoint | summaries found |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| `loopcd_t2` | 2x + LoopCD | `loop_t2` | 0.2 / first | 0/0.2 | first | gpqa: 0.200; hb: 0.200; ref: 0.200 | `/dev/shm/runs/adapter_study/loop_t2/ckpt_best_alesha_v3.safetensors` | 12 |
| `loopcd_t3` | 3x + LoopCD | `loop_t3` | 0.15 / first | 0/0.15 | first | gpqa: 0.150; hb: 0.150; ref: 0.150 | `/dev/shm/runs/adapter_study/loop_t3/ckpt_best_alesha_v3.safetensors` | 12 |

The summaries record two ω values per arm by design: the protocol's for thinking-mode suites and 0 for the direct-answer suites.

Accuracy / score (%), pinned grader where one is involved; flags as in the full-protocol table:

| benchmark | 2x | 2x + LoopCD (ω 0.2) | Δ LoopCD − 2x | 3x | 3x + LoopCD (ω 0.15) | Δ LoopCD − 3x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond | 84.3 | 83.8 | -0.5 | 85.3 | 84.3 | -1.0 |
| HealthBench Professional † | 61.4 | 61.3 | -0.1 | 62.3 | 60.8 | -1.5 |
| AutomationBench (public) ‡ | 51.2 | 51.5 | +0.3 | 50.5 | 49.0 | -1.5 |
| HumanEval+ (direct) | 78.0 | 78.0 | +0.0 | 77.4 | 77.4 | +0.0 |
| MBPP+ (direct) | 76.7 | 77.5 | +0.8 | 77.2 | 76.5 | -0.8 |
| HumanEval+ (think) | 78.7 | 75.6 | -3.0 | 80.5 | 78.0 | -2.4 |
| MBPP+ (think) | 81.0 | 81.2 | +0.3 | 82.8 | 83.6 | +0.8 |
| HumanEvalFix (think) | 99.4 | 96.3 | -3.0 | 97.6 | 97.6 | +0.0 |
| MMLU-Pro (500) | 81.8 | 81.8 | +0.0 | 81.8 | 81.8 | +0.0 |
| LiveCodeBench v6 | 70.3 | 61.1 | -9.2 | 64.6 | 68.0 | +3.4 |
| AIME 2024 | 96.7 | 93.3 | -3.3 | 93.3 | 96.7 | +3.3 |
| AIME 2025 | 90.0 | 96.7 | +6.7 | 96.7 | 93.3 | -3.3 |

Mean new tokens per item / answers cut by the length cap (AutomationBench: tasks aborted). LoopCD-Hidden changes output length, so lengths are reported beside the scores:

| benchmark | 2x | 2x + LoopCD | 3x | 3x + LoopCD |
| --- | ---: | ---: | ---: | ---: |
| GPQA Diamond | 6,009 / 16 | 5,771 / 15 | 6,462 / 16 | 5,869 / 15 |
| HealthBench Professional † | 4,162 / 4 | 4,152 / 3 | 4,180 / 2 | 4,122 / 7 |
| AutomationBench (public) ‡ | 9,038 / 2 | 8,905 / 0 | 8,934 / 1 | 8,999 / 1 |
| HumanEval+ (direct) | 208 / 0 | 206 / 0 | 208 / 0 | 208 / 0 |
| MBPP+ (direct) | 133 / 2 | 137 / 3 | 138 / 3 | 133 / 4 |
| HumanEval+ (think) | 600 / 0 | 724 / 0 | 820 / 0 | 695 / 0 |
| MBPP+ (think) | 1,236 / 2 | 1,095 / 2 | 1,221 / 5 | 1,078 / 2 |
| HumanEvalFix (think) | 641 / 0 | 822 / 0 | 642 / 0 | 626 / 0 |
| MMLU-Pro (500) | 2,134 / 9 | 1,914 / 7 | 2,165 / 7 | 1,954 / 5 |
| LiveCodeBench v6 | 21,105 / 29 | 21,256 / 31 | 21,498 / 31 | 21,164 / 28 |
| AIME 2024 | 8,975 / 1 | 9,658 / 2 | 9,661 / 2 | 10,176 / 1 |
| AIME 2025 | 10,151 / 1 | 12,171 / 1 | 9,116 / 1 | 11,590 / 1 |

HealthBench Professional (%) under both graders, LoopCD off → on:

| pair | DeepSeek V4.1 Flash: off | DeepSeek V4.1 Flash: on | Δ | GPT-5.4 low: off | GPT-5.4 low: on | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2x + LoopCD | 61.4 | 61.3 | -0.1 | 59.5 | 60.8 | +1.2 |
| 3x + LoopCD | 62.3 | 60.8 | -1.5 | 61.4 | 59.8 | -1.6 |

Final-answer extraction for the LoopCD arms (accuracy %, both readers and the regex scorer):

| suite | arm | DeepSeek V4.1 Flash acc | GPT-5.4 low acc | regex acc | primary vs regex |
| --- | --- | ---: | ---: | ---: | ---: |
| gpqa_diamond | 2x + LoopCD | 83.8 | 83.8 | 85.9 | 192/198 |
| gpqa_diamond | 3x + LoopCD | 84.3 | 84.3 | 84.3 | 194/198 |
| mmlu_pro_500 | 2x + LoopCD | 81.8 | 81.8 | 82.4 | 497/500 |
| mmlu_pro_500 | 3x + LoopCD | 81.8 | 81.8 | 82.0 | 499/500 |
| aime_2024_official | 2x + LoopCD | 93.3 | 93.3 | 93.3 | 30/30 |
| aime_2024_official | 3x + LoopCD | 96.7 | 96.7 | 96.7 | 30/30 |
| aime_2025_official | 2x + LoopCD | 96.7 | 96.7 | 96.7 | 30/30 |
| aime_2025_official | 3x + LoopCD | 93.3 | 93.3 | 96.7 | 29/30 |

## GLM-5.4-style arm (plain recurrence with damp gates and LoRA, trained separately)

![full-protocol chart: the GLM-style adapter and the Rapid-MLX ablations vs stock](chart_full_protocol_other_arms.png)

A **separately trained adapter of a different recurrence**, modelled on GLM-5.4's "Loop Transformer" as publicly described (Z.ai has published no technical report; the public descriptions agree that the middle block of the network is run twice with shared weights, that each recurrent pass's residual update is scaled by a learned "damp gate", and that the shared block was trained further for the recurrence). Here the core L12..27 runs T=2 times as plain recurrence (pass 2 starts from pass 1's output; no workspace entry, no cross-pass mixers); the damp gate is one zero-initialised gate vector per extra pass over the 4 × 2048 residual stream, s₂ = s₁ + g ⊙ (F(s₁) − s₁) (tensor `residual_gates.0`), so the step-0 adapter is the stock model exactly as for the main arms; and the recipe's LoRA set (core extra-pass LoRA rank 16 including the MoE router, coda LoRA rank 16 on 8 layers) is trained from step 1 as the frozen-base surrogate of GLM's continued training of the shared block. Trainer mode `--loop-mode residual_refine` (vendored trainer, local patch), served by the plugin's `residual_refine` mode; the same data, 240 steps × 4 × 8,192 tokens, learning rates, schedule, seed and budget guard as the main arms, and the same prompts, seeds, caps, sampling and graders at evaluation. Two things differ from the 2x open-channel arm and cannot be separated here: the recurrence mechanism, and that the LoRA tensors are trained (the open-channel arms keep them at zero), because a shared block run twice without any weight adaptation has only the 8,192 gate entries to learn with. Simplifications of the reconstruction: one gate per pass instead of GLM's (reportedly) per-layer damping; pass 1 is the frozen stock block (GLM trains the shared weights themselves); LoRA stands in for continued training; GLM's inference-side KV-cache / sparse-attention index reuse is not reproduced. Protocol §1, §3, §7.

| arm | label | passes | main arm of the same depth | adapter checkpoint | served checkpoint's sidecar | mode in the plugin's load lines (step log) | cd_omega in the load lines | summaries found |
| --- | --- | ---: | --- | --- | --- | --- | --- | ---: |
| `glm_t2` | 2x GLM-style | 2 | `loop_t2` | `/dev/shm/runs/adapter_study/glm_t2/ckpt_best_alesha_v3.safetensors` | mode `residual_refine`, mixer layers [], T_max 2, LoRA rank 16 (router 16), coda LoRA rank 16 on 8 layers, step 240, SHA-256 `1237392badf618fd…` | gpqa: residual_refine; hb: residual_refine; ref: residual_refine | gpqa: 0.000; hb: 0.000; ref: 0.000 | 12 |

Accuracy / score (%), pinned grader where one is involved; flags as in the full-protocol table:

| benchmark | stock (1x) | 2x | 2x GLM-style | Δ 2x GLM-style − stock | Δ 2x GLM-style − 2x |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond | 82.3 | 84.3 | 81.8 | -0.5 | -2.5 |
| HealthBench Professional † | 61.3 | 61.4 | 61.3 | -0.0 | -0.1 |
| AutomationBench (public) ‡ | 53.0 | 51.2 | 50.8 | -2.2 | -0.3 |
| HumanEval+ (direct) | 78.7 | 78.0 | 77.4 | -1.2 | -0.6 |
| MBPP+ (direct) | 77.8 | 76.7 | 77.0 | -0.8 | +0.3 |
| HumanEval+ (think) | 78.7 | 78.7 | 78.7 | +0.0 | +0.0 |
| MBPP+ (think) | 82.0 | 81.0 | 82.0 | +0.0 | +1.1 |
| HumanEvalFix (think) | 97.0 | 99.4 | 95.7 | -1.2 | -3.7 |
| MMLU-Pro (500) | 81.2 | 81.8 | 81.8 | +0.6 | +0.0 |
| LiveCodeBench v6 | 68.0 | 70.3 | 66.9 | -1.1 | -3.4 |
| AIME 2024 | 93.3 | 96.7 | 93.3 | +0.0 | -3.3 |
| AIME 2025 | 96.7 | 90.0 | 93.3 | -3.3 | +3.3 |

Mean new tokens per item / answers cut by the length cap (AutomationBench: tasks aborted):

| benchmark | stock (1x) | 2x | 2x GLM-style |
| --- | ---: | ---: | ---: |
| GPQA Diamond | 6,635 / 20 | 6,009 / 16 | 6,845 / 18 |
| HealthBench Professional † | 4,283 / 5 | 4,162 / 4 | 4,617 / 12 |
| AutomationBench (public) ‡ | 9,079 / 1 | 9,038 / 2 | 9,831 / 2 |
| HumanEval+ (direct) | 203 / 0 | 208 / 0 | 202 / 0 |
| MBPP+ (direct) | 140 / 3 | 133 / 2 | 144 / 3 |
| HumanEval+ (think) | 694 / 0 | 600 / 0 | 1,009 / 0 |
| MBPP+ (think) | 1,235 / 2 | 1,236 / 2 | 1,237 / 4 |
| HumanEvalFix (think) | 551 / 0 | 641 / 0 | 720 / 0 |
| MMLU-Pro (500) | 2,206 / 9 | 2,134 / 9 | 2,188 / 7 |
| LiveCodeBench v6 | 21,547 / 32 | 21,105 / 29 | 23,004 / 37 |
| AIME 2024 | 10,078 / 2 | 8,975 / 1 | 10,827 / 2 |
| AIME 2025 | 9,561 / 1 | 10,151 / 1 | 12,198 / 1 |

HealthBench Professional (%) under both graders:

| arm | DeepSeek V4.1 Flash (primary) | GPT-5.4 low | Δ second − primary |
| --- | ---: | ---: | ---: |
| stock (1x) | 61.3 | 60.5 | -0.9 |
| 2x | 61.4 | 59.5 | -1.8 |
| 2x GLM-style | 61.3 | 60.6 | -0.7 |

Final-answer extraction for the GLM-style arm (accuracy %, both readers and the regex scorer):

| suite | arm | DeepSeek V4.1 Flash acc | GPT-5.4 low acc | regex acc | primary vs regex |
| --- | --- | ---: | ---: | ---: | ---: |
| gpqa_diamond | 2x GLM-style | 81.8 | 81.8 | 84.3 | 193/198 |
| mmlu_pro_500 | 2x GLM-style | 81.8 | 81.8 | 82.4 | 497/500 |
| aime_2024_official | 2x GLM-style | 93.3 | 93.3 | 93.3 | 30/30 |
| aime_2025_official | 2x GLM-style | 93.3 | 93.3 | 93.3 | 30/30 |

### GLM-style adapter: training

| adapter | steps done | wall time | train loss (last 20) | selected step | val nll T=1 (stock) | val nll at own depth | loop gain at own depth | damp gate mean |g| / max |g| (selected step) | LoRA B rms (selected step) | tensors / params in the served file |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2x GLM-style | 240 | 2 h 29 min | 0.1476 | 240 | 0.16613 | 0.16032 | 0.00582 | 0.0208 / 0.1026 | 0.00054 | 691 / 13,378,176 |

2x GLM-style — evaluated steps (bold = selected `ckpt_best`; `g` is the damp-gate vector of the extra pass, 8,192 entries, zero at step 0; the T=3 column re-applies the same gate and LoRA for an untrained third pass):

| step | nll T=1 (stock) | nll T=2 | loop gain T=2 | nll T=3 (untrained depth) | mean |g| | max |g| | mean g | LoRA B rms | grad norm (LoRA) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 0.16613 | 0.16242 | 0.00371 | 0.16209 | 0.0107 | 0.0341 | -0.0001 | 0.00020 | 0.0493 |
| 60 | 0.16613 | 0.16157 | 0.00456 | 0.16116 | 0.0129 | 0.0489 | 0.0000 | 0.00027 | 0.0266 |
| 80 | 0.16613 | 0.16096 | 0.00517 | 0.16079 | 0.0150 | 0.0638 | 0.0000 | 0.00034 | 0.0372 |
| 120 | 0.16613 | 0.16063 | 0.00550 | 0.16023 | 0.0179 | 0.0832 | 0.0002 | 0.00044 | 0.0302 |
| 160 | 0.16613 | 0.16056 | 0.00558 | 0.16003 | 0.0194 | 0.0940 | 0.0003 | 0.00049 | 0.0321 |
| 200 | 0.16613 | 0.16039 | 0.00574 | 0.15998 | 0.0204 | 0.1001 | 0.0003 | 0.00052 | 0.0404 |
| **240** | 0.16613 | 0.16032 | 0.00582 | 0.15991 | 0.0208 | 0.1026 | 0.0004 | 0.00054 | 0.0522 |

* **2x GLM-style** — checkpoints: ckpt_0040.safetensors, ckpt_0060.safetensors, ckpt_0080.safetensors, ckpt_0120.safetensors, ckpt_0160.safetensors, ckpt_0200.safetensors, ckpt_0240.safetensors, ckpt_best.safetensors, ckpt_final.safetensors; launch record: 2026-12-05T14:51:03Z main HEAD f724978750f7379105fe72f42059ea1e96787823 GPU 7 trainer blob dab7074a7928a8a7fbe9bad532fecb765775ec2e model blob 86950f78b3d3a3e380aa57770fdcb5c3c2b89083

Trainer / serving parity for `glm_t2/ckpt_best_alesha_v3.safetensors` (SHA-256 `1237392badf618fd…`, 62,780 supervised tokens; the probe of the like-for-like section):

| arm | depth | tokens | trainer anchor fwd | trainer live fwd | vLLM plugin | live − vLLM | mean abs per-item | max abs per-item |
|---|---|---|---|---|---|---|---|---|
| stock | 1 | 62780 | 0.16613 | 0.16613 | 0.16548 | 0.00065 | 0.00284 | 0.01729 |
| glm_t2 | 2 | 62780 | 0.16032 | 0.16032 | 0.15969 | 0.00063 | 0.00305 | 0.01988 |

## Rapid-MLX ablation (PLE table knocked out, QSA budget 8,192; batch-1 decode profile)

The post this ablation answers (Rapid-MLX, 2026-12-04) attributes Qwen4-35B-A3B's local slowness relative to Qwen3.6-35B to three architectural additions: 4-lane Hyper-Connections ("240 tiny toll booths per token", 31 % of its profile), the 20-billion-parameter PLE n-gram table ("+11 GB RAM") and QSA sparse attention (indexer overhead). Two of the three can be switched off at inference without retraining, so they are run as **lesions of the stock model** through the study's full protocol -- same prompts, seeds, caps, sampling and graders as the main arms -- and compared with stock: `abl_nople` knocks the PLE table's contribution out (the layer still runs; its output is replaced by its input), `abl_qsa8k` raises the QSA indexer budget from 2,048 to 8,192 tokens -- the largest this vLLM build's top-k kernels support (k = 2,048 blocks of 4; a budget covering the 24,576–69,632-token contexts, the originally intended dense arm, is not possible without new kernels) -- so attention is dense for sequences up to 8,192 tokens and four times less sparse beyond (the indexer still runs). A lesion measures how much the trained network **depends** on a component, not what a model trained without it would score. The Hyper-Connections cannot be removed from a trained network, so their cost is measured instead (below), together with the decode cost of the loop arms (T=2, T=3, the GLM-style arm) and of stock with its own MTP head as a draft. Everything here is PyTorch (vLLM CUDA kernels on this instance's GPUs; no MLX is used anywhere in the study): the post's MLX numbers are the claim under examination, not a measurement reproduced here. Protocol §1, §4, §7.

| arm | label | arm option | what it ablates | ple recorded | qsa_budget recorded (engine context) | engine evidence (plugin / readback lines in the step logs) | summaries found |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| `abl_nople` | stock − PLE | `ple=off` | PLE n-gram table contribution knocked out (layer runs, output replaced by its input) | off | — | gpqa: PLE knocked out (plugin); hb: PLE knocked out (plugin); ref: PLE knocked out (plugin); ab (serve log): PLE knocked out (plugin) | 2 |
| `abl_qsa8k` | stock, QSA budget 8,192 | `qsa_budget=8192` | QSA indexer budget 2,048 → 8,192 tokens (the largest the shipped top-k kernels support; dense up to 8,192 tokens, 4× beyond; indexer kept) | on | 8192 (ctx 24576); 8192 (ctx 40960); 8192 (ctx 65536); 8192 (ctx 69632) | gpqa: QSA budget 8192 (plugin), budget 8192 DOES NOT cover max_model_len 40960; hb: QSA budget 8192 (plugin), budget 8192 DOES NOT cover max_model_len 24576; ref: QSA budget 8192 (plugin), budget 8192 DOES NOT cover max_model_len 69632; ab (serve log): QSA budget 8192 (plugin) | 12 |

The QSA arm's budget is 8,192 tokens in every engine: this vLLM build's top-k kernels support k = 512, 1,024 or 2,048 blocks of 4 tokens only (budgets 2,048 / 4,096 / 8,192), so a budget covering the 24,576–69,632-token contexts is not possible without new kernels; 2,048 is the checkpoint's own.

Accuracy / score (%), pinned grader where one is involved; flags as in the full-protocol table:

| benchmark | stock (1x) | stock − PLE | Δ vs stock | stock, QSA budget 8,192 | Δ vs stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond | 82.3 | 30.8 (regex) | -51.5 | 84.8 (regex) | +2.5 |
| HealthBench Professional † | 61.3 | 11.0 | -50.3 | 60.6 | -0.7 |
| AutomationBench (public) ‡ | 53.0 | — | — | 51.5 | -1.5 |
| HumanEval+ (direct) | 78.7 | — | — | 78.0 | -0.6 |
| MBPP+ (direct) | 77.8 | — | — | 77.8 | +0.0 |
| HumanEval+ (think) | 78.7 | — | — | 79.3 | +0.6 |
| MBPP+ (think) | 82.0 | — | — | 81.2 | -0.8 |
| HumanEvalFix (think) | 97.0 | — | — | 96.3 | -0.6 |
| MMLU-Pro (500) | 81.2 | — | — | 80.8 (regex) | -0.4 |
| LiveCodeBench v6 | 68.0 | — | — | 64.0 | -4.0 |
| AIME 2024 | 93.3 | — | — | 93.3 (regex) | +0.0 |
| AIME 2025 | 96.7 | — | — | 100.0 (regex) | +3.3 |

Mean new tokens per item / answers cut by the length cap (AutomationBench: tasks aborted):

| benchmark | stock (1x) | stock − PLE | stock, QSA budget 8,192 |
| --- | ---: | ---: | ---: |
| GPQA Diamond | 6,635 / 20 | 20,366 / 100 | 6,116 / 15 |
| HealthBench Professional † | 4,283 / 5 | 12,550 / 333 | 4,283 / 7 |
| AutomationBench (public) ‡ | 9,079 / 1 | — | 10,419 / 3 |
| HumanEval+ (direct) | 203 / 0 | — | 202 / 0 |
| MBPP+ (direct) | 140 / 3 | — | 145 / 3 |
| HumanEval+ (think) | 694 / 0 | — | 1,098 / 1 |
| MBPP+ (think) | 1,235 / 2 | — | 1,023 / 3 |
| HumanEvalFix (think) | 551 / 0 | — | 556 / 0 |
| MMLU-Pro (500) | 2,206 / 9 | — | 2,154 / 11 |
| LiveCodeBench v6 | 21,547 / 32 | — | 22,342 / 37 |
| AIME 2024 | 10,078 / 2 | — | 10,871 / 2 |
| AIME 2025 | 9,561 / 1 | — | 10,561 / 1 |

HealthBench Professional (%) under both graders, stock → lesion:

| lesion | DeepSeek V4.1 Flash: stock | DeepSeek V4.1 Flash: lesion | Δ | GPT-5.4 low: stock | GPT-5.4 low: lesion | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stock − PLE | 61.3 | 11.0 | -50.3 | 60.5 | — | — |
| stock, QSA budget 8,192 | 61.3 | 60.6 | -0.7 | 60.5 | — | — |

Final-answer extraction for the lesion arms (accuracy %, both readers and the regex scorer):

| suite | arm | DeepSeek V4.1 Flash acc | GPT-5.4 low acc | regex acc | primary vs regex |
| --- | --- | ---: | ---: | ---: | ---: |
| gpqa_diamond | stock − PLE | — | — | 30.8 | — |
| gpqa_diamond | stock, QSA budget 8,192 | — | — | 84.8 | — |
| mmlu_pro_500 | stock, QSA budget 8,192 | — | — | 80.8 | — |
| aime_2024_official | stock, QSA budget 8,192 | — | — | 93.3 | — |
| aime_2025_official | stock, QSA budget 8,192 | — | — | 100.0 | — |

### Decode cost and kernel-time breakdown at batch 1

Measured by `bench/decode_profile.py` on NVIDIA RTX PRO 6000 Blackwell Server Edition (driver 615.71.09), vLLM `0.1.dev26393+gf247de72b`, torch `2.14.0+cu132`, with the study's engine settings (bench/common.py: max_model_len 40960, CUDA graphs for decode, FP8 indexer KV, PLE table on host / disk): batch size 1, greedy, `ignore_eos`, decode ms/token = (wall(prefill + D) − wall(prefill + 1)) / D over paired runs, median of the repeats. The post's numbers (48 vs 160 tok/s, 31 GB vs 20 GB) come from Apple silicon through MLX, so only the structure of the breakdown is comparable, not the absolute values. The checkpoint's PLE / n-gram tensors are 38.187 GiB on disk (137 tensors, BF16 38.187 GiB, I64 0.0 GiB) of a 105.842 GiB checkpoint.

Decode speed at batch 1 (D = 256 generated tokens per run):

| row | prompt tokens | decode ms/token (median) | min–max | tok/s | prefill + first token (s) | repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 257 | 6.70 | 6.70–6.71 | 149.2 | 0.05 | 5 |
| stock (1x) | 16,385 | 6.78 | 6.77–6.78 | 147.6 | 0.75 | 5 |
| stock − PLE | 257 | 6.70 | 6.69–6.72 | 149.2 | 0.04 | 5 |
| stock − PLE | 16,385 | 6.76 | 6.75–6.77 | 147.9 | 0.75 | 5 |
| stock, QSA 8,192 | 257 | 6.71 | 6.70–6.73 | 149.1 | 0.05 | 5 |
| stock, QSA 8,192 | 16,385 | 6.88 | 6.87–6.89 | 145.3 | 1.07 | 5 |
| 2x | 257 | 9.90 | 9.90–9.91 | 101.0 | 0.06 | 5 |
| 2x | 16,385 | 9.98 | 9.97–9.98 | 100.2 | 1.15 | 5 |
| 3x | 257 | 12.88 | 12.86–12.89 | 77.7 | 0.08 | 5 |
| 3x | 16,385 | 12.99 | 12.99–13.00 | 77.0 | 1.54 | 5 |
| 2x GLM-style | 257 | 9.66 | 9.65–9.67 | 103.5 | 0.06 | 5 |
| 2x GLM-style | 16,385 | 9.77 | 9.76–9.77 | 102.4 | 1.08 | 5 |
| stock + MTP draft (1 token; speed only) | 257 | 4.83 | 4.83–4.84 | 207.1 | 0.04 | 5 |
| stock + MTP draft (1 token; speed only) | 16,385 | 5.13 | 5.04–5.30 | 194.9 | 0.80 | 5 |

Memory (GiB) after the engine start (`allocated` includes the KV cache vLLM pre-allocates to its 0.90 utilisation target):

| row | model tensors on GPU | model tensors on host | PLE / n-gram tensors GPU / host | Hyper-Connection tensors (GPU) | allocated after start | GPU total | engine build (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 66.235 | 0.0 | 0.039 / 0.0 | 0.654 | 66.638 | 95.062 | 33.7 |
| stock − PLE | 66.235 | 0.0 | 0.039 / 0.0 | 0.654 | 66.638 | 95.062 | 33.5 |
| stock, QSA 8,192 | 66.235 | 0.0 | 0.039 / 0.0 | 0.654 | 66.731 | 95.062 | 34.1 |
| 2x | 65.594 | 0.0 | 0.039 / 0.0 | 0.654 | 65.923 | 95.062 | 29.8 |
| 3x | 65.768 | 0.0 | 0.039 / 0.0 | 0.654 | 66.097 | 95.062 | 31.8 |
| 2x GLM-style | 65.582 | 0.0 | 0.039 / 0.0 | 0.654 | 65.911 | 95.062 | 30.2 |
| stock + MTP draft (1 token; speed only) | 66.235 | 0.0 | 0.039 / 0.0 | 0.654 | 68.775 | 95.062 | 35.0 |

Share of GPU kernel time by component (%, torch-profiler CUDA kernel durations of a decode run, attributed by kernel name; `bench/decode_profile.py` KERNEL_CATEGORIES, every kernel's summed time is kept in the JSON):

| component | stock (1x) | stock − PLE | stock, QSA 8,192 | 2x | 3x | 2x GLM-style | stock + MTP draft (1 token; speed only) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hyper-Connection gated residuals (mix / combine, grouped norm) | 9.6 | 9.4 | 9.2 | 8.3 | 8.0 | 8.6 | 7.5 |
| MoE (experts, router, shared expert) | 19.0 | 19.1 | 19.0 | 17.1 | 16.6 | 17.5 | 19.6 |
| GatedDeltaNet linear attention | 2.6 | 2.6 | 2.6 | 2.3 | 2.3 | 2.4 | 2.8 |
| QSA indexer + top-k selection | 1.2 | 1.2 | 1.2 | 1.0 | 1.0 | 1.1 | 1.0 |
| QSA sparse attention | 0.9 | 0.9 | 1.1 | 0.9 | 0.8 | 0.8 | 0.8 |
| PLE n-gram layer | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| norms | 0.5 | 0.5 | 0.5 | 0.4 | 0.4 | 0.5 | 0.0 |
| dense GEMMs (projections, lm head) | 64.1 | 64.2 | 64.2 | 64.8 | 65.0 | 65.7 | 66.1 |
| sampling | 0.2 | 0.3 | 0.3 | 0.2 | 0.1 | 0.2 | 0.4 |
| copies / memsets | 0.5 | 0.6 | 0.5 | 2.3 | 2.7 | 2.0 | 0.7 |
| rotary | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| other (unattributed) | 1.2 | 1.2 | 1.2 | 2.5 | 3.0 | 1.3 | 1.1 |
| GPU kernel time per generated token (ms) | 8.16 | 8.14 | 8.14 | 12.81 | 17.00 | 12.61 | 6.24 |
| summed kernel time ÷ wall time (above 100 % when kernels overlap on several streams) | 112 % | 112 % | 112 % | 119 % | 122 % | 120 % | 101 % |
| kernel launches in the profiled run | 155,894 | 156,022 | 155,894 | 288,778 | 403,742 | 269,190 | 94,719 |
| tokens generated in the profiled run | 128 | 128 | 128 | 128 | 128 | 128 | 128 |

Largest unattributed kernels per row: `stock`: `void vllm::act_and_mul_kernel<c10::BFloat16, __nv_` 0.76%; `void at::native::index_elementwise_kernel<128, 4, ` 0.08%; `void at::native::index_elementwise_kernel<128, 4, ` 0.07% · `abl_nople`: `void vllm::act_and_mul_kernel<c10::BFloat16, __nv_` 0.77%; `void at::native::index_elementwise_kernel<128, 4, ` 0.08%; `void at::native::index_elementwise_kernel<128, 4, ` 0.07% · `abl_qsa8k`: `void vllm::act_and_mul_kernel<c10::BFloat16, __nv_` 0.78%; `void at::native::index_elementwise_kernel<128, 4, ` 0.08%; `void at::native::index_elementwise_kernel<128, 4, ` 0.07% · `loop_t2`: `void vllm::act_and_mul_kernel<c10::BFloat16, __nv_` 0.72%; `void at::native::reduce_kernel<512, 1, at::native:` 0.37%; `void at::native::vectorized_elementwise_kernel<4, ` 0.32% · `loop_t3`: `void vllm::act_and_mul_kernel<c10::BFloat16, __nv_` 0.69%; `void at::native::reduce_kernel<512, 1, at::native:` 0.51%; `void at::native::vectorized_elementwise_kernel<4, ` 0.47% · `glm_t2`: `void vllm::act_and_mul_kernel<c10::BFloat16, __nv_` 0.73%; `void at::native::reduce_kernel<512, 1, at::native:` 0.06%; `void at::native::index_elementwise_kernel<128, 4, ` 0.05% · `stock_mtp1`: `void vllm::act_and_mul_kernel<c10::BFloat16, __nv_` 0.54%; `void at::native::index_elementwise_kernel<128, 4, ` 0.09%; `void at::native::index_elementwise_kernel<128, 4, ` 0.06%


Switch verification before the runs (`bench/ablation_smoke.py`, 2026-12-05T16:03:09Z, context 69632): OK — engine qsa builds and generates; OK — engine stock builds and generates; OK — engine ple builds and generates; OK — QSA budget 8192 == stock on prompts within the 2048-token budget (first greedy token); OK — ple=off changes the output (the layer contributes) — passed.


### Ablation completeness and protocol checks

* `gpqa_diamond` / `abl_nople`: **regex score only** -- the LLM-read grade (`gpqa_diamond_abl_nople.llm_summary.json`) is missing
* `gpqa_diamond` / `abl_qsa8k`: **regex score only** -- the LLM-read grade (`gpqa_diamond_abl_qsa8k.llm_summary.json`) is missing
* `aime_2024_official` / `abl_qsa8k`: **regex score only** -- the LLM-read grade (`aime_2024_official_abl_qsa8k.llm_summary.json`) is missing
* `aime_2025_official` / `abl_qsa8k`: **regex score only** -- the LLM-read grade (`aime_2025_official_abl_qsa8k.llm_summary.json`) is missing
* `mmlu_pro_500` / `abl_qsa8k`: **regex score only** -- the LLM-read grade (`mmlu_pro_500_abl_qsa8k.llm_summary.json`) is missing
* second grader (GPT-5.4 (low)): HealthBench summary for `abl_nople` missing (`/dev/shm/bench/adapter_study/healthbench_gpt54low/healthbench_pro_abl_nople.summary.json`)
* second grader (GPT-5.4 (low)): `gpqa_diamond` / `abl_nople` extraction summary missing (`/dev/shm/bench/adapter_study/abl_nople/gpqa_diamond_gpt54low/gpqa_diamond_abl_nople.llm_summary.json`)
* second grader (GPT-5.4 (low)): `mmlu_pro_500` / `abl_nople` extraction summary missing (`/dev/shm/bench/adapter_study/abl_nople/ref_suites_gpt54low/mmlu_pro_500_abl_nople.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2024_official` / `abl_nople` extraction summary missing (`/dev/shm/bench/adapter_study/abl_nople/ref_suites_gpt54low/aime_2024_official_abl_nople.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2025_official` / `abl_nople` extraction summary missing (`/dev/shm/bench/adapter_study/abl_nople/ref_suites_gpt54low/aime_2025_official_abl_nople.llm_summary.json`)
* second grader (GPT-5.4 (low)): HealthBench summary for `abl_qsa8k` missing (`/dev/shm/bench/adapter_study/healthbench_gpt54low/healthbench_pro_abl_qsa8k.summary.json`)
* second grader (GPT-5.4 (low)): `gpqa_diamond` / `abl_qsa8k` extraction summary missing (`/dev/shm/bench/adapter_study/abl_qsa8k/gpqa_diamond_gpt54low/gpqa_diamond_abl_qsa8k.llm_summary.json`)
* second grader (GPT-5.4 (low)): `mmlu_pro_500` / `abl_qsa8k` extraction summary missing (`/dev/shm/bench/adapter_study/abl_qsa8k/ref_suites_gpt54low/mmlu_pro_500_abl_qsa8k.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2024_official` / `abl_qsa8k` extraction summary missing (`/dev/shm/bench/adapter_study/abl_qsa8k/ref_suites_gpt54low/aime_2024_official_abl_qsa8k.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2025_official` / `abl_qsa8k` extraction summary missing (`/dev/shm/bench/adapter_study/abl_qsa8k/ref_suites_gpt54low/aime_2025_official_abl_qsa8k.llm_summary.json`)

## FP8 serving pass (every arm served from the official FP8 checkpoint with the same adapters)

![full-protocol chart on FP8](chart_full_protocol_fp8.png)

Author's instruction of 2026-12-05 (≈ 21:40 UTC): "Can you run everything in fp8 to compare the results" -- "You don't have to train it can you just load the trained ones with fp8?". Every arm of this report is served a second time from the official FP8 checkpoint `Qwen/Qwen4-35B-A3B-FP8` (snapshot `4d35041f…`: FP8 block-quantized weights in 128 × 128 blocks with dynamic FP8 activations and the PLE n-gram table stored in FP8; the embeddings, `lm_head`, the Hyper-Connection mixers, the GatedDeltaNet projections, the shared experts, the routers and the QSA projections stay unquantized) with the **same adapters, prompts, seeds, caps, sampling, engine settings and graders** -- nothing is retrained. The base is the arm option `base=fp8` (tags `<arm>_fp8`), recorded in every summary as `base` / `model_dir` and verified in process (`bench/common.py check_base`: vLLM must have resolved quantization `fp8` from the checkpoint's config and serve that path) and in the AutomationBench serve log (vLLM's engine-init `quantization=fp8`); the PLE table is host-offloaded for both bases. Two readings: the **stock pair** is the quantization's own effect under this protocol; an **adapter pair** is the same adapter under a train/serve mismatch -- every adapter was trained against the BF16 base's activations -- which the parity table below quantifies before the benchmarks. Each FP8 arm is one generation run per benchmark like every other arm, and AutomationBench's sampling is unpaired. Protocol §1 (FP8 serving pass), §7, §8.

| FP8 arm | label | BF16 arm | mode / passes / adapter recorded | switches recorded | base / model recorded | engine evidence (in-process check, serve log) | summaries FP8 / BF16 |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| `stock_fp8` | stock (1x) | `stock` | stock/1/none | cd_omega=0, ple=on, qsa_budget=— | fp8 / FP8 snapshot | gpqa: base fp8 verified: quantization=fp8, FP8 snapshot; hb: base fp8 verified: quantization=fp8, FP8 snapshot; ref: base fp8 verified: quantization=fp8, FP8 snapshot; ab (serve log): server model = FP8 snapshot, server quantization=fp8 | 11 / 12 |
| `loop_t2_fp8` | 2x | `loop_t2` | looped/2/ckpt_best_alesha_v3.safetensors | cd_omega=0, ple=on, qsa_budget=— | fp8 / FP8 snapshot | gpqa: base fp8 verified: quantization=fp8, FP8 snapshot; hb: base fp8 verified: quantization=fp8, FP8 snapshot; ref: base fp8 verified: quantization=fp8, FP8 snapshot | 11 / 12 |
| `loop_t3_fp8` | 3x | `loop_t3` | looped/3/ckpt_best_alesha_v3.safetensors | cd_omega=0, ple=on, qsa_budget=— | fp8 / FP8 snapshot | gpqa: base fp8 verified: quantization=fp8, FP8 snapshot; hb: base fp8 verified: quantization=fp8, FP8 snapshot; ref: base fp8 verified: quantization=fp8, FP8 snapshot | 11 / 12 |
| `glm_t2_fp8` | 2x GLM-style | `glm_t2` | looped/2/ckpt_best_alesha_v3.safetensors | cd_omega=0, ple=on, qsa_budget=— | fp8 / FP8 snapshot | gpqa: base fp8 verified: quantization=fp8, FP8 snapshot; hb: base fp8 verified: quantization=fp8, FP8 snapshot; ref: base fp8 verified: quantization=fp8, FP8 snapshot | 11 / 12 |
| `loopcd_t2_fp8` | 2x + LoopCD | `loopcd_t2` | looped/2/ckpt_best_alesha_v3.safetensors | cd_omega=0.2, ple=on, qsa_budget=— | fp8 / FP8 snapshot | gpqa: base fp8 verified: quantization=fp8, FP8 snapshot; hb: base fp8 verified: quantization=fp8, FP8 snapshot; ref: base fp8 verified: quantization=fp8, FP8 snapshot | 1 / 12 |
| `loopcd_t3_fp8` | 3x + LoopCD | `loopcd_t3` | looped/3/ckpt_best_alesha_v3.safetensors | cd_omega=0.15, ple=on, qsa_budget=— | fp8 / FP8 snapshot | gpqa: base fp8 verified: quantization=fp8, FP8 snapshot; hb: base fp8 verified: quantization=fp8, FP8 snapshot; ref: base fp8 verified: quantization=fp8, FP8 snapshot | 1 / 12 |
| `abl_nople_fp8` | stock − PLE | `abl_nople` | stock/1/none | cd_omega=0, ple=off, qsa_budget=— | fp8 / FP8 snapshot | gpqa: base fp8 verified: quantization=fp8, FP8 snapshot; hb: base fp8 verified: quantization=fp8, FP8 snapshot | 1 / 2 |
| `abl_qsa8k_fp8` | stock, QSA 8,192 | `abl_qsa8k` | stock/1/none | cd_omega=0, ple=on, qsa_budget=8192 | fp8 / FP8 snapshot | gpqa: base fp8 verified: quantization=fp8, FP8 snapshot; hb: base fp8 verified: quantization=fp8, FP8 snapshot | 1 / 12 |

Accuracy / score (%), pinned grader where one is involved, each arm on the BF16 snapshot and on the FP8 checkpoint; flags as in the full-protocol table.

Main arms:

| benchmark | stock (1x) BF16 | stock (1x) FP8 | Δ FP8−BF16 | 2x BF16 | 2x FP8 | Δ FP8−BF16 | 3x BF16 | 3x FP8 | Δ FP8−BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond | 82.3 | 82.8 | +0.5 | 84.3 | 84.3 | +0.0 | 85.3 | 84.8 (regex) | -0.5 |
| HealthBench Professional † | 61.3 | 61.2 | -0.1 | 61.4 | 60.7 | -0.7 | 62.3 | 63.0 | +0.7 |
| AutomationBench (public) ‡ | 53.0 | — | — | 51.2 | — | — | 50.5 | — | — |
| HumanEval+ (direct) | 78.7 | 79.9 | +1.2 | 78.0 | 76.8 | -1.2 | 77.4 | 78.7 | +1.2 |
| MBPP+ (direct) | 77.8 | 77.8 | +0.0 | 76.7 | 76.5 | -0.3 | 77.2 | 78.6 | +1.3 |
| HumanEval+ (think) | 78.7 | 81.1 | +2.4 | 78.7 | 78.7 | +0.0 | 80.5 | 76.8 | -3.7 |
| MBPP+ (think) | 82.0 | 81.5 | -0.5 | 81.0 | 82.8 | +1.8 | 82.8 | 82.0 | -0.8 |
| HumanEvalFix (think) | 97.0 | 98.8 | +1.8 | 99.4 | 97.6 | -1.8 | 97.6 | 97.0 | -0.6 |
| MMLU-Pro (500) | 81.2 | 83.0 | +1.8 | 81.8 | 81.6 | -0.2 | 81.8 | 82.0 (regex) | +0.2 |
| LiveCodeBench v6 | 68.0 | 68.6 | +0.6 | 70.3 | 68.0 | -2.3 | 64.6 | 66.9 | +2.3 |
| AIME 2024 | 93.3 | 93.3 | +0.0 | 96.7 | 93.3 | -3.3 | 93.3 | 93.3 (regex) | +0.0 |
| AIME 2025 | 96.7 | 96.7 | +0.0 | 90.0 | 93.3 | +3.3 | 96.7 | 96.7 (regex) | +0.0 |

GLM-style and LoopCD arms:

| benchmark | 2x GLM-style BF16 | 2x GLM-style FP8 | Δ FP8−BF16 | 2x + LoopCD BF16 | 2x + LoopCD FP8 | Δ FP8−BF16 | 3x + LoopCD BF16 | 3x + LoopCD FP8 | Δ FP8−BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond | 81.8 | 87.4 (regex) | +5.6 | 83.8 | 88.9 (regex) | +5.0 | 84.3 | 83.3 (regex) | -1.0 |
| HealthBench Professional † | 61.3 | 61.8 | +0.5 | 61.3 | — | — | 60.8 | — | — |
| AutomationBench (public) ‡ | 50.8 | — | — | 51.5 | — | — | 49.0 | — | — |
| HumanEval+ (direct) | 77.4 | 78.0 | +0.6 | 78.0 | — | — | 77.4 | — | — |
| MBPP+ (direct) | 77.0 | 77.0 | +0.0 | 77.5 | — | — | 76.5 | — | — |
| HumanEval+ (think) | 78.7 | 76.8 | -1.8 | 75.6 | — | — | 78.0 | — | — |
| MBPP+ (think) | 82.0 | 83.9 | +1.8 | 81.2 | — | — | 83.6 | — | — |
| HumanEvalFix (think) | 95.7 | 98.2 | +2.4 | 96.3 | — | — | 97.6 | — | — |
| MMLU-Pro (500) | 81.8 | 82.6 (regex) | +0.8 | 81.8 | — | — | 81.8 | — | — |
| LiveCodeBench v6 | 66.9 | 65.1 | -1.7 | 61.1 | — | — | 68.0 | — | — |
| AIME 2024 | 93.3 | 96.7 (regex) | +3.3 | 93.3 | — | — | 96.7 | — | — |
| AIME 2025 | 93.3 | 90.0 (regex) | -3.3 | 96.7 | — | — | 93.3 | — | — |

Rapid-MLX lesions:

| benchmark | stock − PLE BF16 | stock − PLE FP8 | Δ FP8−BF16 | stock, QSA 8,192 BF16 | stock, QSA 8,192 FP8 | Δ FP8−BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond | 30.8 (regex) | 30.3 (regex) | -0.5 | 84.8 (regex) | 85.9 (regex) | +1.0 |
| HealthBench Professional † | 11.0 | — | — | 60.6 | — | — |
| AutomationBench (public) ‡ | — | — | — | 51.5 | — | — |
| HumanEval+ (direct) | — | — | — | 78.0 | — | — |
| MBPP+ (direct) | — | — | — | 77.8 | — | — |
| HumanEval+ (think) | — | — | — | 79.3 | — | — |
| MBPP+ (think) | — | — | — | 81.2 | — | — |
| HumanEvalFix (think) | — | — | — | 96.3 | — | — |
| MMLU-Pro (500) | — | — | — | 80.8 (regex) | — | — |
| LiveCodeBench v6 | — | — | — | 64.0 | — | — |
| AIME 2024 | — | — | — | 93.3 (regex) | — | — |
| AIME 2025 | — | — | — | 100.0 (regex) | — | — |

Mean Δ FP8−BF16 per arm (percentage points, benchmarks with both runs): stock (1x): +0.70 over 11 benchmarks (range -0.5 … +2.4); 2x: -0.42 over 11 benchmarks (range -3.3 … +3.3); 3x: +0.02 over 11 benchmarks (range -3.7 … +2.3); 2x GLM-style: +0.74 over 11 benchmarks (range -3.3 … +5.6); 2x + LoopCD: +5.05 over 1 benchmarks (range +5.0 … +5.0); 3x + LoopCD: -1.01 over 1 benchmarks (range -1.0 … -1.0); stock − PLE: -0.51 over 1 benchmarks (range -0.5 … -0.5); stock, QSA 8,192: +1.01 over 1 benchmarks (range +1.0 … +1.0).


The question the pass answers for the adapters -- does each arm's gain over stock hold when both are served in FP8 (percentage points, each base's own stock as the reference):

| benchmark | Δ 2x−stock BF16 | FP8 | Δ 3x−stock BF16 | FP8 | Δ GLM−stock BF16 | FP8 | Δ 2x+CD−stock BF16 | FP8 | Δ 3x+CD−stock BF16 | FP8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond | +2.0 | +1.5 | +3.0 | +2.0 | -0.5 | +4.5 | +1.5 | +6.1 | +2.0 | +0.5 |
| HealthBench Professional † | +0.1 | -0.5 | +1.0 | +1.9 | -0.0 | +0.6 | +0.0 | — | -0.5 | — |
| AutomationBench (public) ‡ | -1.8 | — | -2.5 | — | -2.2 | — | -1.5 | — | -4.0 | — |
| HumanEval+ (direct) | -0.6 | -3.0 | -1.2 | -1.2 | -1.2 | -1.8 | -0.6 | — | -1.2 | — |
| MBPP+ (direct) | -1.1 | -1.3 | -0.5 | +0.8 | -0.8 | -0.8 | -0.3 | — | -1.3 | — |
| HumanEval+ (think) | +0.0 | -2.4 | +1.8 | -4.3 | +0.0 | -4.3 | -3.0 | — | -0.6 | — |
| MBPP+ (think) | -1.1 | +1.3 | +0.8 | +0.5 | +0.0 | +2.4 | -0.8 | — | +1.6 | — |
| HumanEvalFix (think) | +2.4 | -1.2 | +0.6 | -1.8 | -1.2 | -0.6 | -0.6 | — | +0.6 | — |
| MMLU-Pro (500) | +0.6 | -1.4 | +0.6 | -1.0 | +0.6 | -0.4 | +0.6 | — | +0.6 | — |
| LiveCodeBench v6 | +2.3 | -0.6 | -3.4 | -1.7 | -1.1 | -3.4 | -6.9 | — | +0.0 | — |
| AIME 2024 | +3.3 | +0.0 | +0.0 | +0.0 | +0.0 | +3.3 | +0.0 | — | +3.3 | — |
| AIME 2025 | -6.7 | -3.3 | +0.0 | +0.0 | -3.3 | -6.7 | +0.0 | — | -3.3 | — |

Mean new tokens per item / answers cut by the length cap (AutomationBench: tasks aborted), main arms, BF16 and FP8:

| benchmark | stock BF16 | stock FP8 | 2x BF16 | 2x FP8 | 3x BF16 | 3x FP8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPQA Diamond | 6,635 / 20 | 6,387 / 18 | 6,009 / 16 | 5,669 / 13 | 6,462 / 16 | 5,325 / 13 |
| HealthBench Professional † | 4,283 / 5 | 4,296 / 4 | 4,162 / 4 | 4,134 / 8 | 4,180 / 2 | 4,146 / 6 |
| AutomationBench (public) ‡ | 9,079 / 1 | — | 9,038 / 2 | — | 8,934 / 1 | — |
| HumanEval+ (direct) | 203 / 0 | 205 / 0 | 208 / 0 | 203 / 0 | 208 / 0 | 206 / 0 |
| MBPP+ (direct) | 140 / 3 | 144 / 3 | 133 / 2 | 129 / 4 | 138 / 3 | 128 / 2 |
| HumanEval+ (think) | 694 / 0 | 862 / 0 | 600 / 0 | 814 / 0 | 820 / 0 | 593 / 0 |
| MBPP+ (think) | 1,235 / 2 | 1,006 / 1 | 1,236 / 2 | 1,117 / 2 | 1,221 / 5 | 990 / 3 |
| HumanEvalFix (think) | 551 / 0 | 651 / 0 | 641 / 0 | 625 / 0 | 642 / 0 | 582 / 0 |
| MMLU-Pro (500) | 2,206 / 9 | 1,930 / 6 | 2,134 / 9 | 1,920 / 7 | 2,165 / 7 | 2,026 / 5 |
| LiveCodeBench v6 | 21,547 / 32 | 21,454 / 31 | 21,105 / 29 | 21,860 / 32 | 21,498 / 31 | 20,098 / 26 |
| AIME 2024 | 10,078 / 2 | 10,075 / 2 | 8,975 / 1 | 10,650 / 2 | 9,661 / 2 | 9,041 / 2 |
| AIME 2025 | 9,561 / 1 | 13,030 / 1 | 10,151 / 1 | 10,149 / 1 | 9,116 / 1 | 9,753 / 1 |

HealthBench Professional (%) under both graders, BF16 → FP8:

| arm | DeepSeek V4.1 Flash: BF16 | DeepSeek V4.1 Flash: FP8 | Δ | GPT-5.4 low: BF16 | GPT-5.4 low: FP8 | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 61.3 | 61.2 | -0.1 | 60.5 | 59.8 | -0.7 |
| 2x | 61.4 | 60.7 | -0.7 | 59.5 | — | — |
| 3x | 62.3 | 63.0 | +0.7 | 61.4 | — | — |
| 2x GLM-style | 61.3 | 61.8 | +0.5 | 60.6 | — | — |
| 2x + LoopCD | 61.3 | — | — | 60.8 | — | — |
| 3x + LoopCD | 60.8 | — | — | 59.8 | — | — |
| stock − PLE | 11.0 | — | — | — | — | — |
| stock, QSA 8,192 | 60.6 | — | — | — | — | — |

Final-answer extraction for the FP8 arms (accuracy %, both readers and the regex scorer):

| suite | arm | DeepSeek V4.1 Flash acc | GPT-5.4 low acc | regex acc | primary vs regex |
| --- | --- | ---: | ---: | ---: | ---: |
| gpqa_diamond | stock (1x) | 82.8 | 82.8 | 85.3 | 193/198 |
| gpqa_diamond | 2x | 84.3 | — | 86.9 | 191/198 |
| gpqa_diamond | 3x | — | — | 84.8 | — |
| gpqa_diamond | 2x GLM-style | — | — | 87.4 | — |
| gpqa_diamond | 2x + LoopCD | — | — | 88.9 | — |
| gpqa_diamond | 3x + LoopCD | — | — | 83.3 | — |
| gpqa_diamond | stock − PLE | — | — | 30.3 | — |
| gpqa_diamond | stock, QSA 8,192 | — | — | 85.9 | — |
| mmlu_pro_500 | stock (1x) | 83.0 | 83.0 | 83.6 | 497/500 |
| mmlu_pro_500 | 2x | 81.6 | — | 82.2 | 497/500 |
| mmlu_pro_500 | 3x | — | — | 82.0 | — |
| mmlu_pro_500 | 2x GLM-style | — | — | 82.6 | — |
| aime_2024_official | stock (1x) | 93.3 | 93.3 | 93.3 | 30/30 |
| aime_2024_official | 2x | 93.3 | — | 93.3 | 30/30 |
| aime_2024_official | 3x | — | — | 93.3 | — |
| aime_2024_official | 2x GLM-style | — | — | 96.7 | — |
| aime_2025_official | stock (1x) | 96.7 | 96.7 | 96.7 | 30/30 |
| aime_2025_official | 2x | 93.3 | — | 93.3 | 30/30 |
| aime_2025_official | 3x | — | — | 96.7 | — |
| aime_2025_official | 2x GLM-style | — | — | 90.0 | — |

### Parity under FP8: the BF16-trained adapters on FP8 weights

Teacher-forced NLL (nats/token) of the trainer's 48 held-out `val` rows (`scripts/study/parity.sh BASE=fp8`: the trainer's own BF16 figure, then vLLM on the BF16 snapshot and on the FP8 checkpoint, for the stock engine and for the adapter at its depth). The adapter's FP8 column against the trainer column is the train/serve mismatch; the loop gain is stock minus adapter under each base (positive = the adapter lowers the NLL); the last two columns are the largest per-item deviation from the trainer's figure.

| adapter | depth | tokens | trainer (BF16) | stock vLLM BF16 | stock vLLM FP8 | Δ stock | adapter vLLM BF16 | adapter vLLM FP8 | Δ adapter | loop gain BF16 | loop gain FP8 | max |Δ| item BF16 | max |Δ| item FP8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| looped T=2 (`loop_t2`) | 2 | 62,780 | 0.15789 | 0.16544 | 0.16859 | +0.00315 | 0.15747 | 0.16064 | +0.00317 | +0.00797 | +0.00795 | 0.00808 | 0.01894 |
| looped T=3 (`loop_t3`) | 3 | 62,780 | 0.15807 | 0.16547 | 0.16877 | +0.00330 | 0.15717 | 0.16113 | +0.00396 | +0.00830 | +0.00764 | 0.00696 | 0.02675 |
| GLM-style T=2 (`glm_t2`) | 2 | 62,780 | 0.16032 | 0.16548 | 0.16863 | +0.00315 | 0.15969 | 0.16341 | +0.00372 | +0.00579 | +0.00522 | 0.01988 | 0.02364 |

### Decode cost at batch 1 on the FP8 checkpoint

Decode ms/token (median) of each profiled row on the BF16 snapshot and on the FP8 checkpoint, same settings (one GPU, batch 1, PLE table on host):

| row | prompt tokens | BF16 ms/token | FP8 ms/token | FP8 / BF16 |
| --- | ---: | ---: | ---: | ---: |
| stock (1x) | 257 | 6.70 | 6.32 | 0.943 |
| stock (1x) | 16,385 | 6.78 | 6.42 | 0.947 |
| stock − PLE | 257 | 6.70 | 6.32 | 0.943 |
| stock − PLE | 16,385 | 6.76 | 6.41 | 0.948 |
| stock, QSA 8,192 | 257 | 6.71 | 6.34 | 0.945 |
| stock, QSA 8,192 | 16,385 | 6.88 | 6.55 | 0.951 |
| 2x | 257 | 9.90 | 9.44 | 0.954 |
| 2x | 16,385 | 9.98 | 9.55 | 0.957 |

Memory (GiB) after the engine start, BF16 → FP8:

| row | model tensors on GPU BF16 | FP8 | model tensors on host BF16 | FP8 | allocated after start BF16 | FP8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 66.235 | 36.469 | 0.0 | 0.0 | 66.638 | 37.716 |
| stock − PLE | 66.235 | 36.469 | 0.0 | 0.0 | 66.638 | 37.716 |
| stock, QSA 8,192 | 66.235 | 36.469 | 0.0 | 0.0 | 66.731 | 37.81 |
| 2x | 65.594 | 35.828 | 0.0 | 0.0 | 65.923 | 37.001 |

Measured by `bench/decode_profile.py` on NVIDIA RTX PRO 6000 Blackwell Server Edition (driver 615.71.09), vLLM `0.1.dev26393+gf247de72b`, torch `2.14.0+cu132`, with the study's engine settings (bench/common.py: max_model_len 40960, CUDA graphs for decode, FP8 indexer KV, PLE table on host / disk): batch size 1, greedy, `ignore_eos`, decode ms/token = (wall(prefill + D) − wall(prefill + 1)) / D over paired runs, median of the repeats. The post's numbers (48 vs 160 tok/s, 31 GB vs 20 GB) come from Apple silicon through MLX, so only the structure of the breakdown is comparable, not the absolute values. The checkpoint's PLE / n-gram tensors are 19.113 GiB on disk (138 tensors, BF16 0.039 GiB, F8_E4M3 19.074 GiB, I64 0.0 GiB) of a 56.025 GiB checkpoint.

Decode speed at batch 1 (D = 256 generated tokens per run):

| row | prompt tokens | decode ms/token (median) | min–max | tok/s | prefill + first token (s) | repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 257 | 6.32 | 6.32–6.33 | 158.2 | 0.05 | 5 |
| stock (1x) | 16,385 | 6.42 | 6.42–6.42 | 155.8 | 0.62 | 5 |
| stock − PLE | 257 | 6.32 | 6.31–6.33 | 158.3 | 0.05 | 5 |
| stock − PLE | 16,385 | 6.41 | 6.41–6.42 | 156.0 | 0.63 | 5 |
| stock, QSA 8,192 | 257 | 6.34 | 6.33–6.36 | 157.8 | 0.05 | 5 |
| stock, QSA 8,192 | 16,385 | 6.55 | 6.54–6.55 | 152.7 | 0.95 | 5 |
| 2x | 257 | 9.44 | 9.44–9.45 | 105.9 | 0.08 | 5 |
| 2x | 16,385 | 9.55 | 9.54–9.56 | 104.7 | 0.99 | 5 |

Memory (GiB) after the engine start (`allocated` includes the KV cache vLLM pre-allocates to its 0.90 utilisation target):

| row | model tensors on GPU | model tensors on host | PLE / n-gram tensors GPU / host | Hyper-Connection tensors (GPU) | allocated after start | GPU total | engine build (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 36.469 | 0.0 | 0.039 / 0.0 | 0.654 | 37.716 | 95.062 | 36.8 |
| stock − PLE | 36.469 | 0.0 | 0.039 / 0.0 | 0.654 | 37.716 | 95.062 | 36.8 |
| stock, QSA 8,192 | 36.469 | 0.0 | 0.039 / 0.0 | 0.654 | 37.81 | 95.062 | 37.2 |
| 2x | 35.828 | 0.0 | 0.039 / 0.0 | 0.654 | 37.001 | 95.062 | 33.0 |

Share of GPU kernel time by component (%, torch-profiler CUDA kernel durations of a decode run, attributed by kernel name; `bench/decode_profile.py` KERNEL_CATEGORIES, every kernel's summed time is kept in the JSON):

| component | stock (1x) | stock − PLE | stock, QSA 8,192 | 2x |
| --- | ---: | ---: | ---: | ---: |
| Hyper-Connection gated residuals (mix / combine, grouped norm) | 10.1 | 10.1 | 9.9 | 8.7 |
| MoE (experts, router, shared expert) | 2.1 | 2.1 | 2.1 | 2.0 |
| GatedDeltaNet linear attention | 2.8 | 2.8 | 2.8 | 2.5 |
| QSA indexer + top-k selection | 1.2 | 1.2 | 1.2 | 1.1 |
| QSA sparse attention | 1.0 | 1.0 | 1.2 | 0.9 |
| PLE n-gram layer | 0.1 | 0.1 | 0.1 | 0.1 |
| norms | 0.5 | 0.5 | 0.5 | 0.5 |
| dense GEMMs (projections, lm head) | 70.9 | 70.9 | 70.8 | 70.5 |
| sampling | 0.2 | 0.3 | 0.3 | 0.2 |
| copies / memsets | 6.9 | 6.9 | 6.9 | 8.1 |
| rotary | 0.0 | 0.0 | 0.0 | 0.0 |
| other (unattributed) | 4.1 | 4.1 | 4.1 | 5.5 |
| GPU kernel time per generated token (ms) | 7.78 | 7.78 | 7.79 | 11.86 |
| summed kernel time ÷ wall time (above 100 % when kernels overlap on several streams) | 110 % | 110 % | 110 % | 113 % |
| kernel launches in the profiled run | 186,998 | 187,126 | 186,998 | 332,170 |
| tokens generated in the profiled run | 128 | 128 | 128 | 128 |

Largest unattributed kernels per row: `stock_fp8`: `void per_token_group_quant_8bit_register_kernel<c1` 1.81%; `_silu_mul_quant_fp8_packed_kernel` 1.16%; `void vllm::act_and_mul_kernel<c10::BFloat16, __nv_` 0.68% · `abl_nople_fp8`: `void per_token_group_quant_8bit_register_kernel<c1` 1.8%; `_silu_mul_quant_fp8_packed_kernel` 1.16%; `void vllm::act_and_mul_kernel<c10::BFloat16, __nv_` 0.69% · `abl_qsa8k_fp8`: `void per_token_group_quant_8bit_register_kernel<c1` 1.81%; `_silu_mul_quant_fp8_packed_kernel` 1.17%; `void vllm::act_and_mul_kernel<c10::BFloat16, __nv_` 0.67% · `loop_t2_fp8`: `void per_token_group_quant_8bit_register_kernel<c1` 1.65%; `_silu_mul_quant_fp8_packed_kernel` 1.1%; `void vllm::act_and_mul_kernel<c10::BFloat16, __nv_` 0.73%


Rows not profiled (yet): 3x, 2x GLM-style, stock + MTP draft (1 token; speed only).


### FP8 pass completeness and protocol checks

* `gpqa_diamond` / `abl_nople_fp8`: **regex score only** -- the LLM-read grade (`gpqa_diamond_abl_nople_fp8.llm_summary.json`) is missing
* `gpqa_diamond` / `abl_qsa8k_fp8`: **regex score only** -- the LLM-read grade (`gpqa_diamond_abl_qsa8k_fp8.llm_summary.json`) is missing
* `gpqa_diamond` / `glm_t2_fp8`: **regex score only** -- the LLM-read grade (`gpqa_diamond_glm_t2_fp8.llm_summary.json`) is missing
* `aime_2024_official` / `glm_t2_fp8`: **regex score only** -- the LLM-read grade (`aime_2024_official_glm_t2_fp8.llm_summary.json`) is missing
* `aime_2025_official` / `glm_t2_fp8`: **regex score only** -- the LLM-read grade (`aime_2025_official_glm_t2_fp8.llm_summary.json`) is missing
* `mmlu_pro_500` / `glm_t2_fp8`: **regex score only** -- the LLM-read grade (`mmlu_pro_500_glm_t2_fp8.llm_summary.json`) is missing
* `gpqa_diamond` / `loop_t3_fp8`: **regex score only** -- the LLM-read grade (`gpqa_diamond_loop_t3_fp8.llm_summary.json`) is missing
* `aime_2024_official` / `loop_t3_fp8`: **regex score only** -- the LLM-read grade (`aime_2024_official_loop_t3_fp8.llm_summary.json`) is missing
* `aime_2025_official` / `loop_t3_fp8`: **regex score only** -- the LLM-read grade (`aime_2025_official_loop_t3_fp8.llm_summary.json`) is missing
* `mmlu_pro_500` / `loop_t3_fp8`: **regex score only** -- the LLM-read grade (`mmlu_pro_500_loop_t3_fp8.llm_summary.json`) is missing
* `gpqa_diamond` / `loopcd_t2_fp8`: **regex score only** -- the LLM-read grade (`gpqa_diamond_loopcd_t2_fp8.llm_summary.json`) is missing
* `gpqa_diamond` / `loopcd_t3_fp8`: **regex score only** -- the LLM-read grade (`gpqa_diamond_loopcd_t3_fp8.llm_summary.json`) is missing
* second grader (GPT-5.4 (low)): HealthBench summary for `loop_t2_fp8` missing (`/dev/shm/bench/adapter_study/healthbench_gpt54low/healthbench_pro_loop_t2_fp8.summary.json`)
* second grader (GPT-5.4 (low)): `gpqa_diamond` / `loop_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loop_t2_fp8/gpqa_diamond_gpt54low/gpqa_diamond_loop_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `mmlu_pro_500` / `loop_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loop_t2_fp8/ref_suites_gpt54low/mmlu_pro_500_loop_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2024_official` / `loop_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loop_t2_fp8/ref_suites_gpt54low/aime_2024_official_loop_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2025_official` / `loop_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loop_t2_fp8/ref_suites_gpt54low/aime_2025_official_loop_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): HealthBench summary for `loop_t3_fp8` missing (`/dev/shm/bench/adapter_study/healthbench_gpt54low/healthbench_pro_loop_t3_fp8.summary.json`)
* second grader (GPT-5.4 (low)): `gpqa_diamond` / `loop_t3_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loop_t3_fp8/gpqa_diamond_gpt54low/gpqa_diamond_loop_t3_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `mmlu_pro_500` / `loop_t3_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loop_t3_fp8/ref_suites_gpt54low/mmlu_pro_500_loop_t3_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2024_official` / `loop_t3_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loop_t3_fp8/ref_suites_gpt54low/aime_2024_official_loop_t3_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2025_official` / `loop_t3_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loop_t3_fp8/ref_suites_gpt54low/aime_2025_official_loop_t3_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): HealthBench summary for `glm_t2_fp8` missing (`/dev/shm/bench/adapter_study/healthbench_gpt54low/healthbench_pro_glm_t2_fp8.summary.json`)
* second grader (GPT-5.4 (low)): `gpqa_diamond` / `glm_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/glm_t2_fp8/gpqa_diamond_gpt54low/gpqa_diamond_glm_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `mmlu_pro_500` / `glm_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/glm_t2_fp8/ref_suites_gpt54low/mmlu_pro_500_glm_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2024_official` / `glm_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/glm_t2_fp8/ref_suites_gpt54low/aime_2024_official_glm_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2025_official` / `glm_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/glm_t2_fp8/ref_suites_gpt54low/aime_2025_official_glm_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): HealthBench summary for `loopcd_t2_fp8` missing (`/dev/shm/bench/adapter_study/healthbench_gpt54low/healthbench_pro_loopcd_t2_fp8.summary.json`)
* second grader (GPT-5.4 (low)): `gpqa_diamond` / `loopcd_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loopcd_t2_fp8/gpqa_diamond_gpt54low/gpqa_diamond_loopcd_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `mmlu_pro_500` / `loopcd_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loopcd_t2_fp8/ref_suites_gpt54low/mmlu_pro_500_loopcd_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2024_official` / `loopcd_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loopcd_t2_fp8/ref_suites_gpt54low/aime_2024_official_loopcd_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2025_official` / `loopcd_t2_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loopcd_t2_fp8/ref_suites_gpt54low/aime_2025_official_loopcd_t2_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): HealthBench summary for `loopcd_t3_fp8` missing (`/dev/shm/bench/adapter_study/healthbench_gpt54low/healthbench_pro_loopcd_t3_fp8.summary.json`)
* second grader (GPT-5.4 (low)): `gpqa_diamond` / `loopcd_t3_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loopcd_t3_fp8/gpqa_diamond_gpt54low/gpqa_diamond_loopcd_t3_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `mmlu_pro_500` / `loopcd_t3_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loopcd_t3_fp8/ref_suites_gpt54low/mmlu_pro_500_loopcd_t3_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2024_official` / `loopcd_t3_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loopcd_t3_fp8/ref_suites_gpt54low/aime_2024_official_loopcd_t3_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2025_official` / `loopcd_t3_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/loopcd_t3_fp8/ref_suites_gpt54low/aime_2025_official_loopcd_t3_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): HealthBench summary for `abl_nople_fp8` missing (`/dev/shm/bench/adapter_study/healthbench_gpt54low/healthbench_pro_abl_nople_fp8.summary.json`)
* second grader (GPT-5.4 (low)): `gpqa_diamond` / `abl_nople_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/abl_nople_fp8/gpqa_diamond_gpt54low/gpqa_diamond_abl_nople_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `mmlu_pro_500` / `abl_nople_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/abl_nople_fp8/ref_suites_gpt54low/mmlu_pro_500_abl_nople_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2024_official` / `abl_nople_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/abl_nople_fp8/ref_suites_gpt54low/aime_2024_official_abl_nople_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2025_official` / `abl_nople_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/abl_nople_fp8/ref_suites_gpt54low/aime_2025_official_abl_nople_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): HealthBench summary for `abl_qsa8k_fp8` missing (`/dev/shm/bench/adapter_study/healthbench_gpt54low/healthbench_pro_abl_qsa8k_fp8.summary.json`)
* second grader (GPT-5.4 (low)): `gpqa_diamond` / `abl_qsa8k_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/abl_qsa8k_fp8/gpqa_diamond_gpt54low/gpqa_diamond_abl_qsa8k_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `mmlu_pro_500` / `abl_qsa8k_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/abl_qsa8k_fp8/ref_suites_gpt54low/mmlu_pro_500_abl_qsa8k_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2024_official` / `abl_qsa8k_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/abl_qsa8k_fp8/ref_suites_gpt54low/aime_2024_official_abl_qsa8k_fp8.llm_summary.json`)
* second grader (GPT-5.4 (low)): `aime_2025_official` / `abl_qsa8k_fp8` extraction summary missing (`/dev/shm/bench/adapter_study/abl_qsa8k_fp8/ref_suites_gpt54low/aime_2025_official_abl_qsa8k_fp8.llm_summary.json`)

## Strict scoring: every reference-suite output under a 32,768-token budget, stop-only, and the two fixed LiveCodeBench subsets

The strict rule (`bench/strict_rule.py`): a completion counts only if the suite's own grader accepted it, it stopped by itself and it used at most 32,768 new tokens. This study's own protocol allows 65,536 new tokens on LiveCodeBench and AIME and 32,768 on HumanEvalFix and reads AIME's final answer with an LLM grader, so the two numbers of a cell below differ by what the fixed budget discards. LiveCodeBench v6 is also scored on two fixed subsets of its 175 problems: a seeded stratified draw of 60 (15 easy / 18 medium / 27 hard) and the vendored harness's fixed list of 33 hard problems (8 medium / 25 hard). The re-scoring (`scripts/study/rescore_strict.py`, launcher `scripts/study/strict_rescore.sh`) is read-only over the per-item records; only the rule and the subsets change -- temperature (1.0), prompts, precision and adapters stay this study's. The published headline table above is drawn from the same JSONs.


**BF16 arms.**

Correct answers at this study's cap → under the strict rule (32,768 new tokens, stop-only):

| suite (n) | stock (1x) | 2x | 3x | 2x + LoopCD | 3x + LoopCD | 2x GLM-style |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LiveCodeBench v6 (175) | 119 → 102 (−17) | 123 → 106 (−17) | 113 → 99 (−14) | 107 → 94 (−13) | 119 → 102 (−17) | 117 → 104 (−13) |
| AIME 2024 (30) | 28 → 28 | 29 → 28 (−1) | 29 → 28 (−1) | 28 → 28 | 29 → 28 (−1) | 28 → 26 (−2) |
| AIME 2025 (30) | 29 → 29 | 27 → 26 (−1) | 29 → 28 (−1) | 29 → 27 (−2) | 29 → 26 (−3) | 28 → 26 (−2) |
| HumanEval+ think (164) | 129 → 129 | 129 → 129 | 132 → 132 | 124 → 124 | 128 → 128 | 129 → 129 |
| MBPP+ think (378) | 310 → 310 | 306 → 306 | 313 → 313 | 307 → 307 | 316 → 316 | 310 → 310 |
| HumanEvalFix (164) | 159 → 159 | 163 → 163 | 160 → 160 | 158 → 158 | 160 → 160 | 157 → 157 |
| MMLU-Pro 500 | 408 → 406 (−2) | 412 → 409 (−3) | 411 → 409 (−2) | 412 → 409 (−3) | 410 → 409 (−1) | 412 → 409 (−3) |
| HumanEval+ direct (164) | 129 → 129 | 128 → 128 | 127 → 127 | 128 → 128 | 127 → 127 | 127 → 127 |
| MBPP+ direct (378) | 294 → 293 (−1) | 290 → 289 (−1) | 292 → 292 | 293 → 293 | 289 → 289 | 291 → 291 |

Paired against stock on the same items, wins / losses at this study's cap (and under the strict rule):

| suite (n) | 2x | 3x | 2x + LoopCD | 3x + LoopCD | 2x GLM-style |
| --- | ---: | ---: | ---: | ---: | ---: |
| LiveCodeBench v6 (175) | +19 / −15 (strict +14 / −10) | +12 / −18 (strict +11 / −14) | +15 / −27 (strict +14 / −22) | +14 / −14 (strict +14 / −14) | +14 / −16 (strict +13 / −11) |
| AIME 2024 (30) | +1 / −0 (strict +0 / −0) | +1 / −0 (strict +0 / −0) | +0 / −0 (strict +0 / −0) | +1 / −0 (strict +0 / −0) | +0 / −0 (strict +0 / −2) |
| AIME 2025 (30) | +0 / −2 (strict +0 / −3) | +0 / −0 (strict +0 / −1) | +0 / −0 (strict +0 / −2) | +1 / −1 (strict +0 / −3) | +0 / −1 (strict +0 / −3) |
| HumanEval+ think (164) | +5 / −5 (strict +5 / −5) | +7 / −4 (strict +7 / −4) | +3 / −8 (strict +3 / −8) | +6 / −7 (strict +6 / −7) | +4 / −4 (strict +4 / −4) |
| MBPP+ think (378) | +13 / −17 (strict +13 / −17) | +15 / −12 (strict +15 / −12) | +8 / −11 (strict +8 / −11) | +11 / −5 (strict +11 / −5) | +10 / −10 (strict +10 / −10) |
| HumanEvalFix (164) | +5 / −1 (strict +5 / −1) | +4 / −3 (strict +4 / −3) | +3 / −4 (strict +3 / −4) | +4 / −3 (strict +4 / −3) | +4 / −6 (strict +4 / −6) |
| MMLU-Pro 500 | +16 / −12 (strict +15 / −12) | +18 / −15 (strict +17 / −14) | +21 / −17 (strict +19 / −16) | +20 / −18 (strict +20 / −17) | +20 / −16 (strict +18 / −15) |
| HumanEval+ direct (164) | +2 / −3 (strict +2 / −3) | +0 / −2 (strict +0 / −2) | +1 / −2 (strict +1 / −2) | +0 / −2 (strict +0 / −2) | +0 / −2 (strict +0 / −2) |
| MBPP+ direct (378) | +7 / −11 (strict +7 / −11) | +9 / −11 (strict +9 / −10) | +10 / −11 (strict +11 / −11) | +6 / −11 (strict +6 / −10) | +12 / −15 (strict +12 / −14) |

**LiveCodeBench v6, stratified 60** (60 of the 175 v6 problems; 15 easy / 18 medium / 27 hard). This study's outputs on exactly these problems:

| arm | correct at 65,536 | correct under the strict rule | > 32,768 tok | truncated at 65,536 | mean tokens | passes easy / medium / hard | paired vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 41 (68.3 %) | 37 (61.7 %) | 16 | 11 | 19,453 | 15 / 14 / 12 | — |
| 2x | 46 (76.7 %) | 40 (66.7 %) | 14 | 8 | 18,122 | 14 / 14 / 18 | +7 / −2 (strict +6 / −3) |
| 3x | 42 (70.0 %) | 36 (60.0 %) | 17 | 9 | 18,817 | 13 / 15 / 14 | +4 / −3 (strict +3 / −4) |
| 2x + LoopCD | 39 (65.0 %) | 35 (58.3 %) | 15 | 9 | 19,629 | 14 / 14 / 11 | +6 / −8 (strict +6 / −8) |
| 3x + LoopCD | 41 (68.3 %) | 37 (61.7 %) | 14 | 8 | 18,968 | 13 / 14 / 14 | +5 / −5 (strict +5 / −5) |
| 2x GLM-style | 44 (73.3 %) | 39 (65.0 %) | 16 | 11 | 21,217 | 14 / 14 / 16 | +6 / −3 (strict +5 / −3) |

**LiveCodeBench v6, hard 33** (33 of the 175 v6 problems; 0 easy / 8 medium / 25 hard). This study's outputs on exactly these problems:

| arm | correct at 65,536 | correct under the strict rule | > 32,768 tok | truncated at 65,536 | mean tokens | passes easy / medium / hard | paired vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 12 (36.4 %) | 11 (33.3 %) | 19 | 17 | 39,491 | 0 / 7 / 5 | — |
| 2x | 19 (57.6 %) | 14 (42.4 %) | 19 | 14 | 39,452 | 0 / 8 / 11 | +8 / −1 (strict +3 / −0) |
| 3x | 15 (45.5 %) | 13 (39.4 %) | 19 | 15 | 38,689 | 0 / 8 / 7 | +4 / −1 (strict +2 / −0) |
| 2x + LoopCD | 13 (39.4 %) | 11 (33.3 %) | 19 | 15 | 38,956 | 0 / 7 / 6 | +4 / −3 (strict +2 / −2) |
| 3x + LoopCD | 16 (48.5 %) | 11 (33.3 %) | 19 | 12 | 38,134 | 0 / 7 / 9 | +6 / −2 (strict +2 / −2) |
| 2x GLM-style | 14 (42.4 %) | 13 (39.4 %) | 19 | 18 | 40,248 | 0 / 8 / 6 | +4 / −2 (strict +3 / −1) |

**FP8 arms (the same adapters served on the official FP8 checkpoint).**

Correct answers at this study's cap → under the strict rule (32,768 new tokens, stop-only):

| suite (n) | stock (1x) | 2x | 3x |
| --- | ---: | ---: | ---: |
| LiveCodeBench v6 (175) | 120 → 110 (−10) | 119 → 103 (−16) | 117 → 106 (−11) |
| AIME 2024 (30) | 28 → 28 | 28 → 27 (−1) | 28 → 28 |
| AIME 2025 (30) | 29 → 26 (−3) | 28 → 27 (−1) | 29 → 29 |
| HumanEval+ think (164) | 133 → 133 | 129 → 129 | 126 → 126 |
| MBPP+ think (378) | 308 → 308 | 313 → 313 | 310 → 310 |
| HumanEvalFix (164) | 162 → 162 | 160 → 160 | 159 → 159 |
| MMLU-Pro 500 | 418 → 415 (−3) | 411 → 408 (−3) | 410 → 409 (−1) |
| HumanEval+ direct (164) | 131 → 131 | 126 → 126 | 129 → 129 |
| MBPP+ direct (378) | 294 → 293 (−1) | 289 → 289 | 297 → 297 |

**LiveCodeBench v6, stratified 60** (60 of the 175 v6 problems; 15 easy / 18 medium / 27 hard). This study's outputs on exactly these problems:

| arm | correct at 65,536 | correct under the strict rule | > 32,768 tok | truncated at 65,536 | mean tokens | passes easy / medium / hard | paired vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 41 (68.3 %) | 39 (65.0 %) | 13 | 9 | 19,025 | 14 / 13 / 14 | — |
| 2x | 43 (71.7 %) | 38 (63.3 %) | 16 | 10 | 20,613 | 14 / 15 / 14 | — |
| 3x | 40 (66.7 %) | 37 (61.7 %) | 13 | 7 | 16,858 | 13 / 15 / 12 | — |

**LiveCodeBench v6, hard 33** (33 of the 175 v6 problems; 0 easy / 8 medium / 25 hard). This study's outputs on exactly these problems:

| arm | correct at 65,536 | correct under the strict rule | > 32,768 tok | truncated at 65,536 | mean tokens | passes easy / medium / hard | paired vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (1x) | 13 (39.4 %) | 11 (33.3 %) | 19 | 14 | 39,646 | 0 / 7 / 6 | — |
| 2x | 13 (39.4 %) | 11 (33.3 %) | 20 | 17 | 39,516 | 0 / 7 / 6 | — |
| 3x | 13 (39.4 %) | 11 (33.3 %) | 19 | 14 | 39,127 | 0 / 8 / 5 | — |

## Protocol

* Sampling follows the Qwen4-35B-A3B model card: thinking mode temperature 1.0 / top_p 0.95 / top_k 20; direct (non-thinking) mode temperature 0.7 / top_p 0.80 / top_k 20 / presence 1.5; reference suites use the vendored suite's own temperature (greedy for direct suites). Caps: GPQA 32,768 new tokens; HealthBench 16,384; reference thinking suites 32,768 (HumanEval+/MBPP+ think, HumanEvalFix, MMLU-Pro) or 65,536 (LiveCodeBench, AIME); direct suites 2,048; AutomationBench 65,536-token context, no per-turn cap.
* Engine (identical for every arm): vLLM `qwen4` build, BF16 weights (the FP8 serving pass: the official FP8 checkpoint, every other setting identical), one GPU, `compilation_config={mode:0, cudagraph_mode:FULL_DECODE_ONLY}`, `gdn_prefill_backend=triton`, FP8 indexer KV, PLE n-gram table on host/disk, no prefix caching, seed 0; the OpenAI server runs with `--tokenizer-mode qwen4` for every arm. The loop arms load the vendored `LoopedQwen4MoeForCausalLM` plugin (upstream 33bc0da) (`VLLM_LOOPED_CKPT`, `VLLM_LOOPED_NUM_PASSES`, `VLLM_LOOPED_CD_OMEGA=0.0`; the LoopCD arms start with the arm's omega and `VLLM_LOOPED_CD_REF=first` and set omega per batch, thinking-mode generation only; the GLM-style arm's checkpoint switches the plugin to its `residual_refine` mode through the sidecar, omega 0.0); the stock arm runs vLLM's own Qwen4 classes. The ablation arms run the stock classes with the vendored plugin's env-guarded `qwen4_ablation` switches (`VLLM_QWEN4_ABLATE_PLE=1`; `hf_overrides text_config.indexer_budget` verified through `VLLM_QWEN4_QSA_BUDGET`), bit-exact stock when unset.
* LLM grading: `deepseek/deepseek-v4.1-flash-1017` via OpenRouter, provider pinned to Google, `reasoning_effort=max` (the highest level), endpoint-default sampling, a deterministic seed per call, every call logged with response id, usage and cost; the key is handed to processes on stdin and never enters the grader sandbox. No verdict anywhere in this study comes from Qwen4, and no model other than the stock Qwen4-35B-A3B itself produced training data (self-distillation).
* Code grading (reference suites) and the distillation's execution verification run as the unprivileged `grader` user; every generated-code interpreter is capped at 4 GiB address space, 30 s CPU, 64 MiB files, one BLAS/OpenMP thread (`scripts/as_grader.sh`, `scripts/sandbox_sitecustomize.py`).
* Nothing in the recipe, the sampling or the caps differs between arms; each arm is one topology in its own engine.

## Benchmarks deliberately not run

* VideoIndex v1.1 — removed from scope by the user (data deleted).
* DeepSWE v1.1, Terminal-Bench 4.1, NL2Repo, APEX-Agents v1.1 — need Docker/container sandboxes this
  unprivileged container cannot run.
* Work360, AA-Briefcase Elo, FrontierCode-AA 2.0, Chartography, AutomationBench-AA — private harnesses
  / gated; not reproducible outside their owners. (Public AutomationBench §5.4 is the substitute.)
* HealthBench Professional is run with a non-official grader (stock Qwen4, see §5.2).

Qwen's published figures for these benchmarks, for the record (the chart of the Qwen/Qwen4-35B-A3B model card, read 2026-12-06; this study ran none of them): DeepSWE v1.1 61.8; Terminal Bench 4.1 21.2 (cited from Artificial Analysis); FrontierCode-AA 2.0 16.1 (cited from Artificial Analysis); NL2Repo 51.7; Work360 42.9 (Qwen's built-in benchmark); APEX Agents v1.1 59 (cited from the Mercor leaderboard); AA-Briefcase v1.1 (Elo) 1486 Elo (cited from Artificial Analysis); Chartography 27.8 (min_pixels 4096×32×32 (card note)); VideoIndex 52.9. The three benchmarks of that chart that this study did run (GPQA, HealthBench Professional, AutomationBench) are compared with their published figures in the headline table.

