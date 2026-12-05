# Protocol: LLM-graded three-adapter study of Looped Qwen4-35B-A3B

Written for an independent audit. Every number below is reproducible from the files named; nothing in this
study is scored by the model under test or by its base model.

## 1. Question and design

Does a looped adapter (prelude layers 0-11 once, core layers 12-27 repeated T times with a gated workspace,
coda 28-39 once) beat a *matched* single-pass adapter at equal training budget, and how does that depend on T?

Four arms share one base model (`Qwen/Qwen4-35B-A3B`, snapshot `849378c8…`) and one serving engine per topology:

| arm | topology | SFT | RL | stop-guard |
|---|---|---|---|---|
| `stock` | base model, no adapter | – | – | – |
| `control_t1` | d = 1, LoRA on the same layers, inter-pass channel shut (`forward_control_t1`) | `--train-control-t1` | `--policy-control-t1` | `--train-control-t1` |
| `loop_t2` | T = 2 | `--force-passes 2` | `--t2-prob 1.0` (every group at T = 2) | `--force-passes 2` |
| `loop_t3` | T = 3 | `--force-passes 3` | `--t2-prob 0.0` (every group at T = 3) | `--force-passes 3` |

The flags in the table are the **only** differences between the three adapters. Everything else is the v3 / v3.1
recipe of `scripts/run_v3_recipe.sh` unchanged: Stage 1A (600 steps, seq 2048, 2 NCCL ranks = effective batch 2),
Stage 1B (600 steps, seq 4096), Stage 2 GSPO (480 prompts × G = 6 rollouts, 250 update steps), v3.1 stop-guard
(200 steps, `--lam-stop 0.50`), identical LoRA ranks (16), mixer rank 128, learning rates, loss weights, data files,
seeds (trainer seed 0, RL seed 42) and token caps. The driver that enforces this is `scripts/run_adapter_study.sh`;
the per-adapter flags enter the recipe only through its `RECIPE_EXTRA_SFT / _ROLLOUTS / _UPDATE` hooks.

## 2. Teacher: Qwen3.8-Max 0902 (no self-distillation)

* Model `qwen/qwen3.8-max-0902` through OpenRouter, provider pinned to **Alibaba** (`allow_fallbacks: false`;
  every response's provider is checked and a mismatch is a reject), `reasoning_effort: "max"`, no temperature sent
  (the endpoint's default sampling), a deterministic per-call `seed`, `include_reasoning`, usage with cost.
  Client: `scripts/openrouter_client.py` (retries with back-off on 5xx / 429 / network errors, pause on 402).
* `reasoning_effort: "max"` is accepted by the endpoint and is the pinned level. Repeated-sample probe
  (`scripts/openrouter_effort_probe.py`, n = 5 per cell, 12,288-token cap, 40 calls, $1.62,
  `/dev/shm/data/teacher_traces/effort_probe.keep.json`): mean reasoning tokens on a verified math item
  low 2,032 ± 499, high 2,236 ± 133, xhigh 2,497 ± 431, **max 2,620 ± 402** (all 20 answers correct); on the KodCode item
  low finished in 2,813 ± 940 tokens while every high / xhigh / max sample ran into the 12,288-token cap (`finish_reason:
  length`), so the three upper levels cannot be separated on that item, and the max–xhigh gap on the math item is within
  sampling noise. The study pins the highest spelling the API offers, `max`.
* Generator `scripts/distill_teacher_traces.py`: the same decontaminated prompt pool as the previous (discarded)
  self-distillation run — 4,632 prompts (code 2,639, bug-fix 247, boxed math 946, invoice tool-use 800; 111 prompts
  scrubbed for benchmark overlap; pool id hash `ed7d017dc5bbefca`). Per prompt K = 3 thinking samples; a
  deterministic 35 % subset also gets K = 2 direct (no-think) samples. Every candidate is **verified by execution or
  exact answer match** (`verify_rlvr_item`: unit tests for code and bug-fix, boxed integer for math, expected tool
  calls for invoices); among verified candidates the **shortest in student tokens** is kept (Qwen4 tokenizer, same
  accounting as the SFT builder). Rejections (API error, provider mismatch, truncated, empty answer, control-marker
  leak, think shorter than 400 chars, no verified candidate) are logged in `rejects.jsonl`; every call in `ledger.jsonl`
  (response id, usage, cost, seed, request hash; no text). Direct rows keep the answer only (the discarded
  reasoning length is recorded).
* Output `/dev/shm/data/teacher_traces/traces.jsonl` (+ `candidates.jsonl`, `manifest.json` with argv, pool audit and the
  final summary).

## 3. SFT pool

`scripts/build_qwen4_sft_dataset.py --traces <teacher traces> --out-dir /dev/shm/data/v3_teacher` (defaults, seed 42):
teacher rows (`source = teacher_distill:<domain>:qwen/qwen3.8-max-0902`) plus the recipe's **programmatic**
verified items from the vendored v3 generators (bug-repair, execution traces, optimisation tasks: templated reasoning,
no model involved — the builder runs on CPU in seconds), token caps 120–6,000, 2k / 4k / 4k-curated splits, n-gram
decontamination against the benchmark strings. Manifest and SHA-256 sums are kept next to the files. The RL prompt pool
`rlvr_pool.jsonl` (2,993 KodCode / LeetCode / MBPP problems with unit tests, plus the seeded bug-repair / math /
tool-use generators) contains prompts and tests only — no model output — and is shared by all arms.

## 4. RL reward: LLM judge

`third_party/loopedqwen/scripts/train_v3_rlvr.py --judge llm`: for every stock T = 1 probe and every group rollout
the judge (`scripts/llm_rlvr_judge.py`) sees the problem, the harness's grading key (reference integer, expected
tool calls, or the unit tests) and the policy's full text, and answers with a JSON `PASS` / `FAIL` verdict
(`response_format: json_object`, `reasoning_effort: max`, deterministic seed). **The judge verdict is the reward**;
the execution verdict is computed and logged beside it (`judge_grades.jsonl`, agreement statistics in
`judge_summary.json`). Reward shaping is the recipe's v3 rule unchanged (+1 pass, +0.30 when the stock T = 1 probe
failed, +0.08 clean stop, token-compression bonus against the stock probe, −0.25 premature `</think>`).
Smoke results (2026-12-05, smoke adapters trained on `/dev/shm/data/_smoke_v3_teacher`, judge pinned to
`qwen/qwen3.8-max-0902` @ Alibaba, `reasoning_effort: max`): the rollout stage of every arm ran end to end with the
judge as the reward (40 prompts x G = 4, 205 judged trajectories per arm; 205/205 agreement with the execution
verdict for control, loop T = 2 and loop T = 3; $1.12-1.23 per arm), and the loop T = 3 arm continued through the
GSPO update and the stop-guard. A larger control rollout (160 prompts x G = 4, 800 judged trajectories) agreed with
execution on 790/800 (98.75 %); 18 judge responses could not be parsed and fell back to the execution verdict, 33
trajectories failed the pre-check, and the driver's judge gate rejected that run.

## 5. Evaluation

Benchmarks: GPQA Diamond (198), HealthBench Professional (525 conversations, non-official grader), AutomationBench
public, and nine reference suites (HumanEval+ direct/think, MBPP+ direct/think, HumanEvalFix, MMLU-Pro-500,
LiveCodeBench v6, AIME 2024, AIME 2025). Generation: `bench/run_arm_sweep.sh` (one engine = one topology; stock
and adapters use identical prompts, seeds, caps and `VLLM_LOOPED_CD_OMEGA=0.0`). Every row stores the full completion.

Grading — no verdict comes from Qwen4:

| suite | verdict |
|---|---|
| code suites, LiveCodeBench, HumanEvalFix | execution against the suites' tests (grader sandbox) |
| AutomationBench | harness assertions |
| GPQA, MMLU-Pro, AIME | **The LLM grader reads off the final answer** (`bench/llm_answer_grade.py`: extraction only, never solving; a response whose `<think>` never closes has no answer), exact match with the gold key; the regex verdict is stored beside every row and the agreement is reported |
| HealthBench Professional | **The LLM grader answers the simple-evals rubric template verbatim**, one call per rubric item, one re-sample for an unreadable verdict (`bench/healthbench_pro.py grade --grader llm`); every call's reasoning and verdict stored |

Smoke tests on the installed code (copies of stock rows; outputs under `/dev/shm/bench/_smoke_*`, which `make_results.py` never
reads): HealthBench grader on 3 examples, 8 rubric calls, all verdicts parsed, $0.024; extraction on 8 rows per suite: GPQA 8 / 8,
AIME 2024 8 / 8 (one completion whose `<think>` never closed is "no answer" for both readers), MMLU-Pro 8 / 8 agreement with the
regex scorer, $0.013–0.020 per 8 rows; every call pinned to `qwen/qwen3.8-max-0902` @ Alibaba, effort max.

## 6. Trainer / serving parity and causality (`bench/parity_probe_mlx.py`, `bench/parity_probe_vllm.py`)

The MLX trainer's held-out validation set (20 items, 7,865 supervised tokens; rebuilt with the trainer's own code,
seed 0) was scored teacher-forced by the trainer (exactly reproducing its `val.jsonl`: 0.30285 / 0.17117 / 0.15166
nats per token for the looped adapter at d = 1 / T = 2 / T = 3, 0.24957 for the control) and by the vLLM serving plugin
on the identical token ids (`prompt_logprobs`):

| arm | MLX trainer | vLLM plugin | difference |
|---|---|---|---|
| stock | 0.36099 | 0.36035 | −0.00064 |
| control d = 1 | 0.24957 | 0.24968 | +0.00011 |
| looped T = 2 | 0.17117 | 0.17045 | −0.00072 |
| looped T = 3 | 0.15166 | 0.15312 | +0.00146 |

Per-item differences are at bf16 kernel-noise level (max 0.059 on one stock item, means ≤ 0.0034). Causality: replacing
every token after a split position changes **no** hidden state at or before the split (max absolute difference 0.0) at
d = 1, T = 2 and T = 3 on three items — the trainer's teacher-forced loop never sees future tokens. Files:
`/dev/shm/bench/parity/*.json`, `summary.json`. (The adapters used here are from the discarded run; the numbers
validate the code paths, not the discarded adapters.)

## 7. Determinism, provenance, costs

* Every grader call carries a stable seed derived from its purpose and inputs; OpenRouter / Alibaba do not promise
  bit-exact determinism, so every call is logged (ledgers: model, provider, response id, usage, cost, latency,
  request hash) and verdict texts are stored with the graded rows.
* Costs are summed from the providers' `usage.cost` fields. Measured on the smokes: teacher ≈ $0.013 per call and ≈ $0.05 per
  prompt (5-prompt smoke, 19 calls, $0.25; projected ≈ $235 for the 4,632-prompt pool if representative — a sample that runs into
  the 12,288-token cap costs $0.075); RL judging ≈ $0.0057 per verdict ($1.12–1.23 per 205 verdicts); HealthBench ≈ $0.003 per
  rubric call; answer extraction ≈ $0.0016 per row.
* Keys: `OPENROUTER_API_KEY` is read only by `scripts/openrouter_env.sh` and handed to processes on stdin; it never
  enters the grader sandbox environment, argv or any log.

* **Discarded first segment (Kimi K3.1 Pro).** The study first ran with `moonshotai/kimi-k3.1-pro` (provider Moonshot AI,
  `reasoning_effort: max`) as teacher, judge and grader, from 2026-12-05 00:29 UTC to 2026-12-05 02:36 UTC (first to last API call). On the
  author's instruction that model was replaced everywhere by Qwen3.8-Max before any adapter was trained and before any
  benchmark row was graded (smoke tests excepted). The Kimi teacher output (803 rows: 602 thinking, 201 direct;
  2,419 API calls, $35.52; counts taken from its `traces.jsonl` and `ledger.jsonl`) was deleted on the author's instruction at
  2026-12-05 03:40 UTC, after those counts were recorded here; the OpenRouter account's usage history is the remaining cost
  record. No Kimi-produced text or verdict enters the SFT data, the RL rewards or the results. The stock-arm generation runs started in
  that segment (GPQA Diamond, HealthBench responses, reference suites, AutomationBench) involve no LLM and are kept.

## 8. Limitations to state with the results

One training run per adapter (no seed replication). HealthBench and the answer-matched suites use a non-official
LLM grader (Qwen3.8-Max 0902) rather than the benchmarks' reference graders; agreement with the programmatic scorers is
reported where one exists. The grader's own reasoning is sampled (endpoint default sampling), so verdicts are reproducible
in distribution, not bit for bit. The RL prompt pool and the teacher prompt pool overlap by construction (both come
from the same generators); neither overlaps the benchmarks (decontamination above).

## 9. Results

Filled by `scripts/make_results.py` when the study completes (`results/RESULTS.md`).
