# Protocol: Kimi-graded three-adapter study of Looped Qwen4-35B-A3B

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
seeds (trainer seed 0, RL seed 42) and token caps. The driver that enforces this is `scripts/run_kimi_study.sh`;
the per-adapter flags enter the recipe only through its `RECIPE_EXTRA_SFT / _ROLLOUTS / _UPDATE` hooks.

## 2. Teacher: Kimi K3.1 Pro (no self-distillation)

* Model `moonshotai/kimi-k3.1-pro` through OpenRouter, provider pinned to **Moonshot AI** (`allow_fallbacks: false`;
  every response's provider is checked and a mismatch is a reject), `reasoning_effort: "max"`, no temperature sent
  (the endpoint's default sampling, `top_p 0.95`), a deterministic per-call `seed`, `include_reasoning`, usage with cost.
  Client: `scripts/kimi_client.py` (retries with back-off on 5xx / 429 / network errors, pause on 402).
* "max" is the highest effort level. Repeated-sample probe (`scripts/kimi_effort_probe.py`, n = 5 per cell,
  `/dev/shm/data/kimi_traces/effort_probe.keep.json`): mean reasoning tokens on a verified math item
  low 381 ± 18, high 876 ± 78, xhigh 934 ± 100, **max 1,594 ± 283**; on a KodCode item 654 / 2,123 / 2,491 / **6,486**.
* Generator `scripts/distill_kimi_traces.py`: the same decontaminated prompt pool as the previous (discarded)
  self-distillation run — 4,632 prompts (code 2,639, bug-fix 247, boxed math 946, invoice tool-use 800; 111 prompts
  scrubbed for benchmark overlap; pool id hash `ed7d017dc5bbefca`). Per prompt K = 3 thinking samples; a
  deterministic 35 % subset also gets K = 2 direct (no-think) samples. Every candidate is **verified by execution or
  exact answer match** (`verify_rlvr_item`: unit tests for code and bug-fix, boxed integer for math, expected tool
  calls for invoices); among verified candidates the **shortest in student tokens** is kept (Qwen4 tokenizer, same
  accounting as the SFT builder). Rejections (API error, provider mismatch, truncated, empty answer, control-marker
  leak, think shorter than 400 chars, no verified candidate) are logged in `rejects.jsonl`; every call in `ledger.jsonl`
  (response id, usage, cost, seed, request hash; no text). Direct rows keep the answer only (the discarded
  reasoning length is recorded).
* Output `/dev/shm/data/kimi_traces/traces.jsonl` (+ `candidates.jsonl`, `manifest.json` with argv, pool audit and the
  final summary).

## 3. SFT pool

`scripts/build_qwen4_sft_dataset.py --traces <teacher traces> --out-dir /dev/shm/data/v3_kimi` (defaults, seed 42):
teacher rows (`source = teacher_distill:<domain>:moonshotai/kimi-k3.1-pro`) plus the recipe's **programmatic**
verified items from the vendored v3 generators (bug-repair, execution traces, optimisation tasks: templated reasoning,
no model involved — the builder runs on CPU in seconds), token caps 120–6,000, 2k / 4k / 4k-curated splits, n-gram
decontamination against the benchmark strings. Manifest and SHA-256 sums are kept next to the files. The RL prompt pool
`rlvr_pool.jsonl` (2,993 KodCode / LeetCode / MBPP problems with unit tests, plus the seeded bug-repair / math /
tool-use generators) contains prompts and tests only — no model output — and is shared by all arms.

## 4. RL reward: Kimi judge

`third_party/loopedqwen/scripts/train_v3_rlvr.py --judge kimi`: for every stock T = 1 probe and every group rollout
the judge (`scripts/kimi_rlvr_judge.py`) sees the problem, the harness's grading key (reference integer, expected
tool calls, or the unit tests) and the policy's full text, and answers with a JSON `PASS` / `FAIL` verdict
(`response_format: json_object`, `reasoning_effort: max`, deterministic seed). **The judge verdict is the reward**;
the execution verdict is computed and logged beside it (`judge_grades.jsonl`, agreement statistics in
`judge_summary.json`). Reward shaping is the recipe's v3 rule unchanged (+1 pass, +0.30 when the stock T = 1 probe
failed, +0.08 clean stop, token-compression bonus against the stock probe, −0.25 premature `</think>`).
Smoke test (control policy, 6 prompts × G = 2 + 41 probes): 123 / 123 judge-execution agreement, cost $0.60.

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
| GPQA, MMLU-Pro, AIME | **Kimi reads off the final answer** (`bench/kimi_answer_grade.py`: extraction only, never solving; a response whose `<think>` never closes has no answer), exact match with the gold key; the regex verdict is stored beside every row and the agreement is reported |
| HealthBench Professional | **Kimi answers the simple-evals rubric template verbatim**, one call per rubric item, one re-sample for an unreadable verdict (`bench/healthbench_pro.py grade --grader kimi`); every call's reasoning and verdict stored |

Smoke tests: GPQA extraction 8 / 8 agreement with the regex scorer ($0.02); HealthBench 3 examples, 8 rubric calls,
all parsed ($0.05).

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

* Every Kimi call carries a stable seed derived from its purpose and inputs; OpenRouter / Moonshot do not promise
  bit-exact determinism, so every call is logged (ledgers: model, provider, response id, usage, cost, latency,
  request hash) and verdict texts are stored with the graded rows.
* Costs are summed from the providers' `usage.cost` fields: teacher ≈ $0.05 per prompt (projected ≈ $245 for the pool);
  RL judging ≈ $0.005 per verdict; HealthBench ≈ $0.007 per rubric call; extraction ≈ $0.0025 per row.
* Keys: `OPENROUTER_API_KEY` is read only by `scripts/openrouter_env.sh` and handed to processes on stdin; it never
  enters the grader sandbox environment, argv or any log.

## 8. Limitations to state with the results

One training run per adapter (no seed replication). HealthBench and the answer-matched suites use a non-official
LLM grader (Kimi K3.1 Pro) rather than the benchmarks' reference graders; agreement with the programmatic scorers is
reported where one exists. Kimi's own reasoning is sampled (endpoint default sampling), so verdicts are reproducible
in distribution, not bit for bit. The RL prompt pool and the teacher prompt pool overlap by construction (both come
from the same generators); neither overlaps the benchmarks (decontamination above).

## 9. Results

Filled by `scripts/make_results.py` when the study completes (`results/RESULTS.md`).
