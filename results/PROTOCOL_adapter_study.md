# Protocol: open-channel loop-depth study of Looped Qwen4-35B-A3B

Written before the adapters were trained; the numbered placeholders are filled from the run artefacts by
`scripts/fill_protocol.py` and nothing else in the text changes afterwards. Everything below is reproducible from the
committed scripts (`scripts/study/*.sh`, `bench/`), the vendored upstream code (`third_party/loopedqwen` @ `33bc0da`,
`third_party/loopedqwen_next` @ `8288d80`, both with their local patches listed in `UPSTREAM.md`) and the artefacts
under `/dev/shm/data`, `/dev/shm/runs/adapter_study` and `/dev/shm/bench/adapter_study`.

## 1. Question and design

**Question.** Does recurrence alone help `Qwen/Qwen4-35B-A3B`? "Alone" means: the base weights are untouched, no
LoRA is trained, and the only new parameters are the ones that let the model run its core block a second or third
time over a workspace carried from the previous pass. Three arms, one engine per arm, identical prompts, seeds and
caps:

| arm | what is served | passes over L12..27 |
|---|---|---|
| **stock** | the unmodified base model, vLLM's own Qwen4 implementation | 1 |
| **loop T=2** | base model + the T=2 adapter | 2 |
| **loop T=3** | base model + the T=3 adapter | 3 |

**What an adapter is.** An *Open-Channel Phase A* adapter, as the vendored PyTorch trainer
(`third_party/loopedqwen_next/scripts/train_fp8_sft.py`) exports it and the vendored vLLM plugin
(`third_party/loopedqwen/vllm_looped_qwen38` at upstream `33bc0da`) serves it: a `HCWorkspaceEntry` (rank 128) that
injects the previous pass's core output into the Hyper-Connection streams at the core entry, and four
`HCCrossPassMixer`s (rank 128, `mixer_source core_exit`) at **L15, L19, L23, L27**, the four QSA attention layers of
the core (one per macro-block), so the previous pass is mixed in right before token mixing. The export also carries
LoRA tensors for the core and the first 8 coda layers (rank 16, router rank 16); in Phase A they are zero and inert,
and the plugin applies them as identities. The model geometry is Qwen4-35B-A3B's 40 layers = 10 × [3 GatedDeltaNet + 1
QSA], 4 Hyper-Connection streams of width 2048, the PLE n-gram layer at layer 1; prelude L0..11, core L12..27, coda
L28..39. Both adapters have the same shape (730 tensors, 26,133,120 parameters in the `alesha_v3` export, of which
18,644,991 in 248 tensors (T=2) / 18,808,831 in 248 tensors (T=3) are non-zero after training); they differ only in
the depth they were trained at.

**Why stock is the control.** A zero adapter at T=1 is the stock model: the trainer's T=1 path is the unmodified base
forward and the serving plugin's T=1 path is bit-exact stock (section 6 checks both). A trained "d=1 control adapter"
would have to train LoRA to differ from stock at all, which is exactly what this design excludes, so the control arm
is the stock model itself.

**Isolated depths.** The recorded recipe (`runpod_qwen4_35b_smart.py`, below) trains one adapter at `--train-passes
2,3` (a random depth per step) and serves it at T=3. Here each depth gets its own adapter trained *only* at that depth
(`--train-passes 2` / `--train-passes 3`), with the same data, steps, schedule and seed, and is served at that depth.
The arms therefore answer "what does training and running at depth T do", not "what does one adapter do at two
depths".

**Recipe fidelity.** Everything else follows the recipe recorded in the vendored code
(`third_party/loopedqwen/scripts/runpod_qwen4_35b_smart.py` at `33bc0da`: self-distilled data,
`build_qwen4_anchor_rows.py` defaults, `produce_fp8_anchors.py --core-start 12`, the `train_fp8_sft.py` command of
section 3). Deviations, all stated so an auditor can weigh them:

1. **BF16 base instead of FP8.** The recorded recipe distils and trains from `Qwen/Qwen4-35B-A3B-FP8`; this instance holds
   the BF16 snapshot `849378c8db0d4537b7c6731738147378729d8920` and uses it for distillation, anchors, training and
   serving alike (the vendored loader supports BF16 experts). The official FP8 checkpoint (snapshot
   `4d35041fcd017a5608bd83bb65388757919d029c`, 56 GiB) was downloaded on 2026-12-05 for the FP8 serving pass described
   at the end of this section; the study's data, anchors, training and BF16 serving are unchanged by it.
2. **One trained depth per arm** (above) and **`--select-depth T`**: `ckpt_best` and the step-60 budget guard read the
   arm's own depth (`nll_tT`, `loop_gain_tT`) instead of upstream's `nll_t3` / `loop_gain_t2` (local trainer patch,
   `third_party/loopedqwen_next/UPSTREAM.md`).
3. **LoRA frozen for the whole run** (`--freeze-lora-steps 240` with `--steps 240`; the recorded command freezes LoRA for 60 of 240 steps). Phase B (LoRA training with anchor
   dropout) never starts, so `--anchor-dropout 0.20` is inert.
4. **Sharded distillation**: the deterministic clean prompt pool is split across 7 GPUs (`--num-shards 7`); the
   per-request sampling seeds are unchanged, only the batch composition differs from a single-GPU run.
5. **Pool sizes from the recorded command** (`--n-code 1800 --n-bugfix 1100 --n-math 1000 --n-agent 700`, the
   `runpod_qwen4_35b_smart.py` defaults) rather than the distillation script's own larger defaults.
6. **No RL stage, no stop-guard, no LLM judge.** The recorded recipe is SFT-only; the earlier plan's RL stage,
   stop-guard and LLM judge were dropped with the redesign. An LLM remains only as the *grader* of the suites that
   need one (section 5): Qwen3.8-Max 0902 until the author's instruction of 2026-12-05 11:55 UTC, DeepSeek V4.1 Flash
   (1017) from then on (pin installed 12:06 UTC, commit 1d85976; §7). From the author's instruction of 12:44 UTC a second
   grader, GPT-5.4 at low reasoning effort (the judge model and effort behind the official HealthBench Professional
   numbers), grades the same suites and is reported beside the pinned one (§7).

Hyperparameters are never changed between arms. There is no second adapter design: the author confirmed (2026-12-05
11:27 UTC) that the 4-mixer adapter above is the study's only adapter.

**LoopCD arms (author's instruction of 2026-12-05 12:56 UTC: "test adding in one loopCD like ... to see what diff that
makes on the results").** Two further arms serve the *same* trained adapters at the *same* depth with inference-time
LoopCD-Hidden (arXiv:2610.02185, as implemented in the serving plugin) switched on at the per-depth setting of the
vendored evaluation harness (`third_party/loopedqwen/scripts/vllm_eval_v4_six_arm.py` at upstream `33bc0da`):
reference pass "first", ω = 0.20 at T=2, ω = 0.15 at T=3, RMS matching on, thinking-mode generation only. Nothing else
changes (adapter, prompts, seeds, caps, sampling, graders), so each LoopCD arm differs from its plain arm in exactly
one inference-time setting:

| arm | what is served | passes | LoopCD |
|---|---|---|---|
| **loopcd T=2** | base model + the T=2 adapter | 2 | ω 0.20, reference pass "first" |
| **loopcd T=3** | base model + the T=3 adapter | 3 | ω 0.15, reference pass "first" |

LoopCD-Hidden as the plugin computes it, once per token before the coda: with m_T the core output after the last pass
and m_ref the output after the first pass (`first`; `prev` would take the penultimate pass), h = m_T + ω (m_T −
m_ref), then the per-token RMS of h is matched to that of m_T over the flattened 4 × 2048 Hyper-Connection stream.
That is the plugin's only RMS mode (one ratio across the four streams, `outlier_guarded_loopcd_hidden` →
`rms_match_fp32`); the sidecar's `per_stream RMS` label names a trainer-side metadata field the plugin does not read,
so these arms run exactly what the vendored vLLM harness runs. ω = 0 is an exact early return, so the plain arms are
untouched. "Thinking-mode generation only" mirrors the vendored harness (`eff_omega = omega if thinking else 0.0`):
the direct-answer suites (HumanEval+ direct, MBPP+ direct) run with ω = 0, and within a thinking-mode generation the
extrapolation applies to every token, prefill and final answer included, because no think-token mask is set (none is
set in the vendored harness either). The adapters were trained without LoopCD; the arms measure its inference-time
effect on adapters trained for plain refinement.

**GLM-5.4-style arm (author's instruction of 2026-12-05 12:56 UTC: "I also want to implement glm 5.4's looping
mechanism").** A third trained adapter (the sixth arm), of a different recurrence. Z.ai has published no technical report
for GLM-5.4; the public descriptions of its "Loop Transformer" (release notes and press coverage) agree on three points:
the middle block of the network (28 of 78 layers) is run twice with shared weights, each recurrent pass's residual update
is scaled by a learned "damp gate" (reportedly admitting less of the first pass and more of the second), and the shared
block was trained further from the pretrained base for the recurrence. Adaptive loop counts were not shipped, and the
inference-side KV-cache split and sparse-attention index reuse are serving optimisations. The arm reproduces the
mechanism on this base at the study's depth T=2 with the parts this stack provides:

| arm | what is served | passes over L12..27 | mechanism |
|---|---|---|---|
| **GLM-style T=2** (`glm_t2`) | base model + the `glm_t2` adapter | 2 | plain recurrence + damp gate + LoRA (plugin mode `residual_refine`) |

* **Plain recurrence**: pass 2 of the core starts from pass 1's output; there is no workspace entry and there are no
  cross-pass mixers.
* **Damp gate**: one zero-initialised fp32 gate vector per extra pass over the 4 × 2048 Hyper-Connection stream,
  s₂ = s₁ + g ⊙ (F(s₁) − s₁) (tensor `residual_gates.0`), which is exactly the write-back the serving plugin's existing
  `residual_refine` mode computes (`x = m_prev + g · (x − m_prev)` in fp32, then cast back). At g = 0 the second pass is a
  no-op, so the step-0 adapter is the stock model, as for the main arms; the gate learns how much of the second pass's
  update to admit. The gates sit in the trainer's state-gate learning-rate group (lr × `--gate-lr-mult`), the group the
  main arms' pass gates use.
* **Continued training of the shared block → LoRA**: the recipe's LoRA set (core extra-pass LoRA rank 16 including the
  MoE router, coda LoRA rank 16 on the first 8 coda layers, `lora_b` zero-initialised) is trained from step 1
  (`--freeze-lora-steps 0`) as the frozen-base surrogate of GLM's continued training. Pass 1 remains the frozen stock
  block (trainer and plugin apply the core LoRA on the extra passes only), so the prelude → pass 1 path is untouched.
* **Everything else is the study recipe**: the same anchors, 240 steps × 4 × 8,192 tokens, lr 1e-4 / lora-lr 2.5e-5 /
  gate group ×12, warm-up 15, cosine, λ_kl 0.18, λ_stop 0.04, ret_frac 0.22, seed 42, eval every 40, the step-60 budget
  guard on `loop_gain_t2`, `ckpt_best` on `nll_t2`; the same prompts, seeds, caps, sampling and graders at evaluation.
  Flags forced by the mechanism: `--loop-mode residual_refine`, `--mixer-layers ''`, `--anchor-dropout 0` (anchor dropout
  trains the workspace entry, which does not exist here), `--freeze-lora-steps 0`. `--delta-rms-match` stays on the
  command for uniformity and is inert in this mode (it scales entry and mixer deltas, of which there are none; the plugin
  reads the sidecar flag only when staging entries and mixers).

What the arm tests: the same depth as the 2x open-channel arm with a different recurrence. Two things differ between
`glm_t2` and `loop_t2` and cannot be separated here — the recurrence mechanism, and that the LoRA tensors are trained
(the open-channel arms keep them at zero) — because a shared block run twice without any weight adaptation has only the
8,192 gate entries to learn with, which is not GLM's mechanism either. Stated simplifications of the reconstruction: one
gate per pass over the stream rather than GLM's (reportedly) per-layer damping; a frozen pass 1 and LoRA instead of
training the shared weights; no KV-cache / sparse-index reuse (the plugin recomputes pass 2's attention state). The arm's
numbers measure this reconstruction on this base, not GLM-5.4's mechanism as shipped. The trainer mode (`--loop-mode
residual_refine`, a local patch to the vendored trainer, §7) and the launcher `scripts/study/train_glm_arm.sh` are the
only new code; the serving path is the plugin's unchanged `residual_refine` mode.

**Rapid-MLX ablation (author's instruction of 2026-12-05, ≈ 14:50 UTC: "Also in parallel I want you to implement this:
https://x.com/rapidmlx/status/2128922602962104701 / The above as a separate ablation").** The post (Rapid-MLX,
2026-12-04) reports that Qwen4-35B-A3B runs the same 3B-active backbone as Qwen3.6-35B-A3B but decodes at a third of
its speed on Apple silicon through MLX (48 vs 97 → 160 tok/s) and needs 11 GB more memory (31 vs 20 GB), and
attributes both to three additions: 4-lane Hyper-Connections ("80× gated residuals = 240 tiny matmuls", 31 % of its
profile), the ≈ 20-billion-parameter PLE n-gram table ("+11 GB RAM until offloaded to NVMe") and QSA sparse attention
(indexer overhead); its profile bar reads 31 % gated residuals, 23 % MoE, 15 % linear attention, 3 % PLE, 28 % sparse
attention + norms + head, and it concludes "None of this is a fundamental speed limit." Read as an ablation of this
study's base model, the post asks what each addition costs and what it contributes. The two additions that can be
switched off at inference without retraining are run as **lesions of the stock model** through the study's full
protocol beside stock -- same prompts, seeds, caps, sampling, both graders -- and the third is profiled:

* `abl_nople` (arm option `ple=off`): the PLE n-gram layer (the checkpoint's n-gram table: 137 tensors, 38.19 GiB in
  BF16, ≈ 20.5 B parameters, served from host memory) runs in full and its output is replaced by its input, so its
  contribution to the multi-stream state is removed while its cost is unchanged. The knock-out is a patch of
  `Qwen4ExpPLELayer.forward` that the vendored plugin's `qwen4_ablation` module installs in every engine process when
  `VLLM_QWEN4_ABLATE_PLE=1` (logging `[qwen4_ablation] PLE n-gram contribution ablated ...`); the harness reads the
  patch mark back from every worker and refuses to run without it.

* `abl_qsa8k` (arm option `qsa_budget=8192`): the QSA indexer's token budget (`indexer_budget`, 2,048 tokens = 512
  blocks of 4 in the checkpoint) is raised to 8,192 tokens (2,048 blocks) through vLLM's nested `hf_overrides`
  (`text_config.indexer_budget`). This is the largest budget this vLLM build can run: its top-k kernels
  (`persistent_topk` on this GPU; FlashInfer's on SM100) support k = 512, 1,024 or 2,048 blocks only, so the
  originally intended `qsa_budget=dense` (budget = the engine's context length, 24,576–69,632 tokens) is impossible
  without new kernels -- the first smoke (§7) failed with `persistent_topk supports k=512, k=1024, or k=2048, got
  k=17408`. With 8,192 tokens the top-k selection covers every position of sequences up to 8,192 tokens (dense
  attention through the sparse kernel) and attends four times as many blocks as stock beyond that; the indexer still
  runs, so its cost is kept and the arm isolates the effect of the selection budget on quality. The plugin verifies
  the budget on every `QSAIndexer` against `VLLM_QWEN4_QSA_BUDGET` (raising on a mismatch; logging `[qwen4_ablation]
  QSA indexer budget 8192 tokens in effect`). On prompts shorter than 2,048 tokens the stock selection already covers
  every block, so the arm must reproduce stock there (checked by the smoke, `bench/ablation_smoke.py`); it can differ
  only beyond the checkpoint's budget.

The Hyper-Connections (4 streams × 2,048 = a stream of width 8,192; 678 MiB of mixing tensors) cannot be removed from
a trained network -- every layer reads and writes the mixed stream -- so their cost is measured instead:
`bench/decode_profile.py` profiles batch-1 greedy decoding (ms/token at prompt lengths 256 and 16,384, prefill time,
GPU memory by component including where the PLE table lives, and the share of GPU kernel time by component from torch-
profiler CUDA kernel durations attributed by kernel name) for stock, both lesions, the T=2 and T=3 arms, the GLM-style
arm and stock with its MTP head as a one-token draft (speed only). Caveats stated with the results: a lesion measures
how much the trained network depends on a component, not what a model trained without it would score; speed and memory
on this GPU through vLLM are not comparable with the post's Apple-silicon / MLX numbers in absolute terms, only the
structure of the breakdown is; the QSA arm keeps the indexer's cost and is a four-fold budget, dense only for
sequences up to 8,192 tokens. Not pursued: the post's other reading -- making Qwen4 fast locally (fused Hyper-
Connection kernels, NVMe offload of the table, speculative decoding) -- which is engineering on the serving stack, not
an ablation of the model. Launchers: `scripts/study/ablation_arm.sh smoke | profile | sweep <nople|qsa8k> | finish
<nople|qsa8k>` (§5, run record in §7).

**Tooling: PyTorch only.** The lesions and the profile run in vLLM's PyTorch / CUDA implementation of Qwen4 on this
instance's GPUs, and every arm's training is the PyTorch trainer (§3); no MLX code is executed anywhere in the study
-- the vendored MLX trainer and runtime (`third_party/loopedqwen/*.py`, `third_party/loopedqwen_next/mlx_flash/`) and
the earlier segment's MLX scripts (`scripts/setup_env.sh`, `scripts/run_v3_recipe.sh`,
`scripts/train_qwen4_drafter.py`, `bench/parity_probe_mlx.py`, the MLX half of `tests/test_real_model_parity.py`) are
not called, and neither interpreter the study uses (`/opt/vllm`, `/dev/shm/venv/looptrain`; both torch 2.14.0+cu132)
has MLX installed. The post's MLX numbers are quoted only as the claim under examination (author's reaffirmation of
2026-12-05 ≈ 15:43 UTC: "No mlx only pytorch for everything").

**FP8 serving pass (author's order of 2026-12-05 ≈ 21:40 UTC: "Can you run everything in fp8 to compare the results",
then "You don't have to train it can you just load the trained ones with fp8?").** Every arm of the study -- stock,
the T=2 / T=3 open-channel arms, the GLM-style arm, both LoopCD arms and both Rapid-MLX lesions -- is served a second
time from the official FP8 checkpoint `Qwen/Qwen4-35B-A3B-FP8` (snapshot `4d35041fcd017a5608bd83bb65388757919d029c`:
FP8 block-quantized weights in 128 × 128 blocks with dynamic FP8 activations, the PLE n-gram table stored in FP8 (19
GiB against the BF16 snapshot's 38 GiB); the embeddings, `lm_head`, the Hyper-Connection mixers, the GatedDeltaNet
projections, the shared experts, the MoE routers and the QSA projections stay unquantized per its
`modules_to_not_convert`) with the SAME adapters, prompts, seeds, caps, sampling, engine settings and graders; nothing
is retrained. Arm grammar: the fifth field's `base=fp8` (`bench/common.py` `BASES`; tags `<arm>_fp8`; the base is part
of the topology string, so one engine never mixes bases); every summary records `base` and `model_dir`; the in-process
engine check (`check_base`: vLLM must have resolved quantization `fp8` from the FP8 checkpoint's config and serve that
path, none for the BF16 snapshot) and the AutomationBench serve-log gate (vLLM's engine-init line, `quantization=fp8`
and the served path) refuse a mismatch, and the BF16 arms' gate refuses a server that reports `quantization=fp8`. The
PLE table is host-offloaded for both bases (the FP8 table's rows are fetched as bytes and dequantized by the layer),
so the decode-profile rows compare weight precision and nothing else. What the pass measures: (a) stock on FP8 against
stock on BF16 -- the quantization's own effect under this protocol; (b) each adapter arm on FP8 against the same arm
on BF16 -- the same adapters under a train/serve mismatch, since every adapter was trained against the BF16 base's
activations, which the parity probe quantifies first (`scripts/study/parity.sh` with `BASE=fp8`: vLLM-FP8 token-
weighted NLL of the loop_t2 / loop_t3 / glm_t2 adapters at their depth against the trainer's BF16 probe, beside the
BF16 vLLM figure already recorded in §6). Launcher `scripts/study/fp8_arm.sh parity <adapter> | sweep <arm> | finish
<arm> | profile` (run record in §7).

**Strict scoring (added 2026-12-06 00:31 UTC; `bench/strict_rule.py`).** Beside this study's own scoring rule (65,536
new tokens on LiveCodeBench and AIME, 32,768 on HumanEvalFix; AIME's final answer read by the LLM grader), every
reference-suite output is also scored under a strict rule: a completion counts only if the suite's own grader accepted
it (execution for the code suites, the vendored regex reader for AIME), it stopped by itself (`finish == "stop"`) and
it used at most 32,768 new tokens -- the model's maximum output length (author's order of 2026-12-06 ≈ 05:40 UTC, "make max tokens
the actual max tokens for 35b which is ~32k"; the budget was 28,672 from the rule's introduction until then, and every published cell
was re-scored under the 32,768 budget). LiveCodeBench v6 is additionally reported on two fixed subsets of its 175 problems:
a seeded stratified draw of 60 (`random.Random(42)` over the difficulty buckets in sorted order, round(60 × bucket /
175) from each: 15 easy / 18 medium / 27 hard; the vendored harness's own draw, re-implemented line for line) and the
vendored harness's fixed list of 33 hard problems (`DSV41_ALL33_IDS` in
`third_party/loopedqwen/scripts/vllm_eval_v4_six_arm.py`; 8 medium / 25 hard by the dataset's rating). The re-scoring
(`scripts/study/rescore_strict.py`, launcher `scripts/study/strict_rescore.sh`, output
`$BENCH/strict_rescore/rescore_{bf16,fp8}_arms.json`) is read-only over the per-item records (`passed`, `tokens`,
`finish`, `question_id`); nothing is regenerated, and only the rule and the subsets change: temperature, precision,
prompts and adapters stay this study's. It reports, per arm and suite, the correct answers at this study's cap and
under the strict rule (the difference is what the budget discards), the paired wins and losses of each arm against
stock on the same items at both caps, and the two LiveCodeBench subsets with passes by difficulty (RESULTS.md "Strict
scoring").

**Published headline table (author's decision of 2026-12-06 ≈ 02:05 UTC, after an iterative specification of the
table: "this is the exact table we are going to publish with our hugging face card"; the earlier externally
transcribed baseline column was dropped on the author's order of ≈ 02:40 UTC).** The Hub model card's headline section
(RESULTS.md "Headline table", copied verbatim by `scripts/study/hf_model_card.py`) has two parts since the author's
order of 2026-12-06 05:18 UTC -- "Ie stock should be the actual 35b results from the charts here", sent with a
screenshot of the model card's benchmark chart and clarifying the order of 05:08 UTC, "Stock should be fp8. Also make
max tokens the actual max tokens for 35b which is ~32k" (the budget part of that order is the strict rule's 32,768).
Part 1, the comparison against Qwen's published figures: for every benchmark of the Qwen/Qwen4-35B-A3B model card's
chart that this study ran -- GPQA (published 86.9; run here as GPQA Diamond), HealthBench Professional (47.4),
AutomationBench (57.9 for the AA variant; run here as the public set) and, since the author's orders of 2026-12-06 (≈
18:00 and ≈ 20:00 UTC), Terminal-Bench 4.1 (21.2, cited from Artificial Analysis; run here on the same 66 tasks
through Harbor with the Terminus 2 agent, the sandboxes on Modal, §5) and DeepSWE v1.1 (61.8, no source named; run
here on the same 113 tasks through Pier with mini-swe-agent, the sandboxes on Modal, §5); their cells read `pending`
until each arm's run ends (and since ≈ 23:00 UTC their rows are withheld altogether, below) -- the table and
`results/chart.png` set Qwen's figure (transcribed into `scripts/make_results.py` `OFFICIAL_QWEN4_35B` from the chart
image the card links, read 2026-12-06; the card states neither the precision of the evaluated checkpoint nor the
harness, sampling or output budget) beside the stock model measured here under this study's own protocol (the FP8
release, as in part 2; while the FP8 pass's run of a benchmark is still in progress, the BF16 run, flagged `BF16 run`
-- the FP8 pass queues AutomationBench after the reference sweeps: the stock's FP8 run finished 2026-12-06 10:09 UTC
and the adapters' runs were in progress at this revision, so their cells read `pending` until they end) and the four
adapter arms of each serving precision under the full protocol (pinned grader). Until 11:05 UTC the differences
printed in the table and above the bars were to the stock measured here; on the author's order of 2026-12-06 ≈ 11:05
UTC -- "I want the reference in the charts to be qwens figure not the stock regenerate the charts using this" -- the
reference of the comparison is Qwen's published figure: every other bar and cell, the stock measured here included,
prints its difference to that figure. The two protocols differ, so the stock's difference is the protocol gap and
every adapter's difference carries it; an adapter's own effect is its cell minus the stock cell (both are printed).
The strict table and chart_strict.png keep the stock FP8 release as their reference (Qwen publishes no figure for
those suites) and the full-protocol charts keep each family's own stock. On the author's order of 2026-12-06 ≈ 22:40
UTC -- verbatim "remove the stock plot from the graphs just compare to Qwen's published figure" remove terminal and
deepSWE" -- the graphs draw neither the stock measured here nor the two agentic suites: `results/chart.png`, the
launch kit's table image and its summary cards set the four adapter arms of each serving precision against Qwen's
figure alone on GPQA, HealthBench Professional and AutomationBench, the stock figures and their differences to Qwen's
figure (the protocol gap) stated in their notes (`make_results.py` `CHART_OMIT_SUITES`, `chart_rows`, `stock_note`;
`official_markdown(launch=True)` is the launch kit's table, without the stock column and the agentic rows), the
full-protocol charts drop the two agentic groups, and the tables of RESULTS.md keep the stock column and the
Terminal-Bench and DeepSWE rows (the order concerns the graphs; it says nothing about the running jobs, which
continue). Since the author's order of ≈ 23:00 UTC -- verbatim "remove all of this shit for now:", the Terminal-Bench
4.1 and DeepSWE v1.1 rows of the headline table pasted, every cell pending -- the tables leave the two suites out as
well: `WITHHELD_SUITES` in `make_results.py` makes `load_summaries` drop their summaries, so no table, section, chart,
raw copy or launch artefact carries them while it names them (`CHART_BENCHMARKS` is the reported list,
`ALL_CHART_BENCHMARKS` the full one); their published figures stay in the not-run record with the note that the runs
were stopped unfinished (the author's order of 23:23 UTC, §7); §5 keeps their paragraphs as the record of what ran; no
summary of either suite exists, so with the tuple emptied their cells would read `pending`, and the rows return only
with runs completed on the author's word. The nine benchmarks of that chart that this study did not run are listed
with their published figures in the not-run section, and the full-protocol charts draw the published figure as a
dashed bar on the three benchmarks. Part 2, the strict-scoring table of six suites for which the card publishes no
figure -- LiveCodeBench v6 on the stratified 60 and on the hard 33, AIME 2024, AIME 2025, HumanEval+ direct,
HumanEvalFix think -- plus a 6-suite macro row, with nine columns against one baseline: the stock model measured here
on the official FP8 checkpoint (the order of 05:08 UTC: the model as released for serving; until then the table
carried two stock columns, one per precision family), then this study's T=2 and T=3 adapters served on the BF16 base,
the same with inference-time LoopCD, and the same four adapter columns served on the FP8 checkpoint; the table's notes
state the BF16 snapshot's own figures under the same rule, for the like-for-like reading of the BF16 columns. Every
cell of part 2 is read by `scripts/make_results.py` `hub_table_data` from `scripts/study/rescore_strict.py`'s JSONs
(`strict_rescore/rescore_bf16_arms.json`, `rescore_fp8_arms.json`; `scripts/study/strict_rescore.sh` writes both and
the `results` stage of `run_adapter_study.sh` runs it before rendering): this study's own generation outputs scored
under the strict rule (correct, stopped by itself, at most 32,768 new tokens) on the fixed subsets, in percent. The
full-protocol table under this study's own scoring rule follows as "Full-protocol table" (12 benchmarks while the two
agentic suites are withheld, 14 with them). `results/chart_strict.png` draws part 2 exactly (author's answer of ≈
02:30 UTC, "Yes, match the table"; redrawn in the idiom of a release chart on the author's orders of ≈ 04:10 and ≈
05:00 UTC: `make_results.py` `render_hub_chart`, one panel per serving precision of the adapters (BF16, FP8), the
macro first then the six suites, five bars per group in the order looped 2 passes, 2 passes + LoopCD, looped 3 passes,
3 passes + LoopCD, stock FP8, the score above every bar and the difference to stock FP8 above each looped bar, a
pending cell drawn as the word); `results/chart.png` draws part 1 in the same idiom (`render_official_chart`: since ≈
22:40 UTC five bars per benchmark on the three non-agentic benchmarks -- the four adapter arms and, dashed, Qwen's
published figure; until then six, the stock measured here among them, on every benchmark of part 1); the 12-benchmark
charts of this study's own protocol are kept beside the full-protocol table (`results/chart_full_protocol.png`: the
five arms served in BF16 against the BF16 stock; `chart_full_protocol_fp8.png`: the same five served on the FP8
checkpoint; `chart_full_protocol_other_arms.png`: the GLM-style adapter and the two Rapid-MLX ablations against stock,
both precisions). `hf_model_card.py` refuses to write a card while any cell of part 2 is pending. The launch artefacts
(`scripts/study/launch_kit.py` → `results/launch/`: both tables as one image, a 16:9 summary card per serving
precision with both parts, and the launch copy) are drawn from the same data. Since the author's direction of
2026-12-07 (verbatim "I think the moral of the post should be results are mixed") the launch copy, the model-card
blurb, the summary cards' subtitles, the launch table's notes and the headline section of RESULTS.md (which the Hub
card copies) carry one computed reading, `make_results.py` `mixed_reading` / `mixed_sentence`: every adapter cell's
difference to the stock model measured here -- in the comparison the adapter's own effect (its cell minus the
stock's), in the strict table the difference to the stock FP8 release -- counted as above, below or level, the range
of the strict macro's moves across the eight adapter columns, the largest single moves, and the arms, if any, above or
below the stock on every row; the sentence ends that running the core layers two or three times per token with these
adapters neither clearly helps nor clearly hurts the scores measured here (§7 records the figures at the revision of
the direction).

## 2. Data: self-distillation (the recorded recipe)

`third_party/loopedqwen/scripts/distill_qwen4_35b_traces.py` (upstream, locally patched for `--num-shards` and
`--engram-disk-offload`), driven by `scripts/study/launch_self_distill.sh` from the main checkout, each shard inside the
grader sandbox (`scripts/as_grader.sh`: unprivileged uid, process / memory / time caps on every interpreter that runs
generated code, no secrets in the environment).

* **Teacher = the stock model itself**, served by vLLM from the BF16 snapshot (`gpu_memory_utilization 0.92`,
  `max_model_len 12288`, `max_num_seqs 512`, prefix caching, PLE table read from the checkpoint files).
* **Prompt pool**: `assemble_verified_prompt_pool` over `/dev/shm/data/v3_bugopt/rlvr_pool.jsonl` with the recorded
  sizes 1800 / 1100 / 1000 / 700, scrubbed against the benchmark caches in `/dev/shm/data/eval_cache`: **3,897 clean
  prompts** (code 2,161; bugfix 233; math_boxed 803; invoice_tools 700), 89 scrubbed as contaminated. Shards 0-4
  hold 557 prompts, shards 5-6 hold 556.
* **Thinking rows**: prompt rendered with `enable_thinking=True, reasoning_effort="high"`; `n=3` rollouts at
  temperature 1.0, top-p 0.95, top-k 20, max 8,192 tokens, seed 42; only `finish_reason == "stop"` completions with at
  least 400 characters of `<think>` are candidates; every candidate is **verified by execution** (`verify_rlvr_item`,
  4 s timeout: unit tests for code and bug-fix items, boxed-answer match for math, tool-call checks for the invoice
  items); the **shortest verified** rollout is kept.
* **Direct rows**: for 35 % of the solved prompts (seeded draw), `n=2` at temperature 0.3, top-p 0.90, max 2,048
  tokens, seed 43, same verification, shortest kept.
* Output `/dev/shm/data/self_distill/sft_verified_qwen4_35b.jsonl` (shards concatenated in order by
  `scripts/study/finish_self_distill.sh`, duplicate `id::mode` rows dropped): **4,309 rows**
  (3,277 thinking, 1,032 direct; think: bugfix 233, invoice_tools 700, kodcode 1,033, leetcode 364, math_boxed 801, mbpp 146; direct: bugfix 91, invoice_tools 206, kodcode 345, leetcode 110, math_boxed 227, mbpp 53), 5,024,135 completion
  tokens, started 2026-12-05 04:49 UTC, finished 2026-12-05 05:24:50 UTC; SHA-256 `3255af1d727aaf57a7156b01e2e50e9c455bd1a0bd7c7e097dbd0279af3b732b`;
  `manifest.json` next to it records the snapshot, script blob, engine versions and arguments.

**Rows** (`third_party/loopedqwen/scripts/build_qwen4_anchor_rows.py`, defaults, run by
`scripts/study/build_rows_and_anchors.sh`): the traces are shuffled with seed 42; the first 1,220 thinking and 380
direct rows are selected and shuffled again; rows are assigned in order to **48 val**, **280 ret** (retention) and the
rest **sup** (supervised). For 20 % of the supervised thinking rows, 22 % of the reasoning clauses are elided
(upstream's `_elide_clauses`). Each row is rendered with the snapshot's own `Qwen4ChatEncoder`
(`encoding_qwen4.py`) as user prompt + assistant `reasoning_content` + `content`, with the reasoning-effort tag set
from the reasoning length (< 2,048 tokens `low`, < 8,192 `high`, else `xhigh`; direct rows `off`); rows longer than
8,192 tokens or with fewer than 8 trainable positions are dropped, and the trainable span is the contiguous assistant
completion. Result: **1,599 rows** (48 val, 280 ret, 1,271 sup), 2,349,157 tokens, 1,822,427 of them
supervised; `rows_summary.json` holds the counts and the rows file's SHA-256.

**Anchors** (`third_party/loopedqwen_next/scripts/produce_fp8_anchors.py --core-start 12 --max-seq-len 8192`): the
frozen prelude L0..11 (with the PLE layer) is run once per row and the four Hyper-Connection streams at the core
boundary are stored as `anchor_h` `[L, 8192]` bf16 (16 KB per token) with the token ids and `prompt_len`, one
SHA-256-verified `entries/<row_id>.safetensors` per row, bucket `sup` / `ret` / `val`: **1,599 entries,
35.9 GiB** in `/dev/shm/data/anchors_b12`. Both arms read the same store read-only; the trainer never runs the
prelude.

## 3. Training: the vendored PyTorch trainer, one depth per arm

`third_party/loopedqwen_next/scripts/train_fp8_sft.py` (`jasontitus/loopedqwen-next` @ `8288d80`, MIT), interpreter `/dev/shm/venv/looptrain` (torch 2.14.0+cu132,
flash-linear-attention 0.6.1 Triton kernels verified on sm_120, transformers 5.24.1), one RTX PRO 6000 Blackwell
(96 GB) per arm, both arms in parallel. The exact command, written by `scripts/study/train_arm.sh` next to each run
(`launch_command.txt`, with the main-checkout commit and the trainer's blob hash):

```
train_fp8_sft.py --model-path <BF16 snapshot> --anchor-store /dev/shm/data/anchors_b12 --out-dir /dev/shm/runs/adapter_study/loop_tT \
  --core-start 12 --core-end 28 --mixer-layers 15,19,23,27 --mixer-source core_exit \
  --coda-lora-layers 8 --gate-lora-rank 16 --delta-rms-match --freeze-lora-steps 240 --steps 240 \
  --pack-len 8192 --grad-accum 4 --lr 1.0e-4 --lora-lr 2.5e-5 --gate-lr-mult 12.0 --warmup-steps 15 \
  --anchor-dropout 0.20 --lam-kl 0.18 --lam-stop 0.04 --ret-frac 0.22 --train-passes T --select-depth T --pin-layers all \
  --seed 42 --eval-every 40 --abort-check-step 60 --abort-min-loop-gain 0.001
```

with `T = 2` for the T=2 arm and `T = 3` for the T=3 arm; the recorded upstream command differs only in
`--freeze-lora-steps 60`, `--train-passes 2,3` and the absence of `--select-depth`.

**GLM-style arm** (`scripts/study/train_glm_arm.sh`; same trainer, interpreter, anchor store and GPU class): the same
command with `--loop-mode residual_refine --mixer-layers '' --anchor-dropout 0 --freeze-lora-steps 0 --train-passes 2
--select-depth 2` and `--out-dir /dev/shm/runs/adapter_study/glm_t2`; every other flag is identical, and the launcher
writes the command, the main-checkout commit and the trainer's and model file's blob hashes to `launch_command.txt` as
`train_arm.sh` does. Trained parameters: the damp gates (`residual_gates.*`, 8,192 fp32 entries per extra-pass slot,
state-gate learning-rate group) and the LoRA set (core extra-pass LoRA rank 16 including the router, coda LoRA rank 16 on 8
layers; `lora_b` zero-initialised, so the step-0 model is the stock model); no entry, no mixers.
`evaluate_validation_ablations` reports `nll_base_t1`, `nll_t2` and `nll_t3` (there is no `nll_anchor_only_t2`: the mode
has no cross-pass channel to shut; `nll_t3` re-applies the trained gate and LoRA for an untrained third pass); selection
and the budget guard read `nll_t2` / `loop_gain_t2` as for the T=2 arm. Smoke, launch and run record in §7.

* **Trained parameters**: the workspace entry (rank 128), the four cross-pass mixers (rank 128), their per-pass gates
  and norms. All LoRA parameters exist but stay frozen at zero (`set_lora_trainable_(False)`, LoRA LR multiplier 0).
* **Steps and tokens**: 240 optimizer steps × 4 micro-batches × a 4-token-aligned pack of 8,192 tokens =
  32,768 tokens per step, 7.86 M tokens in all (≈ 3.3 passes over the supervised rows); the
  `DualCursorPackedScheduler` draws 22 % of packs from the retention bucket.
* **Loss** (`chunked_head_ce_kl_stop`): per-document cross-entropy on the supervised span + 0.18 × KL to the frozen
  base model's own coda output (the "teacher coda", computed from the same anchor at T=1) + 0.04 × a Bernoulli stop-
  hazard term on `</think>` / `<|im_end|>`; retention packs contribute the KL term only.
* **Schedule**: cosine with 15 warm-up steps over the 240 steps for the entry / mixer groups (base LR 1e-4, state
  gates × 12), weight decay 0.01, AdamW; `delta_rms_match` RMS-matched cross-pass deltas.
* **Depth**: every step runs the chosen depth (`--train-passes T`), so the T=2 arm never computes a third pass during
  training and the T=3 arm always computes three.
* **Evaluation and selection**: `evaluate_validation_ablations` on the 48 val rows at steps 0, 40, 60, 80, 120, 160,
  200, 240 reports `nll_base_t1`, `nll_t2`, `nll_anchor_only_t2`, `nll_t3` (teacher-forced NLL in nats per supervised
  token) and the gains. At step 0 every adapter is an exact identity, so `nll_t2 = nll_t3 = nll_base_t1`.
  `ckpt_best` is the evaluated step with the lowest `nll_tT` *below the step-0 value*; the budget guard aborts at step
  60 if `loop_gain_tT < 0.001` nats/token (it did not fire: T=2: loop_gain_t2 = +0.00672 at step 60 / T=3: loop_gain_t3 = +0.00691 at step 60). Every evaluated step is also
  saved, and the served file is `ckpt_best_alesha_v3.safetensors` (+ `.json` sidecar with the loop config, the SHA-256
  of the tensors and the val block); every evaluated step's files, the metrics and the launch command of the three
  training runs are on the Hub under `checkpoints/<run>/` of `Msip/Looped-Qwen4-35B-A3B` (the §7 bullet of 2026-12-06
  ≈ 22:26 UTC).
* **Smoke**: a two-step run of the same command (`SMOKE=1`) on the full anchor store on 2026-12-05 05:43 UTC
  (see the smoke log) preceded the arms.
* **Results of training**: **T=2 arm**: 240 steps in 2 h 32 min on GPU 0; held-out NLL (nats/token) base T=1 0.16613 → nll_t2 0.15789 at the selected step 240 (loop gain +0.00824); nll_t2 at step 240 = 0.15789. **T=3 arm**: 240 steps in 3 h 39 min on GPU 1; held-out NLL (nats/token) base T=1 0.16613 → nll_t3 0.15807 at the selected step 160 (loop gain +0.00806); nll_t3 at step 240 = 0.15828.

## 4. Serving

`third_party/loopedqwen/vllm_looped_qwen38` at upstream `33bc0da` (the first revision able to serve adapters whose
mixers sit on a subset of the core layers: `has_mixer_slot`, identity staging for the other core steps, deferred
Hyper-Connection combine), installed editable into `/opt/vllm` (vLLM `0.1.dev26393+gf247de72b`). `bench/common.py`
builds every engine the same way: `compilation_config {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}`, Triton GDN
prefill, fp8 indexer KV, PLE table offloaded, `enable_prefix_caching False`, `VLLM_LOOPED_CD_OMEGA=0.0` (plain T-pass
refinement, no LoopCD; the LoopCD arms of §1 start their engine with the arm's ω and `VLLM_LOOPED_CD_REF=first` instead
and set ω per batch through the plugin's `set_loop_cd_omega` / `set_loop_cd_thinking` RPCs, §5), `VLLM_LOOPED_NUM_PASSES=T`,
adapter hot-swapped per arm through `reload_loop_adapters`. The
stock arm runs vLLM's own `Qwen4ExpForCausalLM` without the plugin; section 6 shows the plugin's T=1 path equals it.
The ablation arms (§1) run the same stock classes with the plugin's env-guarded `qwen4_ablation` switches:
`install_from_env()` at the end of the plugin's `register()` (which vLLM runs in every engine process) patches
`Qwen4ExpPLELayer.forward` when `VLLM_QWEN4_ABLATE_PLE=1` and installs the `QSAIndexer` budget check when
`VLLM_QWEN4_QSA_BUDGET` is set; with neither variable set it installs nothing, so the engines of every other arm are
unchanged (`bench/common.py` clears both variables before every engine build, and every summary records `ple` /
`qsa_budget`, `on` / `null` for the main, LoopCD and GLM-style arms).

## 5. Evaluation

Benchmarks: GPQA Diamond (198), HealthBench Professional (525 conversations, non-official grader), AutomationBench
public, Terminal-Bench 4.1 (66 tasks) and DeepSWE v1.1 (113 tasks; both since 2026-12-06, the paragraphs after the
ablation arms), and nine reference suites (HumanEval+ direct/think, MBPP+ direct/think, HumanEvalFix, MMLU-Pro-500,
LiveCodeBench v6, AIME 2024, AIME 2025). Generation: `bench/run_arm_sweep.sh` (one engine = one topology; stock and
adapters use identical prompts, seeds, caps and `VLLM_LOOPED_CD_OMEGA=0.0`). Every row stores the full completion. The
LoopCD arms (§1) run through the same harness with a fifth arm field (`|cd_omega=<ω>,cd_ref=first`; `bench/common.py`
`ArmSpec` / `activate_arm`): the engine starts with the arm's ω and reference pass, `activate_arm` sets ω for
thinking-mode batches and 0 for the direct-answer suites (the reference suites run as two batches per LoopCD arm), and
every summary and HealthBench row records `cd_omega` / `cd_ref`; AutomationBench's server is started with the same two
variables, so the arm's ω applies to every generation it serves, and the run is refused unless the serve log shows the
adapter loaded with that ω. The stock arm's generation runs (started 2026-12-05 in the earlier segment, no LLM
involved) are kept and moved under `/dev/shm/bench/adapter_study/stock`; the loop arms are generated with the same
harness after training. Every LLM-graded number is produced twice, by the pinned grader and by the second grader
(GPT-5.4 low, §7), from the same responses.

The Rapid-MLX ablation arms (§1) run through the same harness with the fifth arm field `|ple=off` (`abl_nople`) or
`|qsa_budget=8192` (`abl_qsa8k`) on the stock model (`scripts/study/ablation_arm.sh sweep <nople|qsa8k>` →
`bench/run_arm_sweep.sh`; `finish` runs the pinned grader's extraction and HealthBench grading under the grading lock
and then the second grader, as for every other arm). `bench/common.py` sets the plugin's variable, passes the budget
as `hf_overrides {"text_config": {"indexer_budget": N}}` and after the build reads the state back from every worker
(`check_ablation`: the patch mark on every `Qwen4ExpPLELayer`, the `token_topk` of every `QSAIndexer`, the engine
config's `indexer_budget`; the run aborts on any mismatch, and the readback line `[bench] ablation: ...` is in each
step's log). AutomationBench's server (`bench/automationbench.sh`) is started with the same variable and override, and
the run is refused unless the serve log carries the plugin's evidence line (and refused if it carries one for an arm
that is not ablated). Every summary and HealthBench row records `ple`, `qsa_budget` and `max_model_len`;
`scripts/make_results.py` checks them against the arm and quotes the engine logs' evidence lines. Before any
benchmark, `bench/ablation_smoke.py` (`ablation_arm.sh smoke`) builds the 8,192-budget engine at the largest context
the study serves (69,632), the stock engine and the PLE-off engine on one GPU, and checks that the 8,192-budget
engine's first greedy token equals stock's on prompts within the 2,048-token budget and that the PLE-off engine's
output differs from stock's; its JSON is quoted in the results. The decode profile (`ablation_arm.sh profile`, one
`bench/decode_profile.py` run per row, outputs under `<bench>/decode_profile/`) uses the GPQA engine settings
(max_model_len 40,960, CUDA graphs for decode, fp8 indexer KV, PLE table offloaded), batch size 1, greedy with
`ignore_eos`, D = 256 decode tokens per run, decode ms/token = (wall(prefill + D) − wall(prefill + 1)) / D over 5
paired repeats per prompt length (median reported, min–max shown), memory read back from the worker after the build,
and a separate 128-token run under the torch profiler (CUDA activities only) whose kernel durations are summed by
kernel name and attributed to components (the full kernel map is kept in the JSON so the attribution can be re-done).
The read-backs go through string-named methods of the plugin's worker extension (`qwen4_ablation_state`,
`qwen4_tensor_inventory`, `loop_cd_state`), attached to every engine of the study, because vLLM serialises RPC methods
by name and the study does not enable pickle-based serialisation (the LoopCD arms' earlier ω read-back used a Python
callable and was therefore "unavailable" in their logs; their ω evidence is the plugin's own adapter-load lines, §7).

Terminal-Bench 4.1 (author's order of 2026-12-06 ≈ 18:00 UTC, verbatim: "i set up modal here are the instructions, i
want the run the necessary benchmarks now:", followed by the `modal token set ... --profile=siper-matthew` and `modal
profile activate siper-matthew` commands; the token lives in `~/.modal.toml`, outside the repository): the published
dataset `terminal-bench/terminal-bench@4.1.0` (66 tasks) through Harbor (`uv tool install 'harbor[modal]'`; the task
sandboxes run on Modal because this container cannot run Docker), agent Terminus 2 (json parser; no turn cap; the
dataset's own agent timeouts) told the served window through Harbor's `model_info` (65,536 input / 32,768 output
tokens; litellm's registry does not know the served model, and without the entry Harbor assumes a 1,000,000-token
context) and run with context summarisation off (`--ak enable_summarize=false`): the budget of a trial is one
65,536-token context, and a trial that fills it ends there, verified as it stands (ContextLengthExceededError;
Harbor's policy: reward valid, no retry; `bench/terminal_bench_harbor.yaml`, passed with `harbor run -c`, gives the
exact-fit BadRequestError of this vLLM build the same policy, and the summary refuses a job in which a BadRequestError
carries any other message) -- the budget notion of mini-swe-agent on DeepSWE, independent of the arm's speed; §7
records why (the wave of 19:50 UTC, run with Harbor's defaults, thrashed at the wall, and summarisation on would run
every unfinished trial to the 8-h timeout); `reasoning_effort xhigh` on every request, sampling = the model's
generation_config (the server's defaults, as for every other suite), K = 3 attempts per task (`-k 3`), the per-task
mean then the mean over tasks -- Artificial Analysis's protocol, the source the model card cites for its 21.2 (its
methodology page states the three-attempt average but names no agent for 4.1); concurrency 10 trials per arm; a trial
that raised an infrastructure exception (sandbox build or start) is retried up to twice (`-r 2`), and an errored trial
is excluded from the mean (Harbor's rule) and counted in the summary. The model is served per arm by
`bench/serve_arm.sh` (vLLM's OpenAI server under the exact engine settings, arm grammar and serve-log verification of
the AutomationBench runs, bound to 127.0.0.1 behind a bearer key generated per run, mode 600) and reached from the
sandboxes through a Cloudflare quick tunnel (HTTPS; the key is required, checked end to end, and an unauthenticated
request is checked to be rejected before the run starts); the real OpenAI, Anthropic and OpenRouter keys and the HF
token are removed from Harbor's environment, so the throwaway server key is the only credential the sandboxes see.
`bench/terminal_bench.sh` writes `terminal_bench_<arm>.summary.json` in the shape of the other summaries (`acc_pct` =
mean reward over valid trials, the per-task means, errors, agent seconds, output tokens, the job id and times) and
refuses an incomplete or error-ridden job (fewer than 66 tasks, fewer than 198 trials, more than 6 errors) unless
`TB_ALLOW_INCOMPLETE=1`; `scripts/study/terminal_bench_wave.sh` runs several arms at once, one GPU each, and skips an
arm whose summary exists. Checks before the runs: Harbor's oracle agent solved `vllm-deepseek-streaming` in a Modal
sandbox (reward 1.0, 2.7 min), and a Terminus 2 trial against the stock FP8 server reached the model with reasoning on
every turn; the one-task smoke of the fixed agent (21:06 UTC, §7) ended at the wall as a graded trial. The stock arms
(BF16 and FP8) and the eight adapter arms were to be run; the GLM-style arm and the ablation arms were queued behind
them. `scripts/make_results.py` reads the suite as `terminal_bench_4_1` (66 tasks expected) and adds it as the fourth
row of the comparison against Qwen's figures; its length cell is mean output tokens per trial / errored trials.
Stopped: on the author's order of 2026-12-06 23:23 UTC ("Stop both suites", then "stop all of the modal runs"; §7)
every job of the suite was stopped. The relaunched wave of 21:15 UTC ran DeepSWE first on every GPU and no
Terminal-Bench job of it had started; the only Terminal-Bench trials on disk are the archived waves cut by the spend
limit (18:51 UTC) and stopped for the context wall (21:14 UTC), which this study does not score; the suite has no
summary and no figure of it is reported.

DeepSWE v1.1 (author's order of 2026-12-06 ≈ 20:00 UTC, verbatim: "no start DeepSWE as well", reversing the "Not now"
of 19:55 UTC): the dataset `datacurve/deep-swe-1-1` (113 tasks, 91 repositories, five languages; downloaded from the
Harbor registry to `/dev/shm/data/deepswe_1_1`, the count checked before every run) through Pier 0.3.1 (`uv tool
install datacurve-pier`; Datacurve's Harbor fork, the harness behind every score on the public leaderboard, whose page
states that all leaderboard scores were produced with Pier running mini-swe-agent on Modal and that pass rates are
computed over the completed trials), agent mini-swe-agent pinned to 2.4.6 for every arm (`--ak version=2.4.6`,
installed into the task image; the leaderboard names no version), model class auto = mini-swe-agent's
`litellm_response` class for `openai/` models (the OpenAI Responses API of the vLLM server; the class Pier uses for
the leaderboard's OpenAI-compatible models), `reasoning_effort xhigh`, sampling = the model's generation_config,
65,536-token context, one attempt per task (`-k 1`: pass@1 over completed trials, the leaderboard's metric; the
leaderboard does not state its attempts per task), concurrency 10, infrastructure retries 2, the dataset's own
timeouts (agent 5,400 s; verifier 1,800 s in a separate fresh container that applies the collected `git diff` and runs
the task's tests); reward 1 / 0; a trial whose agent timed out or exited non-zero is still verified and graded; a
trial that ended without a reward is an error, excluded from the mean and counted. `bench/deepswe.sh` writes
`deepswe_<arm>.summary.json` (pass@1 over graded trials with a 95% Wilson interval, the per-task mean, agent timeouts,
non-zero exits, errors, agent seconds, output tokens, and -- read from each trial's mini-swe-agent trajectory, since
Pier runs the agent through `tee` and an agent that died of an exception still exits 0 and is verified and graded 0 --
how every run ended: submitted; at the window (`n_context_wall`, by kind: three consecutive responses cut by the
window, a request the server rejected, or a prompt that fills the window exactly); a format-error exit away from the
window; or an exception the protocol does not foresee, a connection error or a rate limit, counted apart) and refuses
an incomplete or error-ridden job (fewer than 113 tasks, trials ≠ tasks × attempts, more than max(1, trials/33) errors
or unforeseen exits) unless `DS_ALLOW_INCOMPLETE=1`; the exit accounting was added at 22:05 UTC on 2026-12-06 while
the first jobs ran (their launchers hold the earlier script, so each finished job's summary is rebuilt with
`--summary-only`). The first seven trials to finish (21:33-21:52 UTC, four arms) all ended at the window after 23-30
steps and 13-20 min of agent time, peak context 61,376-63,947 tokens, with an empty submission and reward 0. The
server, tunnel and key handling are Terminal-Bench's; the throwaway key and the tunnel URL reach Pier only as
`OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_API_BASE` in its own environment (Pier passes them into the agent
sandbox and allow-lists the tunnel's host in the sandbox's egress proxy; the tasks otherwise run without network),
with the real keys removed. mini-swe-agent has no context summarisation: a trial whose conversation fills the
65,536-token window ends there (vLLM caps each later output at the remaining room, three consecutive format errors end
the run with `RepeatedFormatError` and an empty submission, and the verifier grades the sandbox as it stands) -- one
context per trial. Smoke (2026-12-06 20:17-20:33 UTC, `_ds_smoke`, excluded from the results): one task
(`abs-module-cache-flags`) through Pier on Modal against the running stock FP8 server: the Responses route worked end
to end (47 calls, reasoning on every turn), the agent filled the window after 44 steps and exited
`RepeatedFormatError`, and the verifier graded it 0 (F2P 0/20, P2P 3/3). Qwen's 61.8 names no source and the model is
not on the public leaderboard, so the protocol behind the published figure is unknown; `make_results.py` reads the
suite `deepswe_1_1` as the fifth row of the comparison against Qwen's figures (marker ¶), its cells `pending` until
each arm's summary exists. The ten published arms ran DeepSWE on Modal in per-GPU chains
(`scripts/study/modal_chain.sh`: a job starts once no launcher names the GPU, `nvidia-smi` lists no compute process on
it and its memory reads below 2,048 MiB twice 20 s apart). Stopped: on the author's order of 2026-12-06 23:23 UTC (§7)
the wave was stopped 2 h 7 min into its single attempt, with trial directories (each with its `result.json`) of 30
(stock FP8), 18 (loop T=2), 15 (loop T=3), 17 (LoopCD T=2), 14 (LoopCD T=3), 17 (loop T=2 FP8), 16 (loop T=3 FP8) and
16 (LoopCD T=2 FP8) of the 113 tasks on disk under `<arm>/deepswe/jobs/<arm>/`, the trials in flight cut with their
sandboxes, and the stock BF16 and LoopCD T=3 FP8 jobs, second in their chains, never started; no summary was written
(the run records carry only the start), so no figure of the suite is reported and its cells would read `pending` even
with the rows restored.

Transport of the agentic suites (Terminal-Bench 4.1 and DeepSWE v1.1): the sandboxes reach each arm's vLLM server
through a Cloudflare quick tunnel (HTTPS; the server requires the throwaway bearer key) and, from the relaunch
recorded in §7 on, through `scripts/study/keepalive_relay.py` between the tunnel and the server. Cloudflare answers
524 when the origin sends no response headers within 100 s and cloudflared then closes the origin connection, so a
non-streaming completion whose generation lasts over 100 s is cancelled (vLLM aborts it), litellm raises Timeout and
the agent retries the step -- a step can then only succeed by a shorter sample, a loss that grows with the arm's time
per token. On the DeepSWE wave of 21:15 UTC, with the tunnels straight to the servers, cloudflared's own request log
against the servers' completed requests gives, for the wave's first 50 minutes, 16% of the stock FP8 server's requests
cancelled and 25-39% of the looped arms' (loop T=2 31%, loop T=3 31%, LoopCD T=2 29%, LoopCD T=3 39%, loop T=2 FP8
30%, loop T=3 FP8 36%, LoopCD T=2 FP8 25%); the agent logs of the finished trials hold the 524 pages Cloudflare
returned. The relay forwards every request verbatim and relays every answer that arrives within 85 s as it is; past 85
s it commits a 200 application/json chunked response and writes one space every 30 s until the server answers, then
the body (leading whitespace is valid JSON; the client parses the answer as usual); a late answer that is not a 200
drops the connection, which the client reads as a connection error and retries -- the only case in which the relay
changes what the client sees. Test against the running stock FP8 server (2026-12-06 22:10-22:20 UTC): a 14,000-token
chat completion of 316 s through a quick tunnel to the relay arrived whole (headers after 25 s, no 524, nothing
cancelled), the same request to the relay directly likewise, and a 4,000-token completion of 94 s through the tunnel
parsed as JSON after Cloudflare's gzip. Every run's summary carries the relay's counters (`relay_stats`: answers
committed past 85 s, late answers dropped). No job ran through the relay: the wave on the old transport was stopped on
the author's order of 2026-12-06 23:23 UTC before any relaunch (§7).

Grading — no verdict comes from Qwen4:

| suite | verdict |
|---|---|
| code suites, LiveCodeBench, HumanEvalFix | execution against the suites' tests (grader sandbox) |
| AutomationBench | harness assertions over the simulated tool world's end state (no LLM verdict). The world's own ChatGPT tool and the Salesforce SOQL/SOSL fallbacks call the real OpenAI API (`gpt-5-mini` / `gpt-4o-mini` defaults; the agent may name the model), as the upstream README assumes; see §7 |
| Terminal-Bench 4.1 | the task's own test suite, run by Harbor's verifier inside the sandbox after the agent finishes (reward 1 or 0; no LLM verdict); a trial whose sandbox failed is an error, excluded from the mean and counted |
| DeepSWE v1.1 | the task's own test suite, run by Pier's verifier in a separate fresh container on the collected patch after the agent finishes (reward 1 or 0; no LLM verdict); a trial whose agent timed out or exited non-zero is still verified and graded; a trial that ended without a reward is an error, excluded from the mean and counted |
| GPQA, MMLU-Pro, AIME | **The LLM grader reads off the final answer** (`bench/llm_answer_grade.py`: extraction only, never solving; a response whose `<think>` never closes has no answer), exact match with the gold key; the regex scorer's verdict is stored beside it and agreement is reported |
| HealthBench Professional | **The LLM grader answers the simple-evals rubric template verbatim**, one call per rubric item (cap 16,384 tokens for reasoning + verdict), one re-sample with a different seed for an unreadable verdict; a rubric item still without a verdict counts as *not met* and is reported as `unparsed_grades` (`bench/healthbench_pro.py grade --grader llm`); every call's reasoning and verdict are stored |

The LLM grader is `deepseek/deepseek-v4.1-flash-1017` (DeepSeek V4.1 Flash, the 2026-10-17 snapshot) via OpenRouter,
host pinned to Google (Vertex AI, global; `allow_fallbacks: false`), `reasoning_effort: max`, pinned once in
`scripts/openrouter_client.py` (§7 records why this host and the grader it replaced). Smoke tests on the installed code
(copies of stock rows; outputs under `/dev/shm/bench/_smoke_*`, which `make_results.py` never reads): HealthBench grader
on 2 examples, 7 rubric calls, all verdicts parsed, $0.0066; GPQA extraction on 6 rows: 6 / 6 agreement with the regex
scorer, $0.0016; AIME 2024 on 6 rows: 5 extraction calls (one completion whose `<think>` never closed is "no answer" for both
readers), 6 / 6 agreement, $0.0021; MMLU-Pro on 6 rows: 6 / 6 agreement, $0.0013.

## 6. Trainer / serving parity and causality (`bench/parity_probe_torch.py`, `bench/parity_probe_vllm.py`, `bench/parity_summary.py`)

The trainer's held-out set (the anchor store's 48 `val` rows, 62,780 supervised tokens) is scored
teacher-forced three ways on identical token ids: by the trainer from the stored anchors (its own val metric, which
reproduces `ckpt_best.json`'s `val` block), by the trainer with the prelude recomputed live (what a server computes),
and by the serving plugin (`prompt_logprobs`), at T=1 (stock), T=2 and T=3 for each adapter:

Adapter `loop_t2` (SHA-256 `d7d6c2650148b4ed…`):

| arm | depth | tokens | trainer anchor fwd | trainer live fwd | vLLM plugin | live − vLLM | mean abs per-item | max abs per-item |
|---|---|---|---|---|---|---|---|---|
| stock | 1 | 62780 | 0.16613 | 0.16613 | 0.16544 | 0.00069 | 0.0028 | 0.01729 |
| loop_t2 | 2 | 62780 | 0.15789 | 0.15789 | 0.15747 | 0.00042 | 0.0026 | 0.00808 |

Adapter `loop_t3` (SHA-256 `58752df98c739d16…`):

| arm | depth | tokens | trainer anchor fwd | trainer live fwd | vLLM plugin | live − vLLM | mean abs per-item | max abs per-item |
|---|---|---|---|---|---|---|---|---|
| stock | 1 | 62780 | 0.16613 | 0.16613 | 0.16547 | 0.00066 | 0.00286 | 0.01729 |
| loop_t3 | 3 | 62780 | 0.15807 | 0.15807 | 0.15717 | 0.0009 | 0.00214 | 0.00696 |

Causality: replacing every token after a split position (inside the supervised span) by random ids changes
**the next-token log-probabilities before the split by at most 12.71 nats at a token and 0.1101 nats per token on average, against 8.71 and 0.1120 for the batch-composition control (the unchanged sequence scored as row 0 of a two-row batch); the forward is bit-deterministic for a fixed batch**, at T=1, 2 and 3 on three items. This full-model statistic cannot see a leak below the
kernels' chaos level: the bf16 MoE forward is bit-deterministic for a given batch, but any change of batch composition
(scoring the unchanged sequence as row 0 of a two-row batch; in vLLM, prefilling a prompt first rather than later in a
batch) changes the grouped-GEMM tiling, and the rounding differences flip expert choices and move next-token
log-probabilities by O(1) nats at some positions (about 0.07 nats per token mean absolute change). The perturbation
effect is therefore reported next to that control, and a leak would make it systematically larger. Causality itself
is established per position-mixing component in fp32, where the floor is exactly zero: **sparse attention (trainer path vs transformers reference, layers 3, 7, 11): max abs difference 7.1e-06 on outputs of mean magnitude 0.46, prefix change under suffix replacement 0 (reference 0) while the suffix changes by 5.78; gated-delta-rule kernel (fla, the trainer's path) prefix change 0, pure-torch reference 0, fla vs pure-torch reference max abs difference 9.77e-04 on outputs of mean magnitude 0.011; causal conv prefix change 0**. The
remaining components (MoE experts and routers, hyper-connections, norms, the per-layer n-gram embedding, which shifts
tokens to the right) act per token. Files: `/dev/shm/bench/parity/*.json`; the diagnostic logs
`/dev/shm/logs/adapter_study/causality_*.log` and `vllm_prefix_vs_full.log`.

## 7. Determinism, provenance, costs

* The data, rows, anchors and both training runs are seeded (seed 42 everywhere upstream's recipe seeds; the trainer's
  data order from seed 42 + 100). vLLM sampling is seeded per request; bf16 kernels on different batch compositions
  are not bit-reproducible, so the distilled traces are reproducible in distribution.
* Every grader call carries a stable seed derived from its purpose and inputs; OpenRouter and the host do not promise
  bit-exact determinism, so every call is logged (ledgers: model, provider, response id, usage, cost, latency, request
  hash) and verdict texts are stored with the graded rows. Grader costs, pinned grader, from the full runs: HealthBench
  ≈ $0.0017 per rubric call (≈ $1.97 per arm); answer extraction ≈ $0.00027 per row ($0.20 for the stock arm's 758 rows); second grader (GPT-5.4 low, full runs):
  ≈ $0.0086 per rubric call (≈ $9.75 per arm), extraction ≈ $0.002 per row ($1.50 for the stock arm's 758 rows). Self-distillation, anchors and training cost GPU time only.
* HealthBench grading of the stock arm ran twice, and only the second pass is used. The first pass (06:43–07:05 UTC,
  per-call cap 6,144 tokens) scored 60.53 % with 9 of 1,135 rubric items unparsed: seven calls failed on all eight
  retries with `malformed SSE chunk` because the stream reader split decoded text with Python's line splitter, which
  also breaks on Unicode separators (U+2028 etc.) that a JSON payload may contain; two calls spent the whole cap on
  reasoning and returned no verdict. The reader now splits on newlines only (`scripts/openrouter_client.py`) and the
  cap is 16,384 (`grader_max_tokens` in every summary). The second pass (07:10–07:23 UTC, same seeds, same template,
  same grader) scored 61.2 % with 0 unparsed items, 1 re-sample and 0 failed calls ($5.78); the first pass is kept
  under `/dev/shm/bench/adapter_study/healthbench/_superseded_grader_qwen3.8max/_superseded_cap6144_streambug/` (summary,
  grades, grader calls, log). Both Qwen3.8-Max passes were superseded by the grader change below; the loop arms were never
  graded by Qwen3.8-Max. All three arms are graded once by the final grader with the fixed reader and the 16,384 cap.
* **Grader replaced (author's instruction of 2026-12-05 11:55 UTC: "Use deepseek 4.1 flash via open router key as the
  grader"; pin installed 12:06 UTC, commit 1d85976).** The LLM grader changed from Qwen3.8-Max 0902 (Alibaba) to
  DeepSeek V4.1 Flash, snapshot 2026-10-17 (`deepseek/deepseek-v4.1-flash-1017`, the dated id rather than the movable
  undated one). DeepSeek's own endpoint is
  excluded by the OpenRouter account's guardrail against providers that may train on paid inputs ("Paid model training
  violation (account settings)" in the routing error), so the pin is the Google (Vertex AI, global) host of the same
  snapshot with `allow_fallbacks: false`; OpenRouter reports no quantisation for it, and it accepts `seed`,
  `response_format` and every effort spelling (probe of 2 prompts × 5 spellings × 2 samples: 68–184 reasoning tokens
  per call, `max` the highest mean, so `max` stays the pinned level). Everything graded before the change is kept and
  superseded: the stock HealthBench gradings (two Qwen3.8-Max passes: 60.53 % with the broken reader, 61.2 % with the
  fixed one, $5.78 for the second) under `healthbench/_superseded_grader_qwen3.8max/`, and the stock extraction summaries
  (GPQA 82.32 %, MMLU-Pro 81.2 %, AIME 2024 / 2025 93.33 / 96.67 %, 191 / 498 / 30 / 30 agreements with the regex
  scorer, $1.39) under `stock/_superseded_grader_qwen3.8max/`. All three arms are graded by the new grader with the
  same seeds, template and caps, so every reported LLM-graded number comes from one grader. The re-grade ran on
  2026-12-05 12:17–12:27 UTC from the study tree: the stock extraction verdicts came out identical to the superseded
  Qwen3.8-Max ones row for row (same accuracies, the same 191 / 498 / 30 / 30 agreements; $0.20 for the four files),
  and the three arms' HealthBench responses were graded in one pass (1,135 rubric calls per arm; $1.98 / $1.97 / $1.96
  for stock / loop_t2 / loop_t3, $5.91 in all; one loop_t3 call hit the 16,384-token grader cap on both of its samples,
  so that criterion counts as not met). On the same stock responses the score moved from 61.2 % (Qwen3.8-Max) to
  61.32 % (DeepSeek). The `grader_api` block of a HealthBench summary is the grading process's cumulative counter, so
  the stock summary, written last, shows the whole three-arm pass; per-arm costs come from the ledger. A first launch
  of the re-grade without the study's output-directory exports graded a stock HealthBench file from an earlier,
  non-study run ($1.94, 1,135 calls); it is quarantined under `/dev/shm/bench/_misdirected_hbgrade_20261205/` and
  nothing from it is used.
* **Second grader added (author's instruction of 2026-12-05 12:44 UTC: "Let's also run gpt 5.4 low reasoning as a
  grader too").** GPT-5.4 at `reasoning_effort="low"`, the judge model and effort behind the official HealthBench
  Professional numbers, grades everything the pinned grader grades: every arm's HealthBench responses and the GPQA /
  MMLU-Pro / AIME extraction. It is profile `gpt54low` of `scripts/openrouter_client.py` (`openai/gpt-5.4` on
  OpenRouter, provider pinned to OpenAI with `allow_fallbacks: false`; the undated alias, because OpenRouter lists no
  dated id, which OpenAI's model list resolved to `gpt-5.4-2026-03-05` on the day), selected with `STUDY_GRADER=gpt54low`
  and run by `scripts/study/grade_second_judge.sh` with the same template, seeds and caps into directories of its own
  (`healthbench_gpt54low/`, `<arm>/gpqa_diamond_gpt54low/`, `<arm>/ref_suites_gpt54low/`), so the pinned grader's files
  are untouched. The pinned grader remains the study's primary; the second grading is reported beside it. OpenAI's
  official HealthBench implementation is internal, so this is the official judge model over the public simple-evals
  template, not an official score. Probe: three calls, OpenAI host confirmed, identical seeds gave identical text, JSON
  mode accepted, cost at the list price ($2.50 / $15 per M tokens). Smokes: HealthBench 2 examples / 7 calls, all
  verdicts parsed, $0.047; GPQA 6 / 6 agreement, $0.013; MMLU-Pro 6 / 6, $0.010; AIME 2024 6 / 6 (5 calls), $0.016.
  Full runs (12:50–12:55 UTC): HealthBench stock 60.45 % / loop_t2 59.54 % / loop_t3 61.35 % under GPT-5.4 low against
  61.32 / 61.38 / 62.31 % under the pinned grader on the same responses, every verdict parsed, no re-sample, $9.55 /
  $10.21 / $9.49 per arm ($29.25); the stock extraction read exactly the same answer as the pinned grader on every row
  (198 / 500 / 30 / 30), $1.50. The loop arms' extraction follows as soon as their reference rows are graded by the
  pinned grader. `scripts/make_results.py` reports the second grader in a section of its own; the chart and the
  headline table carry the pinned grader.
* **LoopCD arms added (author's instruction of 2026-12-05 12:56 UTC: "I also want to test adding in one loopCD like ... to see what diff that makes on the results").** Design in §1. Implementation: an optional fifth
  arm field `cd_omega=<ω>,cd_ref=<first|prev>` in `bench/common.py` (`ArmSpec.parse`, `activate_arm`), honoured by the
  GPQA, HealthBench and reference-suite harnesses and by `bench/automationbench.sh` (commit 9e68191), and the launcher
  `scripts/study/loopcd_arm.sh` (`sweep <T>` / `finish <T>`; commits 9e68191 and 14ebe3b). The plain arms' code path is
  unchanged (ω 0.0 in the engine environment, `set_loop_cd_omega(0.0)`, no `VLLM_LOOPED_CD_REF`). The engine's effective
  setting cannot be read back through vLLM's RPC (it serialises only the plugin's named worker methods), so the evidence is
  the plugin's load line (`... cd_omega=0.150` / `0.200`), the harness's own `LoopCD omega=… for thinking=…` lines and the
  `cd_omega` / `cd_ref` fields of every summary and response row. Smoke on GPU 2, 13:21–13:23 UTC, with the T=3 adapter
  (outputs under `/dev/shm/bench/_smoke_loopcd/`, never read by `make_results.py`): GPQA on 2 items with `cd_omega=0.150`
  in the load line and in the summary; reference suites as two batches, AIME 2025 (thinking, ω 0.15) and HumanEval+ direct
  (ω 0; its summary records `cd_omega 0.0`). Arms launched from the main checkout at 13:31:23 UTC: `loopcd_t3` (ω 0.15) on
  GPU 2 and `loopcd_t2` (ω 0.20) on GPU 4, steps GPQA → HealthBench → reference suites, each followed by `loopcd_arm.sh
  finish` (pinned grader under the shared lock, then the second grader); their AutomationBench runs were queued at 13:32:50
  UTC behind the jobs occupying GPU 0 (the stock real-key run) and GPU 5 (the superseded placeholder-key T=2 run). The
  arm tags are `loopcd_t<T>` because the study's finishers identify the plain arms by `--arm loop_t<T>` in the process list.
  **T=2 LoopCD sweep finished; grading (18:33 UTC).** The loopcd_t2 gpqa,hb,ref sweep on GPU 4 ended at 18:33:56 UTC
  (GPQA 13:31–14:07, HealthBench generation 14:07–15:05, reference suites 15:05:36–18:33:56, 3 h 28 min). Both LoopCD
  arms' HealthBench responses had already been graded by the pinned grader in the hbgrade pass of `finish_one_arm.sh
  2` (17:05–17:13 UTC; summaries written 17:08:58 and 17:12:47; the pass grades every responses file without a
  summary). `loopcd_arm.sh finish 2` started at 18:34 UTC: the pinned grader's answer extraction (GPQA, MMLU-Pro, AIME
  2024 / 2025) completed at 18:34:26 UTC; its hbgrade pass waits while the GLM arm's HealthBench generation runs on
  GPU 7 (expected ≈ 19:10 UTC) and will then grade that arm's responses too, after which the second grader runs for
  loopcd_t2. The loopcd_t3 sweep (GPU 2) is in its reference suites (since 15:31:50 UTC, ≈ 5 h expected).
  **T=2 LoopCD arm graded under both graders (19:19 UTC).** `loopcd_arm.sh finish 2` completed at 19:19:09 UTC (rc 0):
  extraction grading 18:33:56–18:34:26, the hbgrade pass 19:14:26–19:17:41 (nothing of this arm left to grade; it
  graded the GLM arm's fresh responses, see that bullet), the second grader 19:17:42–19:19:09. Scores, loopcd_t2 /
  loop_t2 / stock (pinned grader, LLM-read where applicable): GPQA 83.8 / 84.3 / 82.3; MMLU-Pro 81.8 / 81.8 / 81.2;
  AIME 2024 93.3 / 96.7 / 93.3; AIME 2025 96.7 / 90.0 / 96.7; LiveCodeBench v6 61.1 / 70.3 / 68.0 (107 vs 123 vs 119
  of 175 solved; 31 / 29 / 32 length-truncated at the 65,536 cap, so not a truncation artefact); HumanEval+ think 75.6
  / 78.7 / 78.7; MBPP+ think 81.2 / 81.0 / 82.0; HumanEvalFix 96.3 / 99.4 / 97.0; HealthBench 61.3 / 61.4 / 61.3
  (GPT-5.4 low: 60.8 / 59.5 / 60.5). Reading so far: inference-time LoopCD at ω = 0.20 on the T=2 adapter leaves the
  knowledge and medical suites unchanged and costs on code, most on LiveCodeBench. Its AutomationBench (GPU 5) was at
  139/570 groups at 19:08 UTC.
  **T=3 LoopCD sweep finished; extraction grading done (20:30 UTC).** The `loopcd_t3` gpqa,hb,ref sweep on GPU 2 ended
  at 20:29:23 UTC (reference suites 15:31:50–20:29:23, 4 h 58 m); `loopcd_arm.sh finish 3` graded the extraction
  suites with the pinned grader 20:29:23–20:29:56 and holds the grading lock while a HealthBench generation (the PLE-
  off arm's, GPU 4) runs — its hbgrade pass then grades whatever responses file has no summary (loopcd_t3's
  HealthBench was graded earlier: 60.8 %, 7 length-truncated), and the second grader follows. Scores, loopcd_t3 /
  loop_t3 / stock (pinned grader, LLM-read where applicable): GPQA 84.3 / 85.4 / 82.3; MMLU-Pro 81.8 / 81.8 / 81.2;
  AIME 2024 96.7 / 93.3 / 93.3; AIME 2025 93.3 / 96.7 / 96.7; LiveCodeBench v6 68.0 / 64.6 / 68.0 (119 / 113 / 119 of
  175 solved; 28 / 31 / 32 length-truncated); HumanEval+ think 78.0 / 80.5 / 78.7; HumanEval+ direct 77.4 / 77.4 /
  78.7; MBPP+ think 83.6 / 82.8 / 82.0; MBPP+ direct 76.5 / 77.3 / 77.8; HumanEvalFix 97.6 / 97.6 / 97.0; HealthBench
  60.8 / 62.3 / 61.3. Reading so far, both LoopCD arms together: inference-time LoopCD moves the suites by at most a
  few points in either direction (T=2, ω = 0.20: LiveCodeBench −9.2, HumanEval+ think −3.1; T=3, ω = 0.15:
  LiveCodeBench +3.4, HumanEval+ think −2.4, HealthBench −1.5, GPQA −1.0) with no consistent gain over the plain
  adapters. AutomationBench for both arms is still running (loopcd_t2 at 29 %, loopcd_t3 at 21 % at 19:25 UTC).
* **GLM-5.4-style arm added (author's instruction of 2026-12-05 12:56 UTC: "I also want to implement glm 5.4's looping
  mechanism").** Design in §1, command in §3. Implementation: `--loop-mode residual_refine` in the vendored PyTorch trainer
  (commit 3778ba7, recorded in `third_party/loopedqwen_next/UPSTREAM.md`): `LoopNextConfig.mode`, one zero-initialised
  fp32 `residual_gates.<slot>` vector per extra-pass slot, the write-back s_p = s_{p−1} + g_p ⊙ (F(s_{p−1}) − s_{p−1}) in
  fp32 after the core layers of every extra pass (slot clamped exactly as the plugin clamps it), the gates in the
  state-gate parameter group and in the `alesha_v3` export, `mode` in the sidecar, config inference from a checkpoint's
  keys, residual-mode gate diagnostics (`mean_abs_rgate`, `max_abs_rgate`, `mean_rgate`), and refusal of `--anchor-dropout
  > 0`, `--control-t1` and mixer layers in that mode; the launcher `scripts/study/train_glm_arm.sh` and the parity case
  `ADAPTER=glm_t2` of `scripts/study/parity.sh` (commit 1542cc9); `scripts/make_results.py` reports the arm in a section of
  its own beside stock and the 2x arm, with the sidecar's mode, the plugin's `mode=residual_refine` load lines, the gate
  magnitudes per evaluated step and the arm's parity probe. Checks before any GPU time (`tests/test_residual_refine_cpu.py`,
  passed 2026-12-05 13:50 UTC under both interpreters): config validation and round trip through the sidecar,
  `residual_gates.*` passing through the v3 key layout verbatim, config inference from the keys, the plugin's slot clamping
  equal to the trainer's pass index (`_clamp_slot(1, 2, 0) = 0`), and the trainer's write-back equal to the plugin's
  formula on random tensors. The arm's GPU smoke (two steps, eval every step: the step-0 identity `nll_t2 = nll_t3 =
  nll_base_t1`, the sidecar, the `residual_gates.*` tensors and a two-item GPQA serving check with `mode=residual_refine`
  in the load line), its training, parity probe and sweeps are chained behind the first GPU to free up; their times and
  outcomes are appended here as they happen. The author confirmed the design as implemented and ordered the training at
  ≈ 14:30 UTC ("Stand as implemented start the training"); at that time every GPU was occupied by a running benchmark
  job, so the chain was queued behind the first of GPU 0 (the stock AutomationBench run) or GPU 6 (the T=3
  reference-suite sweep) to finish. At ≈ 14:40 UTC the author ordered GPU 7 freed for it instead ("Gpu7 now"): the
  superseded placeholder-key T=3 AutomationBench run there was stopped (see the AutomationBench bullet) and the chain
  started on GPU 7 at 14:43:05 UTC, smoke trainer launched 14:43:07 UTC; the smoke's checks, the training launch, the
  parity probe and the sweeps are recorded below as they complete. The arm's AutomationBench is queued on GPU 6 behind
  the T=3 reference-suite sweep and starts only after the trained checkpoint is secured (a `GLM_T2_READY` marker written
  after training); the T=3 LoopCD arm's AutomationBench is queued on GPU 0 behind the stock run.
  **Smoke outcome and training launch (GPU 7).** The two-step trainer smoke ran 14:43:07–14:50:08 UTC. At step 0 the
  evaluation gave `nll_base_t1 = nll_t2 = nll_t3 = 0.16613` and `loop_gain_t2 = loop_gain_t3 = 0`: the zero-initialised
  damp gates and the zero LoRA B matrices reproduce the stock model exactly at every depth, as the design requires (no
  `nll_anchor_only_t2` / `state_gain_t2` rows, since the mode has no entry mechanism). The exported sidecar carried
  `mode = residual_refine`, no mixer layers, `T_max = 2`, `loop_cd_omega = 0`; the export held 691 tensors: seven
  `residual_gates.<slot>` vectors (fp32, shape 8192; |g₀| mean 1.6 × 10⁻⁴ after the two steps), 202 `lora_b` tensors
  (mean rms 10⁻⁶ at step 2) and no `workspace_entry.*` or `.mixer.` keys. The serving plugin loaded the smoke checkpoint
  with `mode=residual_refine` in its load line and answered 2/2 GPQA items (mean 876 tokens, none truncated):
  `SMOKE PASSED` at 14:51:03 UTC (`/dev/shm/logs/adapter_study/trainer_smoke_glm_t2.log`, `serve_smoke_glm_t2.log`). The
  full training (240 steps; the command, main HEAD f724978, trainer blob dab7074 and model blob 86950f7 are recorded in
  `/dev/shm/runs/adapter_study/glm_t2/launch_command.txt`) started on GPU 7 at 14:51:05 UTC at ≈ 940 training tokens/s;
  the budget guard (`loop_gain_t2 ≥ 0.001` at step 60) and the evaluation rows every 40 steps are reported with the
  arm's results.
  **Budget guard (read 15:30 UTC).** The guard did not fire: against `nll_base_t1 = 0.16613`, step 40 gave `nll_t2 =
  0.16242` (`loop_gain_t2 = 0.00371`) and step 60 `nll_t2 = 0.16157` (`loop_gain_t2 = 0.00456` ≥ 0.001; mean |damp
  gate| 0.0129, mean `lora_b` rms 2.7 × 10⁻⁴, ≈ 995 training tokens/s), so training continues to step 240.
  **Training complete, parity passed, sweeps launched (17:20–17:30 UTC).** Training ended at step 240 at 17:20 UTC (2
  h 29 min, ≈ 33 s/step, 930–1,010 training tokens/s; final-step loss 0.14881, CE 0.14787, KL 0.00508; three passes
  over the supervised rows). `ckpt_best` is the final step: on the validation set `nll_base_t1 = 0.16613`, `nll_t2 =
  0.16032` (loop gain 0.00582) and `nll_t3 = 0.15991` (0.00623 at an extra pass the adapter was not trained for; the
  arm is served at T=2 only). Sidecar `ckpt_best_alesha_v3.json`: 691 tensors, 13,378,176 parameters, sha256
  1237392b…9aa5ce, `mode=residual_refine`, core 12–28, entry rank 128, no mixer layers, LoRA rank 16 / alpha 32, coda
  LoRA rank 16 on 8 layers, gate LoRA rank 16. For comparison, the Phase A adapters (gated workspace, 26,133,120
  parameters) reached loop gains of 0.00824 (T=2, best step 240) and 0.00806 (T=3, best step 160) on the same
  validation set. The chain secured the adapter under `results/adapters_study/glm_t2/` (gitignored) and wrote
  `GLM_T2_READY` at 17:22:06 UTC; the arm's AutomationBench started on GPU 6 at 17:22:26 UTC (port 8012, real in-world
  key, `sweep_glm_t2_ab.log`). Parity probe (GPU 7, 17:22–17:30 UTC, exit 0;
  `/dev/shm/bench/parity/summary_glm_t2.json`): over 62,780 tokens of 48 held-out items the trainer's live forward at
  T=2 gives NLL 0.16032 (anchor forward identical) and the vLLM plugin 0.15969, a difference of 0.00063 against
  0.00065 for the stock model on the same items (per-item mean |Δ| 0.00305, max 0.01988; stock 0.00284 / 0.01729), so
  the adapter is served as trained; the causality checks were deterministic with unchanged prefixes at T=1/2/3 and the
  kernel unit tests passed as before. The GPQA, HealthBench and reference-suite sweep started on GPU 7 at 17:30:27 UTC
  (port 8011, `sweep_glm_t2_gpqa_hb_ref.log`; ≈ 5 h expected). Grading (pinned grader llmgrade + hbgrade under the
  shared lock, then the second grader) follows when the sweep ends and is recorded below.
  **HealthBench generated and graded; reference suites running (19:11–19:17 UTC).** The arm's HealthBench generation
  ended at 19:11:54 UTC (525 responses, mean 4,617 new tokens, 12 length-truncated) and its reference suites started
  on GPU 7 at 19:12:14 UTC. The pinned grader's hbgrade pass that `loopcd_arm.sh finish 2` ran at 19:14:26–19:17:41
  UTC (it grades every responses file without a summary) graded these responses: 1,135 rubric calls, 4 retried, 61.3 %
  (stock 61.3, loop_t2 61.4, loop_t3 62.3). The extraction grading and the second grader follow in `glm_arm.sh finish`
  once the sweep ends.
* **Rapid-MLX ablation (author's instruction of 2026-12-05, ≈ 14:50 UTC; design §1, harness §5).** Implemented between
  the instruction and 15:35 UTC in commits c3e62cf (this protocol's GLM smoke record), 5746c28 (`vendor(loopedqwen)`:
  the plugin's `qwen4_ablation` module and the `install_from_env()` call at the end of `register()`; `UPSTREAM.md`)
  and 0d03d73 (`study:` arm grammar, engine readback, smoke, decode profile, launchers, CPU test, results section,
  §1/§4/§5/§8 of this protocol); fast-forwarded into the main checkout and pushed at 15:36 UTC. The two scripts that
  running jobs execute (`bench/run_arm_sweep.sh`, `bench/automationbench.sh`) were replaced by atomic rename, so the
  running LoopCD sweeps and AutomationBench runs kept the copies they had open; no job was stopped. Checks before the
  launch: `tests/test_ablation_cpu.py` passed (the grammar, including the rejection of `ple=on`, budgets that are not
  a multiple of 4, LoopCD on the stock model, duplicate and unknown keys; the PLE identity wrapper on a stand-in layer
  that also mutates its input; the indexer budget check raising on a mismatch and refusing a second expectation;
  kernel attribution and Kineto-trace parsing on a synthetic trace); both bash drivers accepted the new specs and
  rejected the same invalid ones under `--dry-run`; `scripts/make_results.py` rendered the new section against the
  live benchmark directory (both arms "not run yet"); a fresh process importing the installed plugin with neither
  variable set reported `install_from_env() -> {}`. Launch: the chain (`ablation_chain.sh`, a scratchpad helper
  outside git; log `/dev/shm/logs/adapter_study/ablation_chain.log`; pid 629744) started at 15:38:14 UTC and waits for
  GPU 4's loopcd_t2 sweep (pid 590873) to end; then `ablation_arm.sh smoke` on GPU 4 (dense engine at 69,632, stock,
  PLE-off; nothing is queued if it fails -- the dense budget's top-k path, k = 17,408 blocks through the fallback
  kernel, is the untested part; a failure there means a smaller budget, labelled as such and never "dense"); on a pass
  it queues the `abl_denseqsa` gpqa,hb,ref sweep on GPU 2 behind the loopcd_t3 sweep (pid 590853, port 8013), the
  `abl_nople` AutomationBench on GPU 1 behind the loop_t2 real-key run (pid 550378, port 8014) and the `abl_denseqsa`
  AutomationBench on GPU 3 behind the loop_t3 real-key run (pid 550393, port 8015), runs the decode-profile rows on
  GPU 4 (stock, both lesions, loop_t2, loop_t3, stock + MTP draft; glm_t2 once its adapter exists), then the
  `abl_nople` gpqa,hb,ref sweep on GPU 4 (port 8012), its grading (`finish nople`: pinned grader under the grading
  lock, then the second grader) and, after the dense sweep ends, `finish denseqsa`. Outcomes (smoke verdict, times,
  any fallback) are appended here as they happen.
  **Revision and first smoke (15:46–15:50 UTC).** GPU 6 came free at 15:46 UTC when the loop_t3 reference sweep ended
  (it stays free until the GLM chain's AutomationBench queue takes it at `GLM_T2_READY`, expected ≈ 17:10 UTC), so the
  waiting chain (pid 629744, idle in its wait loop) was stopped and revision 2 (pid 638695) ran the smoke on GPU 6 at
  once (15:48:30 UTC). It failed on both switches and queued nothing: (1) the `qsa_budget=dense` engine (budget 69,632
  = 17,408 blocks) died in vLLM's warm-up with `persistent_topk supports k=512, k=1024, or k=2048, got k=17408` --
  this build's top-k kernels take 512, 1,024 or 2,048 blocks of 4 tokens, i.e. budgets 2,048 / 4,096 / 8,192, so a
  budget covering the 24,576–69,632-token contexts is impossible without new kernels; (2) the `ple=off` engine built
  with the patch in effect (plugin line `[qwen4_ablation] PLE n-gram contribution ablated` at 15:50:10 UTC) but the
  harness's worker read-back passed a Python callable to `collective_rpc`, which vLLM refuses without pickle-based
  serialisation (`Object of type <class 'function'> is not serializable`; the study never enables
  `VLLM_ALLOW_INSECURE_SERIALIZATION`). The stock engine built and generated normally (35 s). The same read-back
  defect had made the LoopCD arms' ω read-back "unavailable" in every LoopCD step log (caught, never fatal); their ω
  evidence is the plugin's adapter-load lines. The failed run's JSON is kept as
  `_smoke_ablation/ablation_smoke.failed_v2_1548utc.json` and its verdict lines in `ablation_chain.v2.log` (the rerun
  overwrites `smoke_ablation.log`). Fixes (commits 0ae273a `vendor(loopedqwen)` and 6370c66 `study:`, installed into
  main by the same atomic procedure at 16:02 UTC, pushed): the QSA arm is `abl_qsa8k` (`qsa_budget=8192`, the largest
  supported budget: dense attention for sequences up to 8,192 tokens, four times the sparse budget beyond, indexer
  kept; §1), and the read-backs are string-named methods of the plugin's worker extension (`qwen4_ablation_state`,
  `qwen4_tensor_inventory`, `loop_cd_state`), attached to every engine. The relaunched chain (revision 3, pid 645034;
  log `ablation_chain.log`; the earlier attempts' logs are `ablation_chain.v1.log` / `ablation_chain.v2.log`) started
  at 16:03:07 UTC with the GLM trainer at step 115: the smoke on GPU 6 first (8,192-budget engine at 69,632 context,
  stock, PLE-off); on a pass the `abl_qsa8k` gpqa,hb,ref sweep is queued on GPU 2 behind the loopcd_t3 sweep (port
  8013), the `abl_nople` and `abl_qsa8k` AutomationBench runs on GPUs 1 / 3 behind the loop-arm real-key runs (ports
  8014 / 8015), decode-profile rows run on GPU 6 only while the GLM trainer is alive at step ≤ 180 and `GLM_T2_READY`
  is absent, and the remaining rows, the `abl_nople` gpqa,hb,ref sweep (GPU 4, port 8012) and the grading follow after
  the loopcd_t2 sweep. Outcomes are appended here.
  **Smoke passed (16:04:53 UTC); profile rows; sweeps queued.** The revision-3 smoke on GPU 6 passed every check
  (`_smoke_ablation/ablation_smoke.json`, log `smoke_ablation.log`): the 8,192-budget engine built at 69,632 context
  in 36 s with the plugin's verification line (`QSA indexer budget 8192 tokens in effect (block_topk 2048 blocks of 4
  tokens)`) and the workers reporting ten indexers at budget 8,192; the stock engine built in 27 s; the PLE-off engine
  built in 27 s with `PLE n-gram contribution ablated` and `ple_patched: [true]` read back from the workers; the
  8,192-budget engine's first greedy token equalled stock's on all three short prompts (34–40 tokens, within the
  2,048-token budget; identical prefixes 17–20 of 48 tokens before the two greedy paths part on BF16 noise, first-
  token |Δ log p| ≤ 0.035), while on the 6,026-token prompt (beyond the 2,048 budget, within 8,192) they diverge at
  token 4, as expected when the budget changes what is attended; `ple=off` changed the output on 4/4 prompts
  (divergence within 2–12 tokens), so the layer contributes. At 16:04:53 UTC the chain queued the `abl_qsa8k`
  gpqa,hb,ref sweep on GPU 2 (port 8013, behind the loopcd_t3 sweep, log `sweep_abl_qsa8k_gpqa_hb_ref.log`), the
  `abl_nople` AutomationBench run on GPU 1 (port 8014, behind the loop_t2 real-key run, `sweep_abl_nople_ab.log`) and
  the `abl_qsa8k` AutomationBench run on GPU 3 (port 8015, behind the loop_t3 real-key run, `sweep_abl_qsa8k_ab.log`);
  the `abl_nople` gpqa,hb,ref sweep follows on GPU 4 after the loopcd_t2 sweep. Decode-profile rows
  (`bench/decode_profile.py`, the benchmark engine's settings -- max_model_len 40,960, max_num_seqs 24,
  gpu_memory_utilization 0.90 -- batch 1, 256 greedy tokens after 257- and 16,385-token prompts, median of 5 repeats;
  torch.profiler kernel-time shares over a separate 128-token run) ran on GPU 6 in two passes. The first pass
  (16:04:58–16:14:12 UTC: stock, stock − PLE, QSA 8,192, loop T=2, loop T=3, stock + MTP-1 draft, ≈ 80–100 s each)
  exposed a harness artefact in the MTP row: its first repeat read 0.83 ms per token because the first one-token call
  down the speculative path took 1.07 s (lazy initialisation) instead of 45 ms and inflated the subtracted prefill
  time; the other rows showed no such effect (repeats within 0.05 ms of their medians). `bench/decode_profile.py` now
  makes two untimed warm-up calls (1 and 8 tokens) before the timed repeats (commit 6fb040a, installed into main 16:16
  UTC), and every row was re-measured with that harness on GPU 6 (16:16:25 to 16:26:16 UTC) so that all rows share one
  harness version; the first pass's JSONs are kept under `decode_profile/_superseded/` (`*.pre_warmup_v1.json`,
  `decode_profile_stock_mtp1.warmup_artifact_1614utc.json`) and are not read by the results. Re-measured rows: stock
  6.70 / 6.78 ms per token (149.2 tok/s at 257), kernel time HC 9.6 %, MoE 19.0 %, dense GEMMs 64.1 %, QSA 2.1 %, PLE
  0.13 %; stock − PLE 6.70 / 6.76 ms per token (149.2 tok/s at 257), kernel time HC 9.4 %, MoE 19.1 %, dense GEMMs
  64.2 %, QSA 2.1 %, PLE 0.13 %; stock, QSA 8,192 6.71 / 6.88 ms per token (149.1 tok/s at 257), kernel time HC 9.2 %,
  MoE 19.0 %, dense GEMMs 64.2 %, QSA 2.3 %, PLE 0.13 %; loop T=2 9.90 / 9.98 ms per token (101.0 tok/s at 257),
  kernel time HC 8.3 %, MoE 17.1 %, dense GEMMs 64.8 %, QSA 1.9 %, PLE 0.08 %; loop T=3 12.88 / 12.99 ms per token
  (77.7 tok/s at 257), kernel time HC 8.0 %, MoE 16.6 %, dense GEMMs 65.0 %, QSA 1.8 %, PLE 0.06 %; stock + MTP-1
  draft 4.83 / 5.13 ms per token (207.1 tok/s at 257) (speed only: the MTP head drafts one token per step). Reading:
  on this GPU/vLLM stack the PLE knock-out and the four-fold QSA budget leave batch-1 decode speed unchanged within
  noise (the 38.19 GiB n-gram table is not resident on the GPU -- the model's PLE tensors hold 0.04 GiB there -- and
  the QSA kernels are ≈ 2 % of kernel time), the Hyper-Connection mixing kernels are ≈ 9–10 % of kernel time and 0.65
  GiB of weights, and the time goes to the non-expert dense GEMMs (≈ 64 %) and the MoE experts (≈ 19 %); the T=2 and
  T=3 loops cost 1.48× and 1.92× stock's time per token (the 16 core layers run two and three times), and the MTP-1
  draft brings stock to 4.83 ms per token (207 tok/s). These are the GPU/vLLM numbers the §8 caveat refers to, not a
  reproduction of the post's Apple/MLX measurements. The chain now waits for GPU 4 (since 16:14:12 UTC); outcomes
  continue below.
  **GPU 4 handover: lesion rows re-measured by mistake, GLM row measured, PLE-off sweep launched (18:33–18:39 UTC).**
  GPU 4 came free at 18:33:56 UTC when the loopcd_t2 sweep ended. The chain's profile step then re-measured the two
  lesion rows (abl_nople 18:34:33–18:35:47, abl_qsa8k 18:35:54–18:37:13 UTC) instead of skipping them: its skip check
  looked for `decode_profile_<row>.json` (`nople`) while `bench/decode_profile.py` names the file after the arm tag
  (`abl_nople`); fixed in commit a7b97b5 (installed into main 18:38 UTC). The GPU-4 re-measurements agree with the
  GPU-6 pass within 0.6 % (abl_nople 6.73 / 6.80 vs 6.70 / 6.76 ms per token at 257 / 16,385 prompt tokens; abl_qsa8k
  6.75 / 6.93 vs 6.71 / 6.88). The GPU-6 pass remains the reported set, so that every stock-family and loop row comes
  from one GPU in one session; the GPU-4 files are kept under `decode_profile/_superseded/*.gpu4_rerun_1834utc.json`,
  and the GPU-6 abl_nople file, which the rerun had overwritten, was restored from the byte-identical copy that the
  16:3x results render had placed under its raw/ directory (`*.gpu6_pass2.json` copies of both lesion rows are kept as
  well). The glm_t2 row was then measured on GPU 4 (18:37:21–18:38:51 UTC; GPU 6 was running that arm's own
  AutomationBench): 9.66 / 9.77 ms per token (103.6 tok/s at 257), kernel time HC 8.6 %, MoE 17.5 %, dense GEMMs 65.7
  %, copies 2.0 % -- 1.44× stock and ≈ 2 % less time per token than the Phase A T=2 adapter (9.90; no cross-pass
  mixers, a gate vector instead), with the ≈ 0.5 % GPU-4 offset seen on the lesion rows as the cross-GPU uncertainty;
  it is the only profile row not measured on GPU 6. The `abl_nople` gpqa,hb,ref sweep started on GPU 4 at 18:38:58 UTC
  (log `sweep_abl_nople_gpqa_hb_ref.log`; ≈ 4 h expected); the `abl_qsa8k` sweep stays queued on GPU 2 behind the
  loopcd_t3 sweep.
  **PLE-off arm: the lesion is behaviourally destructive (first results, 20:00 UTC).** `abl_nople` (stock weights, the
  PLE n-gram contribution dropped at inference; the evidence line `[qwen4_ablation] PLE n-gram contribution ablated`
  verified in both of its engines' logs) ran GPQA Diamond 18:39:18–19:51:07 UTC: the summary's extracted accuracy
  (`acc_pct`, before the grader's read) is 30.8 % (61/198; chance 25 %) against stock's 85.9 % (170/198), with mean
  20,366 new tokens and 100/198 responses cut at the 32,768-token thinking cap (stock: 6,635 tokens, 20 truncated).
  Its AutomationBench run (GPU 1, since 19:12:54 UTC) stood at 54/570 groups at 19:48 UTC with reward 0.026 and pass
  rate 0.000 (stock at 54/570: 0.812 / 0.571), after ≈ 6,300 generated tokens per finished request over its first 19
  minutes against 550–650 for the stock, GLM-style and LoopCD servers (sum of the vLLM throughput log ÷ finished
  requests). Diagnostic probe, outside the protocol and not a result: one AutomationBench-like request (three tools,
  the harness's sampling: temperature 1.0, effort xhigh) sent twice to the running servers from the scratchpad script
  `probe_ab_step.py`. The PLE-off model's reasoning is coherent in both samples (264 / 331 completion tokens; it plans
  the three steps and the due date correctly) but its tool calls are syntactically corrupt: sample 0 named the
  argument `{query}` instead of `query`, sample 1 called the function `{function=search_contacts` with the argument
  `{parameter-name}` — Qwen4's tool-call syntax is `<function=NAME>` / `<parameter=NAME>`, and the chat template's
  instructions show it with the placeholders `{function-name}` / `{parameter-name}`, which the lesioned model copies
  literally. The same request to the GLM-style arm's server gave well-formed `{"query": ...}` in both samples (275 /
  472 tokens). The smoke test's decoded greedy outputs are fluent for the PLE-off engine as well, so the lesion does
  not destroy the language model: it removes exact-sequence behaviour that the n-gram table carries (closing the
  thinking, structured tokens), and an agentic task then fails at every call. Reading: the PLE table cannot be dropped
  at inference without retraining; that is the ablation's answer for this component. The arm is nonetheless scored
  through the whole protocol as designed — its HealthBench generation started 19:51:27 UTC, the reference suites
  follow, and its rows will be reported with the truncation counts beside them. Its generations are 3–10× longer than
  stock's, so its sweep and AutomationBench run take longer (AutomationBench ETA ≈ 23:45 UTC).
  **QSA-budget arm sweep started (20:30 UTC).** The queued `abl_qsa8k` gpqa,hb,ref sweep started on GPU 2 at 20:30:14
  UTC (port 8013) once the loopcd_t3 sweep released the GPU; its engine logged `[qwen4_ablation] QSA indexer budget
  8192 tokens in effect (block_topk 2048 blocks of 4 tokens) at layer 3 (VLLM_QWEN4_QSA_BUDGET=8192 verified)` at
  20:30:28 UTC. Its AutomationBench run is queued on GPU 3 behind the loop_t3 real-key run, which stood at 517/570
  groups at 20:30 UTC (the remaining groups are the long ones, 122 s per group: main pass ≈ 22:15 UTC, retry phase
  after).
* The T=2 arm's reference-suites step was started twice; only the second start generated anything. The first (09:15 UTC)
  died while vLLM's engine core initialised, with `FileNotFoundError` on the adapter checkpoint: the trainer writes its
  checkpoints with mode 0600 and the suites run as the unprivileged grader account, so no completion was produced and no
  score is affected. Both arms' checkpoints were made world-readable (`chmod a+r`) and the step was restarted at 09:46 UTC
  with the same settings; `bench/run_arm_sweep.sh` now checks the adapter's readability before the step. The failed
  attempt's logs are kept beside the sweep logs as `*_loop_t2*.failed_0916_adapter_unreadable.log`, and the appended
  `bench_ref_loop_t2.log` holds both attempts.
* AutomationBench was run twice for every arm. The first runs (2026-12-05: stock from 01:36 UTC, loop_t2 from 09:36 UTC
  and loop_t3 from 10:58 UTC) launched the harness with `OPENAI_API_KEY=dummy`, a placeholder meant only for
  the agent client's connection to the local vLLM server. The harness's in-world ChatGPT tool and its Salesforce LLM
  fallbacks read the same variable, so they called api.openai.com with the placeholder and the agent received
  `401 Incorrect API key` instead of a completion. In the stock run this touched 7 of 600 tasks (29 tool results, all
  ChatGPT-tool calls; ids 136, 140, 144, 146, 147, 242, 247): 4 of them failed, with 7 `chatgpt_*` assertions that cannot
  pass without a recorded completion, and 3 passed anyway (pass rate 49.33 % overall, 49.49 % on the other 594 tasks).
  The handicap was identical for every arm. On the author's instruction (11:39 UTC) the OpenAI key in `.env` was made
  available to the harness process and all three arms were rerun from scratch on idle GPUs: `bench/automationbench.sh`
  now gives the agent client a placeholder under `AB_MODEL_API_KEY` (`--api-key-var`) and leaves the real
  `OPENAI_API_KEY` to the in-world tools, as the upstream README assumes; every summary records `in_world_openai_calls`
  and `in_world_openai_key_errors`, and a real-key run with key errors is refused. The first runs are kept under
  `<arm>/_superseded_dummykey_401/automationbench/` with their summaries rebuilt to show the error counts; the first
  loop-arm runs were left to finish (nothing running was stopped) and are superseded whatever their outcome. Exception,
  on the author's order of ≈ 14:40 UTC ("Gpu7 now"): the superseded placeholder-key T=3 run on GPU 7 was stopped at
  14:41 UTC (199 of 570 task groups done; its processes killed by exact pid) to free the GPU for the GLM-style arm; its
  partial output (harness and server logs, no export, no summary) is kept under
  `loop_t3/_superseded_dummykey_401/automationbench/` with a `STOPPED_README.txt`. The T=2 placeholder-key run on GPU 5
  runs on. Nothing else running was stopped.
  **Real-key rerun, stock (read 16:51 UTC).** The stock real-key run (GPU 0, port 8004, 11:47:19–16:51:19 UTC, 4.63 h)
  completed: 318/600 = 53.0 % pass (mean assertion score 84.12 %); by domain finance 53, HR 56, marketing 61,
  operations 63, sales 47, support 38 of 100 each; 22 in-world OpenAI calls, 0 key errors; mean 9,079 output tokens
  and 14.9 steps per task, none at the 50-step cap. The harness finished its 570 groups (600 rollouts) at 16:25 UTC
  with 15 tasks aborted, then -- upstream behaviour, not the wrapper's -- re-ran those 15 in a second pass
  (`Processing 15 groups (15 total rollouts)` in `auto-bench_stock.log`), after which 1 task remained aborted; the
  export and the summary (`stock/automationbench/automationbench_stock.{json,summary.json}`, written by the wrapper
  when the harness exited) are the state after that pass. The T=3 LoopCD AutomationBench run took GPU 0 at 16:52:19
  UTC (port 8009). At 16:34 UTC the loop_t2 real-key run (GPU 1) was at 398/570 groups and the loop_t3 run (GPU 3) at
  279/570.
  **Placeholder-key T=2 run finished; superseded (17:03 UTC).** The placeholder-key loop_t2 run on GPU 5 (port 8002,
  09:36:39–17:03 UTC, 6.9 h) finished on its own: 304/600 = 50.67 % (mean assertion score 82.99 %), 1 aborted; 21
  agent calls to api.openai.com and 22 tool results carrying an OpenAI authentication error (8 tasks touched; the
  extra result comes from an in-world tool whose fallback reads `OPENAI_API_KEY` without an api.openai.com URL in its
  arguments). It was moved to `loop_t2/_superseded_dummykey_401/automationbench/` at 17:14 UTC and its summary rebuilt
  with the current wrapper (`--summary-only`) so that the key-error counts are recorded; `loop_t2/automationbench/`
  stays absent until the real-key run (GPU 1, `automationbench.realkey/`, 398/570 groups at 16:34 UTC) finishes and is
  moved into place. The T=2 LoopCD AutomationBench run took GPU 5 at 17:04:11 UTC (port 8010). `finish_one_arm.sh 2`,
  which had waited for this run, completed its idempotent pass at 17:12 UTC with nothing left to grade (loop_t2's
  suites were graded earlier under both graders).
  **Real-key rerun, T=2 (read 19:11 UTC).** The loop_t2 real-key run (GPU 1, port 8005, 11:46:36–19:11:18 UTC, 6.93 h)
  completed: 307/600 = 51.17 % pass (mean assertion score 84.60 %); by domain finance 57, HR 59, marketing 50,
  operations 63, sales 41, support 37 of 100 each (stock: 53, 56, 61, 63, 47, 38; 53.0 % overall); 19 in-world OpenAI
  calls, 0 key errors; mean 9,038 output tokens and 15.0 steps per task, none at the 50-step cap; the harness re-ran 3
  aborted tasks after its main pass and 2 remained aborted. `loop_t2/automationbench.realkey/` was moved to
  `loop_t2/automationbench/` at 19:11 UTC (the superseded placeholder-key run stays under
  `loop_t2/_superseded_dummykey_401/`). The `abl_nople` AutomationBench run took GPU 1 at 19:12:14 UTC (port 8014,
  `sweep_abl_nople_ab.log`). The loop_t3 real-key run (GPU 3) was at 445/570 groups at 19:07 UTC.
* Keys: `OPENROUTER_API_KEY` is read only by `scripts/openrouter_env.sh` and handed to processes on stdin; `HF_TOKEN`
  only by `scripts/hf_env.sh`; `OPENAI_API_KEY` only by `scripts/openai_env.sh`, into the AutomationBench harness process
  for its in-world tools (the model under test receives a placeholder; no grader uses it). None enters the grader sandbox
  environment (`scripts/as_grader.sh` starts from `env -i`), argv or any log. The agent's own shell inherited the `.env`
  variables from the session process that launched it, so processes started from that shell carried them in their
  environment; nothing read or printed them outside the wrappers above.
* **Discarded first segment (Kimi K3.1 Pro).** The study first ran with `moonshotai/kimi-k3.1-pro` (provider Moonshot
  AI, `reasoning_effort: max`) as SFT teacher, RL judge and grader, from 2026-12-05 00:29 UTC to 02:36 UTC (first to
  last API call). On the author's instruction that model was replaced everywhere by Qwen3.8-Max before any adapter was
  trained and before any benchmark row was graded (smoke tests excepted). The Kimi teacher output (803 rows: 602
  thinking, 201 direct; 2,419 API calls, $35.52) was deleted on the author's instruction at 03:40 UTC after those counts
  were recorded; the OpenRouter account's usage history is the remaining cost record.
* **Second segment (Qwen3.8-Max teacher, stopped).** A Qwen3.8-Max distillation teacher ran from 03:12 UTC until it
  was stopped at 04:29:34 UTC when the author chose self-distillation (1,534 rows, 5,065 API calls, $71.01). Its
  output stays at `/dev/shm/data/teacher_traces` for cost provenance only; no row of it enters the SFT data. The RL
  judge smokes of that segment (205 / 205 verdicts agreeing with execution per arm, a 160-prompt rollout at 790 / 800)
  are superseded by the removal of the RL stage.
* OpenRouter spend to date ≈ $162 of the ≈ $1,000 approved: the sum of every ledgered teacher, grader, smoke and probe
  call, the deleted Kimi teacher segment ($35.52, recorded before deletion), the misdirected re-grade ($1.94) and the
  second grader so far ($29.25 HealthBench, $1.50 stock extraction). The account's weekly usage counter read $294 before
  the second grader; the difference is not attributable from inside this study. The loop arms' extraction grading
  (≈ $0.40 pinned, ≈ $3 second grader) is the only further spend.

* **Code pushed in full (author's instruction of 2026-12-05 ≈ 21:15 UTC, "Push the code for everything").** Every
  tracked file was already on `origin/main` (6b607ea). The session's scratchpad helper scripts — GPU chains, waiters,
  smokes and grader/server probes, until then described here as scratchpad-only — were committed verbatim under
  `scripts/study/session_helpers/` with a README (commit 14b9cbc; 41 scripts; keys never appear in them, every grader
  probe reads its key from stdin). Scratchpad scripts that only edited documents or code were not committed (their
  effect is the committed diff), nor were copies identical to tracked launchers or earlier drafts of tracked files. A
  file-mode drift in the main checkout (`scripts/make_results.py` installed as 755 against the index's 644) was
  corrected before the push.
* **Real-key rerun, T=3 (read 22:07 UTC).** The loop_t3 real-key run (GPU 3, port 8006, 11:46:36–22:07:17 UTC, 9.61 h)
  scored 303/600 = 50.5 % (mean task score 82.81 %; 22 in-world OpenAI calls, 0 key errors, 1 task still aborted after
  the retry pass, mean 8,934 output tokens and 15.07 steps per task). `loop_t3/automationbench.realkey/` was moved to
  `loop_t3/automationbench/` at 22:09 UTC (no process held it open; the placeholder-key run stays under
  `loop_t3/_superseded_dummykey_401/`). The three main arms' AutomationBench rows are complete and all from real-key
  runs: stock 318/600 = 53.0 % (84.12 %), T=2 307/600 = 51.2 % (84.60 %), T=3 303/600 = 50.5 % (82.81 %). The
  abl_qsa8k AutomationBench run queued behind it started on GPU 3 (port 8015) at 22:08:14 UTC; its serve log carries
  the budget evidence (`QSA indexer budget 8192 tokens in effect`, 22:08:28 UTC) and the smoke request parsed a tool
  call.
* **loopcd_t3 fully graded (21:54:19 UTC).** The second grader finished the T=3 LoopCD arm: HealthBench 59.75 %
  against the pinned grader's 60.79 %; extraction GPQA 84.34 %, MMLU-Pro-500 81.8 %, AIME 2024 96.67 %, AIME 2025
  93.33 % -- the same four figures as the pinned grader's extraction ("LOOPCD ARM FINISHED loopcd_t3 rc=0"). The
  finisher's hbgrade pass also graded the PLE-off arm's HealthBench responses with the pinned grader (summary written
  21:46:59 UTC): 11.01 % over the 525 prompts, against stock's 61.3 % -- the same collapse as its GPQA and
  AutomationBench rows.
* **FP8 serving pass (order of ≈ 21:40 UTC; design at the end of §1).** Implementation commits e72aa71 (the `base=fp8`
  arm option, evidence gates, provenance fields, `parity.sh BASE=fp8`, `scripts/study/fp8_arm.sh`,
  `tests/test_fp8_cpu.py`), 4d2b44d (the parity probe records the served checkpoint) and fd182f2 (the PLE table host-
  offloaded for both bases; the earlier rule kept it on the GPU for a checkpoint with a `quantization_config`, written
  on 2026-12-04 before any quantized checkpoint was on the instance -- no arm ran that path), all installed in the
  main checkout and pushed; the CPU tests pass. The FP8 checkpoint was verified complete against the Hub metadata (55
  files, 56.0 GiB, 0 problems) before any job. Chain (scratchpad `fp8_chain.sh`, started 22:13:47 UTC; log
  `fp8_chain.log`): on GPU 7 after the glm_t2 reference sweep, the smoke = `fp8_arm.sh parity loop_t2` (the stock and
  the looped engine on the FP8 checkpoint; nothing is queued if it fails); then a queue over free GPUs (memory < 1 GB
  and not held by a chain job), one job per GPU, in the order gpqa,hb,ref sweeps of stock, loop_t2, loop_t3, glm_t2,
  loopcd_t2, loopcd_t3, abl_nople, abl_qsa8k (each followed by its grading, which releases the GPU first), the loop_t3
  / glm_t2 parities, the decode-profile rows (stock, both lesions, loop_t2, loop_t3, glm_t2, stock with
  its MTP head), then AutomationBench for the eight arms (ports 8016–8023; abl_nople last, its BF16 result being ≈ 0).
  No running job is stopped for it; expected grader spend ≈ $20–30 per arm.
* **glm_t2 reference suites and grading (22:40–22:42 UTC).** The GLM-style arm's gpqa,hb,ref sweep on GPU 7 finished
  at 22:40:02 UTC (reference suites: HumanEval+ direct 77.44 %, MBPP+ direct 76.98 %, HumanEval+ think 78.66 %, MBPP+
  think 82.01 %, HumanEvalFix 95.73 %, MMLU-Pro-500 82.4 % regex, LiveCodeBench 66.86 % with 37 of 175 cut at the cap,
  AIME 2024 93.33 % (2 cut), AIME 2025 93.33 % (1 cut)); the GPU-7 chain ended ("GLM CHAIN DONE"). Its finisher graded
  under the lock: pinned grader GPQA 81.82 % LLM-read (regex 84.34 %; 193/198 agree, the 5 disagreements all regex-
  correct / LLM-incorrect, 17 completions without a final section, 1 read as no answer), MMLU-Pro-500 81.8 % (regex
  82.4 %; 497/500), AIME 2024 93.33 % and AIME 2025 93.33 % (30/30 each), HealthBench 61.3 %; second grader
  HealthBench 60.57 % and the same four extraction figures as the pinned grader; "GLM ARM FINISHED glm_t2 rc=0" at
  22:42:11 UTC. Its AutomationBench run continues on GPU 6 (port 8012). The LLM-read GPQA figure below the regex
  figure is the pattern of every arm (stock 82.32 vs 85.86, 191/198; 2x 84.34 vs 85.86; 3x 85.35 vs 88.38; LoopCD 2x
  83.84 vs 85.86; LoopCD 3x 84.34 vs 84.34): the reader takes only a final answer, the regex also matches a letter
  named elsewhere.
* **FP8 smoke passed (22:41:08–22:42:39 UTC, GPU 7).** `fp8_arm.sh parity loop_t2`: the stock engine and the looped
  engine both built from the FP8 checkpoint with the PLE table host-offloaded (vLLM resolved `quantization=fp8`;
  `check_base` passed in both processes; the plugin loaded the T=2 adapter on the FP8 weights). Token-weighted NLL
  over the trainer's 48 held-out rows (62,780 tokens): stock 0.16859 on FP8 against 0.16544 on BF16 (trainer 0.16613),
  the T=2 adapter 0.16064 on FP8 against 0.15747 on BF16 (trainer 0.15789) -- FP8 serving costs ≈ 0.0032 nats/token on
  both, the adapter's gain over stock is 0.00795 on FP8 against 0.00797 on BF16 (the train/serve mismatch leaves the
  loop gain intact on this probe), largest per-item deviation from the trainer 0.025 (stock) / 0.019 (adapter) against
  0.017 / 0.008 on BF16. Summary `summary_loop_t2_fp8.json`; the chain then started the queue: `stock_fp8` gpqa,hb,ref
  sweep on GPU 7 (port 8016) at 22:42:39 UTC.
* **loopcd_t2 AutomationBench (GPU
  5, port 8010; finished 00:33:36 UTC 2026-12-06).** 309 / 600 tasks = 51.5 % (average partial score 84.23 %; by
  domain, of 100 each: finance 60, hr 54, marketing 51, operations 59, sales 46, support 39); 0 aborted, 0 with
  errors, 0 empty, 0 at the 50-step cap; mean 15.11 steps and 8,905 output tokens per task, 17,500 tool calls; 20
  in-world ChatGPT / Salesforce-LLM tool calls on the real OpenAI key, 0 key errors; 7.07 h. Against the main arms on
  the same 600 tasks: stock 318 (53.0 %), 2x 307 (51.17 %), 3x 303 (50.5 %) -- the LoopCD 2x arm sits inside the main
  arms' spread. Summary `automationbench_loopcd_t2.summary.json`; the remaining AutomationBench runs (loopcd_t3 on GPU
  0, glm_t2 on GPU 6, abl_nople on GPU 1, abl_qsa8k on GPU 3) continue.
* **glm_t2 AutomationBench (GLM-style 2x arm; GPU 6, port 8012; summary written 01:00:34 UTC 2026-12-06).** 305 / 600
  tasks = 50.83 % (average partial score 83.3 %; by domain, of 100 each: finance 57, hr 55, marketing 54, operations
  60, sales 39, support 40); 2 aborted, 0 with errors, 0 empty, 0 at the 50-step cap; mean 14.83 steps and 9,831
  output tokens per task, 17,571 tool calls; 18 in-world ChatGPT / Salesforce-LLM tool calls on the real OpenAI key, 0
  key errors; 6.87 h. Against the main arms on the same 600 tasks: stock 318 (53.0 %), 2x 307 (51.17 %), 3x 303 (50.5
  %) -- inside the main arms' spread. Summary `automationbench_glm_t2.summary.json`.
* **stock_fp8 reference sweep done (GPU 7, port 8016; started 2026-12-05 22:42:39 UTC, GPQA done 2026-12-05 23:06:33,
  HealthBench generation 2026-12-05 23:44:49, reference suites 2026-12-06 01:33:53 UTC).** The stock arm served from
  the FP8 checkpoint under this study's protocol; FP8 / BF16 counts: HumanEval+ direct 131 / 129 of 164; MBPP+ direct
  294 / 294 of 378 (3 / 3 cut at the cap); HumanEval+ think 133 / 129 of 164; MBPP+ think 308 / 310 of 378 (1 / 2 cut
  at the cap); HumanEvalFix 162 / 159 of 164; MMLU-Pro-500 (regex) 418 / 408 of 500 (6 / 9 cut at the cap);
  LiveCodeBench v6 120 / 119 of 175 (31 / 32 cut at the cap); AIME 2024 28 / 28 of 30 (2 / 2 cut at the cap); AIME
  2025 29 / 29 of 30 (1 / 1 cut at the cap); GPQA Diamond regex 85.35 / 85.86 % (18 / 20 cut). Over the nine reference
  suites 1623 / 1605 correct answers of 1983. Pinned-grader extraction (llmgrade finished 2026-12-06 01:34:23 UTC; 732
  calls, $0.20): GPQA 82.83 / 82.32 % (164 / 163 of 198; agreement with the regex 193 / 191); MMLU-Pro-500 83.0 / 81.2
  % (415 / 406 of 500; agreement with the regex 497 / 498); AIME 2024 93.33 / 93.33 % (28 / 28 of 30; agreement with
  the regex 30 / 30); AIME 2025 96.67 / 96.67 % (29 / 29 of 30; agreement with the regex 30 / 30). HealthBench: 525
  responses generated, graded once the running HealthBench generations end (the finisher waits under the grading
  lock), then the second grader. The chain released GPU {gpu} for its next job at the sweep's end.
* **loopcd_t3 AutomationBench (3x + LoopCD arm, omega 0.15, ref first; GPU 0, port 8009; summary written 03:08:48 UTC
  2026-12-06).** 294 / 600 tasks = 49.0 % (average partial score 83.25 %; by domain, of 100 each: finance 50, hr 57,
  marketing 53, operations 56, sales 40, support 38); 1 aborted, 0 with errors, 0 empty, 0 at the 50-step cap; mean
  15.14 steps and 8,999 output tokens per task, 17,601 tool calls; 10 in-world ChatGPT / Salesforce-LLM tool calls on
  the real OpenAI key, 0 key errors; 9.57 h. Against the main arms on the same 600 tasks: stock 318 (53.0 %), 2x 307
  (51.17 %), 3x 303 (50.5 %) -- below the main arms' spread. Summary `automationbench_loopcd_t3.summary.json`.

* **Terminal-Bench 4.1 on Modal (author's order of 2026-12-06 ≈ 18:00 UTC, verbatim: "i set up modal here are the
  instructions, i want the run the necessary benchmarks now:", followed by the `modal token set` command for the
  profile `siper-matthew` and `modal profile activate siper-matthew`).** The two commands wrote the token to
  `~/.modal.toml` (outside the repository, never copied into it; the earlier check of `.env`, on the author's question
  "Is there a modal token in .env", had found none). Harbor (`harbor[modal]`) was installed and the chain checked:
  Harbor's oracle agent solved `vllm-deepseek-streaming` in a Modal sandbox (reward 1.0, 2.7 min); a Terminus 2 trial
  against the stock FP8 server (GPU 0, port 8101, tunnel checked with the key and checked to reject an unauthenticated
  request) reached the model with reasoning on every turn (52 steps, 1.7 M prompt tokens re-prefilled over the turns,
  25 k completion tokens by 18:20 UTC, still running); a one-task smoke of the launcher for loop_t2 (GPU 1, port 8102)
  exercised the whole chain. Wave 1a started 18:14-18:16 UTC from the main checkout
  (`scripts/study/terminal_bench_wave.sh`, 3 attempts per task, concurrency 10, retries 2): loop_t3 on GPU 2 (port
  8103), loopcd_t2 GPU 3 (8104), loopcd_t3 GPU 4 (8105), loop_t2_fp8 GPU 5 (8106), loop_t3_fp8 GPU 6 (8107),
  loopcd_t2_fp8 GPU 7 (8108). The two smoke trials were stopped at 18:37 UTC (57 and 67 agent steps, 2.0 M and 2.4 M
  prompt tokens; neither had ended -- every task's agent timeout is 28,800 s) because they had served their purpose
  and held two GPUs; wave 1b started at 18:38 UTC: loop_t2 on GPU 1 (8102), stock_fp8 on GPU 0 (8101); loopcd_t3_fp8
  and the BF16 stock follow as GPUs free (wave 2). Outputs: `/dev/shm/bench/adapter_study/<arm>/terminal_bench/`
  (`terminal_bench_<arm>.summary.json`, `jobs/<arm>/` with every trial's result and trajectory, the harbor and serve
  logs); logs `/dev/shm/logs/adapter_study/terminal_bench_<arm>.log`. The sandboxes receive only the throwaway server
  key. Risk recorded: a Cloudflare quick tunnel's URL changes if cloudflared restarts, and a running job would then
  fail its remaining trials (counted as errors; the summary guard refuses such a job, so no partial run is published).
  The results of each arm are recorded here as the summaries are written.

* **Terminal-Bench 4.1, first attempt stopped by Modal's spend limit (2026-12-06 18:51 UTC).** With the eight arms' 80
  trial sandboxes running, the Modal workspace reached its billing-cycle spend limit: the first
  `ResourceExhaustedError` ("Workspace ... has exceeded its spend limit") is timed 18:50:59 UTC and the first
  `ImageBuildError` ("Container terminated due to reaching billing cycle spend limit") 18:51:26 UTC; every running
  sandbox was terminated by Modal, so the trials in flight (up to 77 agent steps) ended as errors, and every later
  trial failed at environment setup within seconds. Harbor retried each failed trial twice (`-r 2`) and then moved on,
  so by 19:09 UTC each of the eight jobs had consumed its 198 trials with no completed trial at all (1,127
  `ImageBuildError` + 426 `ResourceExhaustedError` records over the eight jobs); no reward was produced, the summary
  guard refuses every job, and no summary exists. The job directories are kept beside the outputs as
  `jobs_spendlimit_1851/` for the record (never a result). The re-run of every arm waits for the workspace's spend
  limit to be raised by the author (a setting of the Modal account, outside this instance); the first 35 minutes of
  the eight jobs are the only Modal usage of this study so far.

* **Terminal-Bench 4.1 relaunched (2026-12-06 19:50 UTC) after the author raised the workspace's spend limit ("Limit
  raised, relaunch", 19:44 UTC).** The eight failed jobs were still holding their GPUs with one to three trials each
  stuck in environment setup, so at 19:45 UTC the two wave scripts and the eight launchers were stopped by their
  process ids (the launchers' traps stopped their Harbor jobs, tunnels and servers; every GPU read 0 MiB at 19:45:30);
  the first attempt's job directories, Harbor, serve and tunnel logs and run records were moved to
  `<arm>/terminal_bench/jobs_spendlimit_1851/` and the launcher logs renamed
  `terminal_bench_<arm>.spendlimit_1851.log`. A one-task check against the raised limit at 19:48:32 UTC (Harbor's
  oracle agent on `vllm-deepseek-streaming` in a Modal sandbox, job `oracle_smoke3`) returned reward 1.0 in 51 s. The
  eight arms were then relaunched as one wave from the main checkout at 19:49:54 UTC with the unchanged command
  (`scripts/study/terminal_bench_wave.sh`, 3 attempts per task, concurrency 10, retries 2; loop_t3 GPU 2 / 8103,
  loopcd_t2 GPU 3 / 8104, loopcd_t3 GPU 4 / 8105, loop_t2_fp8 GPU 5 / 8106, loop_t3_fp8 GPU 6 / 8107, loopcd_t2_fp8
  GPU 7 / 8108, loop_t2 GPU 1 / 8102, stock_fp8 GPU 0 / 8101, started 20 s apart; log `terminal_bench_wave1.log`);
  loopcd_t3_fp8 and the BF16 stock follow as GPUs free. Nothing of the first attempt enters any result.

* **DeepSWE v1.1 ordered (2026-12-06 ≈ 20:00 UTC, verbatim "no start DeepSWE as well", reversing the "Not now" of
  19:55 UTC).** Dataset downloaded 19:58 UTC (113 task directories, the count checked); `bench/deepswe.sh`,
  `scripts/study/arm_specs.sh` and `scripts/study/modal_chain.sh` committed (44a1d14); the smoke (20:17-20:33 UTC, §5)
  graded 0 after the agent filled the window; eight per-GPU chains started 20:23:35 UTC, each waiting for its GPU's
  Terminal-Bench arm (GPU 0 `ds:stock_fp8 tb:stock`, GPU 1 `ds:loop_t2 ds:stock`, GPU 2 `ds:loop_t3 tb:loopcd_t3_fp8`,
  GPU 3 `ds:loopcd_t2 ds:loopcd_t3_fp8`, GPUs 4-7 `ds:loopcd_t3` / `ds:loop_t2_fp8` / `ds:loop_t3_fp8` /
  `ds:loopcd_t2_fp8`); `make_results.py` reads the suite as the fifth row of the comparison (d7411ad).

* **Terminal-Bench wave found broken (2026-12-06 20:30-20:45 UTC); not stopped -- the author's word is required.** The
  first finished trial (loop_t2, `vllm-deepseek-streaming`, 70 steps, 30 min) ended as `BadRequestError` ("max_tokens
  must be at least 1, got 0": its prompt filled the 65,536-token window exactly) with an invalid reward, and 20 of the
  72 trials in flight sat at 64-65.4k prompt tokens. Cause: Harbor's LiteLLM asks litellm's model registry for the
  served model's context window; `openai/<arm>` is unknown to it, so Terminus 2 falls back to a 1,000,000-token
  context and its proactive summarisation never fires; when vLLM rejects a prompt beyond the window ("exceeds model's
  maximum context length"; 4,500 rejected requests across the eight servers by 20:45) Harbor raises
  ContextLengthExceededError and Terminus 2's fallback summarisation unwinds nothing (it believes 939k tokens are
  free), the full summary fails, the short summary succeeds, the next chat call fails again and the episode ends with
  "Technical difficulties. Please continue with the task." -- 1,526 such cycles in the job logs by 20:45; a trial at
  the wall thrashes until the dataset's 28,800-s agent timeout and produces nothing valid. Terminus 2 also counts
  tokens with litellm's tiktoken-based counter, which undercounts Qwen4's tokenizer (47,124 against 51,995 on the
  first trial's chat). The author was notified at 20:47 UTC. Fix prepared in `bench/terminal_bench.sh` (committed, not
  yet run for an arm): the agent is told the served window (`--ak
  model_info={"max_input_tokens":65536,"max_output_tokens":32768}`; checked offline, Terminus 2 then reports a
  65,536-token context) and runs with context summarisation off (`--ak enable_summarize=false`): one 65,536-token
  context per trial, a trial that fills it verified as it stands (reward valid, no retry) -- the budget notion of
  mini-swe-agent on DeepSWE, independent of the arm's speed; summarisation on would run every unfinished trial to the
  8-h timeout (198 × 8 h per arm), beyond this study's compute. `bench/terminal_bench_harbor.yaml` (`harbor run -c`)
  gives the exact-fit `BadRequestError` the valid-reward policy of ContextLengthExceededError (checked offline through
  Harbor's config loader), and the summary refuses a job in which a BadRequestError carries any other message. A
  one-task smoke of the fix (`vllm-deepseek-streaming` against the running stock FP8 server, `_tb_smoke_fix`,
  20:52-21:06 UTC) behaved as designed: 59 steps in 13.2 min, the prompt reached 64,811 tokens, the next request was
  rejected and Terminus 2 raised ContextLengthExceededError at once (no summarisation cycle, no "Technical
  difficulties"); Harbor verified the sandbox (reward 0.0, reward valid) and `write_summary` reports one graded
  context-wall trial and no error (Harbor's own job stats count the exception under `n_errors` while keeping its valid
  reward in the mean; the summary's `n_errors` counts only trials without a valid reward). The relaunch awaits the
  author's word (notified again 21:08 UTC).

* **Terminal-Bench wave stopped and relaunched with the context fix (2026-12-06 21:14-21:16 UTC) on the author's word
  ("Stop & relaunch", 21:13 UTC).** The eight waiting chains, the wave script and the eight launchers were stopped by
  process id at 21:14:02 (the launchers' traps stopped their Harbor jobs, tunnels and servers; the eight Harbor
  processes still alive 20 s later received a second TERM); every GPU read 0 MiB at 21:14:27, no launcher, server or
  tunnel process remained at 21:15:00, and Modal listed no active container afterwards. Each arm's broken job, Harbor,
  serve and tunnel logs and run record moved to `<arm>/terminal_bench/jobs_ctxwall_2114/`, the launcher, wave and
  chain logs were renamed `*.ctxwall_2114.log`; nothing of that wave enters any result (72 trials had started, one had
  finished -- the invalid-reward BadRequestError above). At 21:15:30-21:15:38 UTC eight chains started from the main
  checkout (`scripts/study/modal_chain.sh`, DeepSWE first, then the fixed Terminal-Bench arm, each job once its GPU is
  free: GPU 0 `ds:stock_fp8 tb:stock_fp8 tb:stock`, GPU 1 `ds:loop_t2 ds:stock tb:loop_t2`, GPU 2 `ds:loop_t3
  tb:loop_t3 tb:loopcd_t3_fp8`, GPU 3 `ds:loopcd_t2 ds:loopcd_t3_fp8 tb:loopcd_t2`, GPU 4 `ds:loopcd_t3 tb:loopcd_t3`,
  GPU 5 `ds:loop_t2_fp8 tb:loop_t2_fp8`, GPU 6 `ds:loop_t3_fp8 tb:loop_t3_fp8`, GPU 7 `ds:loopcd_t2_fp8
  tb:loopcd_t2_fp8`; ports 8101-8108); the eight DeepSWE jobs started at 21:15:50-21:15:57 UTC, their servers were
  verified by 21:16:36 and their Pier runs launched by 21:16:47 UTC. Expected: about 1-2 h per DeepSWE arm, then about
  15 h per Terminal-Bench arm (trials end at the wall after 15-45 min), the two leftover Terminal-Bench arms on GPUs 0
  and 2 last.

* **Tunnel cancellations found (2026-12-06 22:00-22:05 UTC); keep-alive relay built and tested (22:10-22:20 UTC); the
  relaunch awaits the author's word (put to the author 22:20 UTC).** The agent logs of the first finished DeepSWE
  trials held litellm Timeout retries carrying Cloudflare 524 pages ("A timeout occurred"); cloudflared's logs showed
  it cancelling 116-157 requests per server in the wave's first 50 minutes -- 16% of the stock FP8 server's requests
  and 25-39% of the looped arms' (§5, transport). A cancelled generation is lost GPU time and a retried step, and a
  step whose generation lasts over 100 s can only succeed by a shorter sample, which penalises the slower arms: the
  wave of 21:15 UTC does not compare the arms on equal terms. The relay (`scripts/study/keepalive_relay.py`) was
  written into both launchers (between tunnel and server, on the port 1,000 above the server's, its counters in the
  summary) and tested against the running stock FP8 server: through a quick tunnel to the relay a 316-s chat
  completion arrived whole. Until the author decides, the wave keeps running on the old transport; if relaunched,
  nothing of it enters any result (archive `<arm>/deepswe/jobs_tunnel524_<HHMM>/`) and its first finished trials (all
  at the window, reward 0) are discarded with it.

* **Checkpoint bucket on the Hub (2026-12-06 ≈ 22:26-22:28 UTC; author's order "put all of the model checkpoints used
  under one bucket in huggingface").** `scripts/study/upload_checkpoints.py` uploaded the three training runs'
  directories (`/dev/shm/runs/adapter_study/{loop_t2,loop_t3,glm_t2}`: every evaluated step's
  `ckpt_<step>.safetensors` and `ckpt_<step>_alesha_v3.safetensors` with its `.json` sidecar, `ckpt_best*`,
  `metrics.jsonl`, `launch_command.txt` and the run's JSON files) to `checkpoints/<run>/` of the private repository
  `Msip/Looped-Qwen4-35B-A3B`: 114 files, 4.41 GiB, each file's size and SHA-256 in `checkpoints/MANIFEST.md` beside
  the table of the file each arm loaded (loop_t2 step 240, sha256 `d7d6c265…`, 26,133,120 parameters, mode
  gated_workspace, T_max 2; loop_t3 step 160, `58752df9…`, 26,133,120, gated_workspace, T_max 3; glm_t2 step 240,
  `1237392b…`, 13,378,176, residual_refine, T_max 2 -- the sidecars' SHA-256 of the tensors, matching the files; the
  stock arms and the serving ablations load no adapter) and the validation table of those steps. Hub commits
  `77a30786` (loop_t2, 38 files), `e95b1b0a` (loop_t3, 38), `593588cf` (glm_t2, 38), `77f1c590` (the manifest); 115
  files under `checkpoints/` afterwards. The script refuses any text file matching the key patterns, reads the token
  through `scripts/hf_env.sh` and prints no key; the publish stage (`scripts/study/publish_hf.sh`) still adds the
  card, the two served adapters at the top level and `results/`.

* **Graphs: the stock bar and the two agentic suites removed (author's order of 2026-12-06 ≈ 22:40 UTC, verbatim
  "remove the stock plot from the graphs just compare to Qwen's published figure" remove terminal and deepSWE").**
  `results/chart.png`, `results/launch/headline_table.{svg,png,md}` and the summary cards draw the four adapter arms
  of each serving precision against Qwen's published figure alone -- no bar and no column for the stock model measured
  here, whose figures and differences to Qwen's figure (the protocol gap) stand in their notes -- on GPQA, HealthBench
  Professional and AutomationBench; Terminal-Bench 4.1 and DeepSWE v1.1 are drawn in no chart (the full-protocol
  charts drop their groups) and left out of the launch copy. The tables of RESULTS.md (the headline comparison with
  its stock column and its two agentic rows, the full-protocol table) and this protocol keep every figure;
  `chart_strict.png` and the full-protocol charts keep the stock as their reference, Qwen publishing no figure for
  those suites. Code: `make_results.py` `CHART_OMIT_SUITES`, `chart_rows`, `stock_note`, `official_groups`,
  `official_markdown(launch=True)`, `hero_series(stock=False)`; `launch_kit.py` (`launch_pending`). The order says
  nothing about the running jobs: both suites keep running (stopping them needs the author's word).

* **Tables: the two agentic suites withheld for now (author's order of 2026-12-06 ≈ 23:00 UTC, verbatim "remove all of
  this shit for now:" followed by the Terminal-Bench 4.1 and DeepSWE v1.1 rows of the headline table, every cell
  pending).** `make_results.py` `WITHHELD_SUITES` (the two suites) makes `load_summaries` drop their summaries and
  `CHART_BENCHMARKS` the list without them (`ALL_CHART_BENCHMARKS` keeps the full one): RESULTS.md loses their rows in
  the headline comparison and in every other table (the full-protocol table is 12 benchmarks again; the length table;
  the LoopCD, GLM-style, ablation and FP8 sections) and their two breakdown sections, nothing of theirs is copied to
  `results/raw/`, the charts and the launch kit were already without them, and the Hub card, which copies the headline
  section, follows. The not-run record lists their published figures with the note that their runs are in progress and
  the rows withheld. Nothing is deleted: the bench directory keeps every file, the runs continue untouched (both
  suites were still running at this revision), §5 keeps their paragraphs, and the rows return by emptying the tuple on
  the author's word.

* **Both agentic suites stopped (2026-12-06 23:23-23:25 UTC) on the author's order, verbatim "Stop both suites" (the
  answer to the question put with the previous record) and then "stop all of the modal runs".** Running at the order:
  the eight per-GPU chains (`scripts/study/modal_chain.sh`, each at its first job), the eight `bench/deepswe.sh`
  launchers of the DeepSWE wave of 21:15 UTC (stock FP8, loop T=2, loop T=3, LoopCD T=2, LoopCD T=3, loop T=2 FP8,
  loop T=3 FP8, LoopCD T=2 FP8 on GPUs 0-7), their eight vLLM servers, eight Cloudflare quick tunnels (the old
  transport, no relay) and eight `pier run` processes about two hours old; no Terminal-Bench job of the wave had
  started. Stop sequence, by exact PID: TERM to the eight chains (no trap, so each ended at once and no next job could
  start), then TERM to the eight launchers, whose traps stopped the pier process trees, the tunnels and the servers
  (`bench/serve_arm.sh stop`); every process was gone by 23:23:57 UTC and all eight GPUs read 0 MiB with no compute
  process. On Modal, `modal container list` still showed one pier container and `modal app list` the deployed
  `__pier__` and `__harbor__` apps; `modal container stop --yes` and `modal app stop --yes` (the CLI refuses without
  `--yes` when no terminal is attached) stopped them at 23:25 UTC, after which no container was listed and both apps
  read stopped. State of the data: DeepSWE was 2 h 7 min into its single attempt with trial directories (each with a
  `result.json`) stock FP8 30, loop T=2 18, loop T=3 15, LoopCD T=2 17, LoopCD T=3 14, loop T=2 FP8 17, loop T=3 FP8
  16, LoopCD T=2 FP8 16 of 113 (the stock FP8 progress bar read 30/113 at the stop); the stock BF16 and LoopCD T=3 FP8
  DeepSWE jobs, second in their chains, and every Terminal-Bench job of the wave never started; no summary of either
  suite was written (the run records carry only `started_utc`), so neither suite has a figure and, were
  `WITHHELD_SUITES` emptied, their cells would read `pending`. Nothing was deleted: the trial directories stay under
  `<arm>/deepswe/jobs/<arm>/`, the earlier Terminal-Bench waves stay archived (`jobs_spendlimit_1851`,
  `jobs_ctxwall_2114`), and the relaunch through the keep-alive relay, prepared and put to the author at 22:20 UTC,
  was never run. The generator's not-run record, the headline notes' withheld sentence and the handoff's §5.5 say the
  runs were stopped unfinished instead of in progress. Since 23:23 UTC nothing runs on the GPUs.

* **The moral of the post: results are mixed (author's direction of 2026-12-07, verbatim "I think the moral of the
  post should be results are mixed").** The launch copy had led with the adapters' figures and left the reading to the
  reader; since this direction every launch artefact and the headline section of RESULTS.md (which the Hub card
  copies) carry one reading computed from the two published tables by `make_results.py` `mixed_reading` /
  `mixed_sentence`: every adapter cell's difference to the stock model measured here -- in the comparison the
  adapter's own effect (its cell minus the stock's, so the protocol gap cancels), in the strict table the difference
  to the stock FP8 release -- counted as above, below or level, the range of the strict 6-suite macro's moves across
  the eight adapter columns, the largest single moves, and the arms, if any, above or below the stock on every row; a
  pending cell is counted and left out. At this revision (3 benchmarks of the comparison x 8 adapter arms + 6 strict
  suites x 8 arms = 72 cells, none pending): 29 above, 31 below, 12 level; the macro moves between -1.3 and +1.6
  points; the largest single moves are +10.0 and -6.7 points; no arm is above the stock on every row and none is below
  it on every row -- so the sentence ends that running the core layers two or three times per token with these
  adapters neither clearly helps nor clearly hurts the scores measured here. Where it stands: the launch copy's header
  (the direction quoted), the first tweet (the upshot before the repository link, in the short form) and a closing
  tweet (the full reading), the model-card blurb (after its strict-macro sentence), both summary cards' subtitles (the
  short form first), the launch table image's subtitle and `headline_table.md` (the reading after the strict notes),
  and RESULTS.md after the strict table's notes. The figures themselves are untouched; the reading is re-computed at
  every render, so a restored or re-scored cell changes it. On the author's further direction of 2026-12-07 (verbatim
  "give me the launch post needs to have short succinct content and NOT sound like ai slop") the copy was rewritten
  short and plain: six tweets of about 130-280 characters (what the adapters are; the three model-card benchmarks
  against Qwen's figures with the stock quoted, so the reader sees the protocol gap; the strict six-suite average in
  both serving precisions; the largest move each way and the worth of one problem; the tally of cells above, below and
  level with the stock, "no arm wins everywhere"; the repository link) and a four-sentence blurb, every number still
  computed; the longer wording survives only in the summary cards' subtitles and the RESULTS.md reading.

* **The post reframed as an ablation write-up (author's direction of 2026-12-08, verbatim "i want to reframe this as:
  It's not entirely clear that looping bolted on top of an existing model (versus training with loops from scratch) is
  clearly additive. Here are some ablations around looping qwen4-35B-3A in which we ablated the following: 1)
  fp8/bf16, 2) 2x loop, 3) 3x loop, 4) with/without LoopCD. GLM-style mHC clearly needs training for it to be additive
  to learning. All checkpoints to looped qwen4 available via HF here -
  https://huggingface.co/Msip/Looped-Qwen4-35B-A3B").** `launch_kit.py` `copy_md` now opens with that thesis and walks
  the four axes with computed figures: 2x vs 3x in BF16 (the strict six-suite average against the BF16 stock, 76.8 at
  this revision, and the three model-card benchmarks against the stock measured here, Qwen's figures quoted as the
  setup gap); FP8 vs BF16 with the same adapters (both stocks; at this revision serving precision alone moves the
  average by up to 2.6 points and looping by up to 1.0); LoopCD on or off (at this revision it hurts in BF16 and helps
  in FP8, so no consistent direction, the words chosen from the signs); the tally of the 72 cells (29 / 31 / 12, the
  largest moves, "no arm wins everywhere", "bolted-on looping is not clearly additive here"); then the GLM-5.4-style
  arm against stock on the twelve full-protocol benchmarks (`glm_reading`, from the summaries under this study's own
  protocol, served in BF16: at this revision below stock on 7 of 12, above on 1 by at most +0.6, level on 4, mean
  -0.8) with the author's conclusion that this one needs the loop trained in from the start; then the repository link.
  The GLM-style arm is named in the post as what was built -- the GLM-5.4-style loop, plain recurrence with damp gates
  and LoRA (§1, §3) -- and not as mHC, which it does not contain (the Phase A adapters carry the hyper-connection
  workspace entry; nothing in this study is manifold-constrained); the author was told so. The blurb follows the same
  frame in four sentences. Cells are now classified above / below / level at the tables' own precision -- the
  difference rounded to 0.1 before its sign is read, in `mixed_reading` and its test alike, so a 0.04 difference is
  level -- and the counts at this revision are unchanged (29 / 31 / 12). On the author's further direction of
  2026-12-08 (verbatim "make it 3 tweets") the thread is three tweets of at most 280 characters: the thesis, the four
  axes and the setup; the strict six-suite averages of both precisions, LoopCD's direction read from the signs, the
  tally of the 72 cells, "no arm wins everywhere" and the precision swing against the loop's ("more than", "less than"
  or "as much as" chosen from the two figures); the GLM-5.4-style arm's count against stock with the author's
  conclusion, and the repository link. The model-card benchmark figures left the thread for the card and the tables.

## 8. Limitations to state with the results

One training run per adapter (no seed replication); the 48-row validation set makes `ckpt_best` a noisy choice among
seven evaluated steps, the same for both arms. HealthBench and the answer-matched suites use a non-official LLM grader
(DeepSeek V4.1 Flash 1017) rather than the benchmarks' reference graders; agreement with the programmatic scorers is
reported where one exists, and the grader's own reasoning is sampled, so verdicts are reproducible in distribution,
not bit for bit. The distillation prompt pool does not overlap the benchmarks (89 contaminated prompts were scrubbed
by the pool assembler) and no benchmark text is used in training. The LoopCD arms apply the vendored harness's ω (0.20
/ 0.15) and reference pass without any tuning on this instance's adapters, at inference time on adapters trained
without LoopCD; a tuned ω could move the result in either direction, and like every other arm each LoopCD arm is one
generation run per benchmark (no seed replication). The GLM-style arm is a reconstruction from public descriptions (no
technical report), with a pass-level gate, a frozen first pass and LoRA in place of continued training of the shared
weights; it differs from the 2x open-channel arm in both the recurrence mechanism and the trained parameter set (LoRA
trained vs frozen), so its difference to that arm is not attributable to the mechanism alone, and it too is one
training run and one generation run per benchmark. The Rapid-MLX ablation arms are inference- time lesions of the
stock model: a knocked-out PLE contribution and a four-fold QSA budget (8,192 tokens; dense only for sequences up to
that length) measure how much the trained network depends on those components, not what a network trained without them
would score, the QSA arm keeps the indexer's cost, and the Hyper-Connections are only profiled. The decode profile is
one GPU and one serving stack (vLLM with CUDA graphs) at batch size 1, so its absolute numbers are not comparable with
the post's Apple-silicon / MLX figures; the kernel-time attribution by kernel name leaves an unattributed remainder
that is reported; and each lesion arm is, like every other arm, one generation run per benchmark. The FP8 serving pass
serves adapters trained against the BF16 base on FP8 weights -- a train/serve mismatch that the parity probe
quantifies, not an adapter trained on the FP8 base -- and each FP8 arm is one generation run per benchmark. The
published headline table's strict rule is applied after the fact to outputs generated at temperature 1.0 under this
study's larger caps, so those cells are this study's protocol under a stricter scoring rule, not a separate run with a
32,768-token budget; its two LiveCodeBench subsets are fixed lists, not fresh draws, and one problem is worth 1.7
(stratified 60), 3.0 (hard 33) or 3.3 (AIME) points, which bounds what single runs can resolve. Terminal-Bench 4.1 is
run through Harbor with the Terminus 2 agent in Modal sandboxes, 3 attempts per task, under a 65,536-token window with
the agent's context summarisation off (one context per trial, a budget the published figure's run did not have);
Artificial Analysis, the source of the card's 21.2, states the three-attempt average but names neither its agent nor
its sampling for 4.1, so the published figure and this study's share the task set and the attempt protocol, not
necessarily the agent or the serving stack; each arm is one such run, one task is worth 1.5 points, and the agent's
wall-clock inside the dataset's timeouts depends on the tunnel's latency and the server's load at concurrency 10.
DeepSWE v1.1 is run through Pier with mini-swe-agent 2.4.6 at one attempt per task under a 65,536-token window with no
context summarisation; the leaderboard Datacurve publishes names neither its attempts per task nor its mini-swe-agent
version, its models are served with their full contexts, and this model is not on it, so the card's 61.8 and this
study's share the task set and the harness family, not necessarily the protocol; one task is worth 0.9 points and a
95% Wilson interval over 113 trials spans about ±9 points around 50%.

## 9. Results

Filled by `scripts/make_results.py` when the study completes (`results/RESULTS.md`).
