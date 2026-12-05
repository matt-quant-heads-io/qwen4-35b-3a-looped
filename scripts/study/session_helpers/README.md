# Session helper scripts (verbatim record)

These are the helper scripts the agent session wrote in its scratchpad while running the adapter study (2026-12-04/05) and
ran from the MAIN checkout: GPU chains that queued one stage behind another, waiters that graded an arm as soon as its sweeps
ended, smokes run before each launch, and probes of graders and servers. They are committed **verbatim, as run**, on the
author's instruction of 2026-12-05 ("Push the code for everything"): hard-coded pids, GPU indices, ports and scratchpad
paths are the values of this instance and session, and several files are successive revisions of the same chain
(`ablation_chain.sh` -> `ablation_chain2.sh` -> `ablation_chain3.sh`; `smoke_post_chains*.sh`; `watch_study*.sh`). They are a
record for the audit, not reusable launchers: the launchers are `scripts/study/*.sh` and `scripts/run_adapter_study.sh`.

API keys never appear in these files: every grader probe reads the OpenRouter key from stdin (`OpenRouterClient.key_from_stdin()`
or `sys.stdin.readline()`), the launch helpers go through the one-variable wrappers `scripts/openrouter_env.sh` /
`scripts/openai_env.sh` / `scripts/hf_env.sh`, and `relaunch_study.sh` only counts whether the key is absent from a process
environment. Scratchpad scripts that merely edited documents or code (`edit_*.py`, `patch_*.py`, `fix_guard.py`, `lock_edit.py`,
`guard_ref.py`, `handfix_llm.py`, `retarget_llm.py`) are not included: their effect is the committed diff. Five scratchpad
copies were byte-identical to tracked launchers (`build_rows_and_anchors.sh`, `finish_self_distill.sh`, `finish_training.sh`,
`launch_self_distill.sh`, `train_arm.sh`) and three were earlier drafts of tracked files (`bench_loop_arms.sh`,
`finish_bench.sh`, `tests/test_residual_refine_cpu.py`); the tracked versions are the ones that ran, so those are not duplicated here.

| file | what it did (first comment line) |
| --- | --- |
| `ab_token_probe.py` | Cross-arm prompt-token probe for the AutomationBench servers: send one canned tool-use conversation |
| `ablation_chain.sh` | Scratchpad helper (not in git). Runs the Rapid-MLX ablation (scripts/study/ablation_arm.sh) as GPUs free up, without |
| `ablation_chain2.sh` | Scratchpad helper (not in git). Revision 2 of the Rapid-MLX ablation chain (2026-12-05 ~15:50 UTC). GPU 6 came free at 15:46 UTC |
| `ablation_chain3.sh` | Scratchpad helper (not in git). Revision 3 of the Rapid-MLX ablation chain (2026-12-05 ~16:05 UTC; v2 smoke failed: top-k kernel k limit -> QSA arm redefined as abl_qs... |
| `causality_controls.py` | Two controls inside the trainer's model: |
| `causality_localize.py` | Localize the non-causal dependence seen in the trainer's live forward (parity probe, ref adapter): for one val |
| `ds_effort_probe.py` | Probe which reasoning_effort values the pinned DeepSeek endpoint accepts and how much it reasons at each. |
| `finish_stock_sweeps.sh` | Wait for the two stock-arm sweeps started under the old study paths (bench/run_arm_sweep.sh pids below) to |
| `fla_causality_unit.py` | Unit test: is fla's chunk_gated_delta_rule causal on this GPU / triton? Perturb the suffix after position j of random |
| `fp8_chain.sh` | FP8 serving pass (author's order of 2026-12-05 ~21:40 UTC): the smoke (FP8 parity of loop_t2 on GPU 7 after the glm_t2 sweep), then every FP8 job on the next free GPU: sweeps + grading of the 8 arms, parities, profile rows, AutomationBench (abl_nople last). Running copy: the scratchpad; pid in fp8_chain.pid. |
| `glm_arm_when_free.sh` | Scratchpad helper (not in git). Runs the GLM-5.4-style arm (glm_t2) on the first GPU that frees among GPU 0 (stock real-key |
| `glm_chain_gpu7.sh` | Scratchpad helper (not in git). Runs the GLM-5.4-style arm (glm_t2) on GPU 7, freed on the author's order of 2026-12-05 ~14:40 UTC |
| `gpt54_probe.py` | Probe of the GPT-5.4 (low) grader profile through scripts/openrouter_client.py (key on stdin). |
| `grade_probe.py` | Probe of the reference-suite extractor's prompt/grade code paths on cached stock rows. |
| `install_to_main.sh` | Install the retargeted files from the worktree into the main checkout's working tree without disturbing |
| `llmgrade_loop_arms_when_ready.sh` | Scratchpad helper (not in git). As soon as a loop arm's gpqa+ref generation sweep has finished (its sweep log says |
| `make_looptrain_venv.sh` | Trainer venv for third_party/loopedqwen_next: same CPython as /opt/vllm, sees /opt/vllm's site-packages through a .pth |
| `or_provider_probe.py` | Probe of the pinned DeepSeek endpoint's provider routing and effort handling on OpenRouter (key on stdin). |
| `or_raw_probe.py` | Raw OpenRouter chat-completions probe: usage accounting and response fields (key on stdin). |
| `or_stream_smoke.py` | Streaming smoke of scripts/openrouter_client.py after the splitlines (U+2028) fix (key on stdin). |
| `pin_move_33bc0da.sh` | Move the vendored third_party/loopedqwen tree from upstream c9a1f1c to 33bc0da inside the WORKTREE, |
| `probe_ab_step.py` | Scratchpad probe (not in git): one AutomationBench-like step against a running arm server, with the harness's sampling |
| `ref_adapter_serve_check.py` | Serve the released 4-mixer adapter through bench/common.py's engine builder at T=3 and greedy-answer two prompts. |
| `ref_adapter_serve_check.sh` | Serving sanity check of the moved plugin pin (upstream 33bc0da): load the RELEASED 4-mixer adapter |
| `regrade_stock_deepseek.sh` | Scratchpad helper (not in git). Re-grade, with the pinned grader (scripts/openrouter_client.py: DeepSeek V4.1 Flash 1017 @ |
| `relaunch_study.sh` | Launch the Qwen3.8-Max teacher (grader sandbox, key on stdin) and the study driver from the MAIN checkout. |
| `restart_teacher_150.sh` | Restart the Kimi teacher with --workers 150 (user-approved), at a batch boundary: right after a |
| `second_judge_loop_arms_when_ready.sh` | Scratchpad helper (not in git): once a loop arm's primary (DeepSeek) extraction summaries exist -- i.e. its gpqa+ref rows |
| `show_parity_t2.py` | Print the T=2 and reference-adapter parity summary rows from /dev/shm/bench/parity. |
| `smoke_ctrl_rl.sh` | Smoke: control-policy RL path (d=1 rollouts + Kimi judge, then 2 GSPO steps through forward_control_t1) on GPU 0. |
| `smoke_extractor_refrows.sh` | Extractor smoke for the --kind aime / mmlu_pro code paths on 8 rows each of the stock reference-suite rows just |
| `smoke_graders_qwen.sh` | Grader smokes on the retargeted code (installed in the main checkout): the HealthBench rubric grader (3 examples) and the final-answer |
| `smoke_loopcd.sh` | Scratchpad smoke (not in git): the LoopCD arm spec through gpqa (2 items) and ref (1 item of a direct + a thinking suite) |
| `smoke_post_chains.sh` | Smoke of the study driver's post phase: scripts/run_kimi_study.sh's own post_chain (rollouts with the Kimi |
| `smoke_post_chains_v2.sh` | Same as smoke_post_chains.sh (the driver's own post_chain on the smoke tree, smoke-sized rollouts and |
| `smoke_post_chains_v3.sh` | Post-SFT smoke of the retargeted driver (installed in the main checkout): the driver's own post_chain per adapter, concurrently |
| `smoke_sft_chains.sh` | Smoke of the study driver's SFT + stop-guard code paths: scripts/run_v3_recipe.sh with each adapter's |
| `smoke_teacher_qwen.sh` | Teacher smoke on the retargeted code (installed in the main checkout): 5 prompts through scripts/distill_teacher_traces.py with the |
| `test_driver_gates.sh` | Source scripts/run_kimi_study.sh's functions (dispatch stripped) with its paths pointed at the SFT smoke |
| `vllm_prefix_vs_full.py` | Serving-side differential: through the benchmark engine (stock topology, prefix caching off), score the full |
| `watch_study.sh` | Exit (one notification) on the first noteworthy event in the Kimi study; print what happened. |
| `watch_study_v2.sh` | Exit (one notification) on the first noteworthy event in the adapter study (Qwen3.8-Max teacher + driver); print it. |
