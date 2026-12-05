# Vendored: jasontitus/loopedqwen-next

- Upstream: https://github.com/jasontitus/loopedqwen-next
- Commit: `8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe`
  ("docs(qwen4-35b): finalize complete 6-arm (48/48) scorecard including LoopCD", 2026-12-04 16:45:47 -0800)
- Why it is vendored: the released `sliderforthewin/Looped-Qwen4-35B-A3B` adapter (the Open-Channel Phase A
  result this study reproduces) was trained with this repository's PyTorch trainer, not with the MLX trainer in
  `third_party/loopedqwen`. `third_party/loopedqwen/scripts/runpod_qwen4_35b_smart.py` (upstream `33bc0da`)
  records that adapter's exact training command (`train_fp8_sft.py --core-start 12 --core-end 28
  --mixer-layers 15,19,23,27 --mixer-source core_exit --delta-rms-match --freeze-lora-steps 60 --steps 240 ...`).
- License: MIT (see `LICENSE` in this directory, copied unchanged from upstream)

## What is vendored

The complete upstream tree at that commit, excluding only the `.git` directory. One file was renamed at vendoring
time: upstream's `.gitignore` is kept as `.gitignore.upstream`, because as a nested `.gitignore` it would hide
upstream-tracked files (`data/*`, `results/`, ...) from this repository's git. Nothing else was renamed or edited.
The parts this repository uses:

| Upstream file | Role |
|---|---|
| `scripts/train_fp8_sft.py` | Packed, anchor-cached Open-Channel SFT trainer (`--freeze-lora-steps` Phase A, `--mixer-layers`, `--train-passes`) |
| `scripts/produce_fp8_anchors.py` | Boundary-12 anchor pre-cache (frozen `embed + L0..11 + PLE` run once per row) |
| `src/looped_qwen_next/model.py` | `LoopedQwen4Exp`: entry gate, QSA-boundary cross-pass mixers, `alesha_v3` checkpoint export (the key layout that `third_party/loopedqwen/vllm_looped_qwen38` serves) |
| `src/looped_qwen_next/anchor_store.py`, `loop_math.py`, `h200_kernels.py` | Selective BF16/FP8 shard loader, anchor store, chunked CE / KL / stop loss, Triton grouped-MoE kernels |
| `scripts/export_mlx_serve_loop.py`, `scripts/check_loop_sidecar.py` | Sidecar export for the MLX / sushi runtimes (not used by this study) |
| `vllm_looped_qwen4_exp/` | Upstream's own vLLM plugin for this repository (not used: serving goes through `third_party/loopedqwen/vllm_looped_qwen38`, which the released adapter's model card prescribes) |

## Local modifications

Any change to a vendored file is made in its own commit whose message starts with `vendor(loopedqwen_next):` so the
diff against upstream stays reviewable with `git log -- third_party/loopedqwen_next`.

* `scripts/train_fp8_sft.py`: `--select-depth N` (default 0 = upstream behaviour). Upstream selects `ckpt_best` on
  `nll_t3` (falling back to `nll_t2`) and runs the step-60 budget guard on `loop_gain_t2`, which fits its
  `--train-passes 2,3` adapter. The study trains one depth per arm (`--train-passes 2` and `--train-passes 3`
  as separate adapters), so each arm must be selected and guarded on its own depth: with `--select-depth N` both
  the selection NLL and the guard gain are read at depth N (`nll_tN` / `loop_gain_tN`). The flag must name a
  trained depth in {2, 3}; nothing else in the training loop changes.
* `--loop-mode residual_refine` (default `gated_workspace` = upstream behaviour) in `scripts/train_fp8_sft.py`, with the
  matching `LoopNextConfig.mode` field and `LoopedQwen4Exp` branches in `src/looped_qwen_next/loop_math.py` and
  `src/looped_qwen_next/model.py`. The study's GLM-5.4-style arm (author's instruction of 2026-12-05 12:56 UTC) needs the
  recurrence the serving plugin already implements as its `residual_refine` mode but the trainer did not: plain recurrence
  (extra pass `p` re-runs the core on its own previous output; no `WorkspaceEntry`, no cross-pass mixers) with one
  zero-initialised fp32 gate vector per extra-pass slot over the 4-stream residual, `s_p = s_{p-1} + g_p * (F_p(s_{p-1}) -
  s_{p-1})`, exported as `residual_gates.{slot}` (the plugin's key, slot clamped like the LoRA pass slots), `mode` written to
  the `alesha_v3` sidecar from the config instead of the hard-coded `gated_workspace`, and `mode` / `mixer_layers` / `max_passes`
  inferred from `residual_gates.*` when a sidecar is missing. In this mode `all_loop_named_parameters`, `parameter_groups`
  (the gates join the state-gate group), `gate_diagnostics` (mean / max |g|), `freeze_recurrence_scaffold_` and
  `load_loop_checkpoint` handle the absent entry; `anchor_only` / `force_carry` raise (they are entry ablations), so
  `evaluate_validation_ablations` drops `nll_anchor_only_t2` / `state_gain_t2` and the preflight gate's identity check compares
  T=k with T=1 directly. The training script refuses `--mixer-layers` other than empty, `--anchor-dropout > 0` and
  `--control-t1` in this mode. Nothing changes for `gated_workspace` adapters: the entry / mixer code paths are the upstream
  ones, moved under an `if`.
