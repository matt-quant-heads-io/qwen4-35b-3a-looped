# Vendored: jasontitus/loopedqwen

- Upstream: https://github.com/jasontitus/loopedqwen
- Commit: `c9a1f1c5fc6b196d554186c6d0b84cdfd6157d56`
  ("Check vllm.models.qwen4_exp in plugin register()", 2026-12-04 05:00:44 -0800)
- History of the pin: first vendored at `c0cb48b` (04:23 -0800, the commit named in the plan).
  That revision binds the vLLM plugin onto `vllm.model_executor.models.qwen4_moe` /
  `qwen4_exp`, but the `vllm/vllm-openai:qwen4` image (digest `sha256:63a160da…`, pushed
  2026-12-04T02:03Z) ships Qwen4 under the new package `vllm.models.qwen4_exp`, so
  `LoopedQwen4MoeForCausalLM` never registered. Upstream fixed exactly this in `3928699` and
  `c9a1f1c` (40 minutes after the pin); the vendored tree was moved to `c9a1f1c` rather than
  carrying a local re-implementation of the same fix. Files changed by the move:
  `scripts/runpod_qwen4_35b_smart.py`, `tests/test_qwen4_35b_loop.py`,
  `vllm_looped_qwen38/vllm_looped_qwen38/__init__.py`,
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py`.
- License: MIT (see `LICENSE` in this directory, copied unchanged from upstream)
- Model card / weights for the Qwen3.8-27B reference adapter this code produced:
  https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B

## What is vendored

The complete upstream tree at that commit, excluding only the `.git` directory. One file was
renamed at vendoring time: upstream's `.gitignore` is kept as `.gitignore.upstream`, because as a
nested `.gitignore` it would hide 112 upstream-tracked files (result JSONLs, Dockerfiles, docs)
from this repository's git. Nothing else was renamed or edited. The Qwen4-35B-A3B support used by this repository lives in:

| Upstream file | Role |
|---|---|
| `looped_qwen38_flash.py` | MLX `LoopedQwen38Flash` wrapper: 40-layer `qwen4_moe` geometry (`default_qwen4_loop_geometry(40)` = prelude L0..11, core L12..27, coda L28..39), `HCWorkspaceEntry`, `HCCrossPassMixer`, pass-conditioned LoRA, LoopCD-Hidden |
| `qwen4_exp_mlx.py` | MLX implementation of the `qwen4_moe` / `qwen4_exp` trunk (`Qwen4MoeTextModel`, `Qwen4MoeMTP`, `load_qwen4_moe_model`) |
| `scripts/prepare_qwen4_35b_mlx.py` | Streaming FP8 -> 4-bit MLX conversion with SSD-mmapped n-gram sidecar and extracted MTP head |
| `scripts/distill_qwen4_35b_traces.py` | On-policy, execution-verified trace distillation with the zero-contamination audit |
| `scripts/train_flash_loop.py`, `train_loop.py` | Two-phase Open-Channel SFT trainer and shared loss code |
| `scripts/train_v3_rlvr.py` | Depth-contrastive GSPO RLVR stage |
| `vllm_looped_qwen38/` | Zero-fork vLLM plugin; `modeling_looped_qwen4_exp.py` binds `LoopedQwen4MoeForCausalLM` onto vLLM's `qwen4_moe` |
| `scripts/vllm_eval_v4_six_arm.py`, `scripts/vllm_eval_uncapped.py` | Reference benchmark suites (LiveCodeBench v6, AIME 2024/2025, HumanEval+, MBPP+, ...) |
| `tests/test_qwen4_35b_loop.py` | Upstream unit tests for the 40-layer geometry, zero-init identity and plugin buffers |
| `docs/QWEN4_35B_LOOP_PLAN.md` | Upstream design document this pipeline follows |

## Local modifications

Any change to a vendored file is made in its own commit whose message starts with
`vendor(loopedqwen):` so the diff against upstream stays reviewable with
`git log -- third_party/loopedqwen`. At vendoring time there are none.
