# Vendored: jasontitus/loopedqwen

- Upstream: https://github.com/jasontitus/loopedqwen
- Commit: `33bc0dacf2509f761767db10661c7701b78a5907`
  ("docs(qwen4-35b): finalize complete 6-arm (48/48) scorecard + 2x Retina Qwen4 and 4-family charts",
  2026-12-04 16:45:45 -0800)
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
- Second move, `c9a1f1c` -> `33bc0da` (2026-12-05): upstream published the released Looped-Qwen4-35B-A3B
  adapter's scorecard (`docs/SCORECARD_QWEN4_35B.md`, mirrored in `runs/qwen4_35b_v41/`) and taught the vLLM
  plugin to serve adapters whose cross-pass mixers sit only on the four QSA boundary layers (`layers.py`
  `has_mixer_slot`, deferred Hyper-Connection combine in `modeling_looped_qwen4_exp.py`); it also added
  `scripts/build_qwen4_anchor_rows.py` (the rows builder the released adapter was trained from) and recorded
  that adapter's exact training command in `scripts/runpod_qwen4_35b_smart.py`. The 24 files upstream changed
  between the two commits were taken verbatim, except the two that also carry local patches
  (`vllm_looped_qwen38/vllm_looped_qwen38/__init__.py` and `modeling_looped_qwen4_exp.py`), which were 3-way
  merged (`git merge-file`, base `c9a1f1c`). The one conflict hunk (`__init__.py`) was resolved by taking
  upstream's `_register_qwen4_vllm_config_maps()` whole: it fills the same engine config maps for the looped
  architectures as the local `_alias_qwen4_engine_defaults()` patch did, so that patch is retired and the file
  is identical to upstream again. `diff -r` against the upstream tree then differs only in the locally patched
  files listed below, this file and the `.gitignore` rename; upstream's `runs/qwen4_35b_v41/` (a mirror of the
  scorecard) is present in working copies but excluded from this repository by its `.gitignore`.
  Upstream's own `tests/test_vllm_flash_plugin.py` + `tests/test_qwen4_35b_loop.py` give 8 passed, 1 skipped,
  1 failed here; the failure (`test_vllm_flash_plugin_end_to_end`, which expects `core_start` 16 for a 48-layer
  override and gets 24) is identical on the pristine 33bc0da tree with this vLLM build, and the 40-layer
  geometry this study serves resolves to core 12..28 with 8 coda layers.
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
`git log -- third_party/loopedqwen`. Patched files at the second pin move (each change in its own
`vendor(loopedqwen)` commit): `scripts/distill_qwen4_35b_traces.py` (pool sharding, `--engram-disk-offload`),
`scripts/prepare_qwen4_35b_mlx.py` (16-bit conversion), `scripts/train_flash_loop.py` (`--distributed`,
`--optim-recipe v3`), `scripts/train_v3_rlvr.py` (`--recipe v3`, sandbox limits, `--judge llm`) and
`vllm_looped_qwen38/vllm_looped_qwen38/{modeling_looped_qwen3_5.py, modeling_looped_qwen4_exp.py}` (child
logger `vllm.<module>`, so the adapter-load line reaches the engine logs the benchmark drivers check; the former
`__init__.py` patch was retired at the second pin move, see above).

Third local patch set (2026-12-05, the adapter study's Rapid-MLX ablation): a new module
`vllm_looped_qwen38/vllm_looped_qwen38/qwen4_ablation.py` and a four-line call to its `install_from_env()` at the end of
`register()` in `__init__.py`. The module is a set of inference-time ablation switches for vLLM's *stock* Qwen4
implementation, guarded by environment variables (`VLLM_QWEN4_ABLATE_PLE=1` wraps `Qwen4ExpPLELayer.forward` so the
layer runs in full but returns its input stream; `VLLM_QWEN4_QSA_BUDGET=<N>` makes `QSAIndexer.__init__` verify and log
the indexer budget the harness set through `hf_overrides`). The general plugin is the one place whose code runs in
every vLLM process, including the workers of a stock engine, which is why the switches live here rather than in the
benchmark harness; with no variable set the call returns before importing anything from vLLM's model code, so the
plugin's behaviour for every existing use is unchanged. Not upstream material (it has nothing to do with looping).

The same patch set adds three read-back methods to `LoopedWorkerExtension` in `worker_ext.py` -- `qwen4_ablation_state`,
`qwen4_tensor_inventory` and `loop_cd_state` -- which the study's harness calls by name through `collective_rpc` (vLLM
serialises RPC methods by name; pickled callables stay disabled). The three hot-swap methods are untouched.
