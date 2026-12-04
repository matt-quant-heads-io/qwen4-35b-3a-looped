#!/usr/bin/env python3
"""Real-model parity tests for the looped Qwen4-35B-A3B adapter (plan step 3).

These run on the actual weights, not a miniature, and are the gate before any training starts:

vLLM serving stack (BF16 base, one engine process per configuration, see parity_vllm_worker.py)
  Engine settings are pinned identically for every arm (in-process engine, no breakable CUDA
  graphs, no FlashInfer autotune, triton GDN prefill, seed 0), so a difference between two dumps
  can only come from the model code.
  * stock_a vs stock_b                 run-to-run noise floor of plain `Qwen4ExpForConditionalGeneration`;
                                       with pinned settings it must be exactly 0
  * looped T=1 (no adapter)            must equal stock bit-for-bit: T=1 never even loads adapters
  * control topology (zero-init)       must equal stock bit-for-bit
  * looped T=2, T=3 (zero-init)        must equal stock bit-for-bit on identical numerics. The plugin
                                       has to materialise the residual stream between passes (to
                                       apply the cross-pass mixers), which is the *unfused*
                                       hyper-connection path; stock vLLM fuses combine+norm into one
                                       kernel. So both sides are run with --hc-unfused for this check.
  * looped T=3 (zero-init, default serving numerics) vs stock: the fused/unfused kernel difference,
                                       which must stay within the stock model's own fused-vs-unfused
                                       difference (it is a kernel reassociation, not a wiring change).
  Compared on teacher-forced log-probs of 651 prompt tokens across 8 prompts (code, maths,
  clinical prose, history, chat with/without thinking) and on 48-token greedy continuations.

MLX training stack (BF16 converted copy, in-process)
  * zero-initialised `LoopedQwen38Flash` at T=1, T=2, T=3 and in control_t1 mode reproduces the
    stock MLX model's logits on the same prompts.

Usage (each half skips itself when its prerequisites are absent):
  /opt/mlx/bin/python -m pytest -q tests/test_real_model_parity.py -k mlx
  /opt/mlx/bin/python -m pytest -q tests/test_real_model_parity.py -k vllm      # spawns vllm-python
Environment: PARITY_OUT (default runs/parity), PARITY_GPUS (comma list, default all visible),
PARITY_MLX_MODEL (default /dev/shm/qwen4_35b_mlx_bf16), PARITY_VLLM_MODEL (default Qwen/Qwen4-35B-A3B),
PARITY_VLLM_CKPT (optional trained adapter: adds a T=1-with-checkpoint arm, which must still equal stock).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party" / "loopedqwen"
WORKER = ROOT / "tests" / "parity_vllm_worker.py"
VLLM_PY = Path(os.environ.get("VLLM_PYTHON", "/opt/vllm/bin/vllm-python"))
OUT_DIR = Path(os.environ.get("PARITY_OUT", ROOT / "runs" / "parity"))
MLX_MODEL = Path(os.environ.get("PARITY_MLX_MODEL", "/dev/shm/qwen4_35b_mlx_bf16"))
VLLM_MODEL = os.environ.get("PARITY_VLLM_MODEL", "Qwen/Qwen4-35B-A3B")
VLLM_CKPT = os.environ.get("PARITY_VLLM_CKPT", "").strip()

# A teacher-forced log-prob is an fp32 number computed from bf16 kernels. Bit-identical
# computation gives 0 difference; a single bf16 reassociation shows up at ~1e-3..1e-2 and, over a
# 35B model, grows to O(1) at individual positions. The identity arms must stay within the stock
# model's own run-to-run noise (plus this absolute floor).
ABS_FLOOR = 1e-3


def _gpu_list() -> list[str]:
    env = os.environ.get("PARITY_GPUS", "").strip()
    if env:
        return [g.strip() for g in env.split(",") if g.strip()]
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True)
        return [l.strip() for l in out.splitlines() if l.strip()]
    except Exception:
        return ["0"]


def _hf_snapshot_available(repo: str) -> bool:
    hf_home = Path(os.environ.get("HF_HOME", "/dev/shm/hf"))
    d = hf_home / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots"
    return d.is_dir() and any((p / "config.json").is_file() for p in d.iterdir())


# ----------------------------------------------------------------------------------- vLLM half
VLLM_ARMS = [
    ("stock_a", ["--mode", "stock"]),
    ("stock_b", ["--mode", "stock"]),
    ("looped_T1", ["--mode", "looped", "--passes", "1", "--ckpt", "none"]),
    ("control_zero", ["--mode", "control", "--ckpt", "none"]),
    ("looped_T3", ["--mode", "looped", "--passes", "3", "--ckpt", "none"]),
    ("stock_unfused", ["--mode", "stock", "--hc-unfused"]),
    ("looped_T2_unfused", ["--mode", "looped", "--passes", "2", "--ckpt", "none", "--hc-unfused", "--trace-core"]),
    ("looped_T3_unfused", ["--mode", "looped", "--passes", "3", "--ckpt", "none", "--hc-unfused"]),
]
# (arm, reference) pairs that must be bit-identical
IDENTITY_PAIRS = [
    ("stock_b", "stock_a"),
    ("looped_T1", "stock_a"),
    ("control_zero", "stock_a"),
    ("looped_T2_unfused", "stock_unfused"),
    ("looped_T3_unfused", "stock_unfused"),
]
if VLLM_CKPT:
    VLLM_ARMS.append(("looped_T1_ckpt", ["--mode", "looped", "--passes", "1", "--ckpt", VLLM_CKPT]))
    IDENTITY_PAIRS.append(("looped_T1_ckpt", "stock_a"))


@pytest.fixture(scope="module")
def vllm_dumps() -> dict[str, dict]:
    if not VLLM_PY.exists():
        pytest.skip(f"{VLLM_PY} not found (run scripts/setup_env.sh)")
    if not _hf_snapshot_available(VLLM_MODEL) and not Path(VLLM_MODEL).is_dir():
        pytest.skip(f"{VLLM_MODEL} not in HF cache")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gpus = _gpu_list()
    env_base = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_LOOPED_")}
    env_base.setdefault("HF_HOME", "/dev/shm/hf")
    env_base["HF_HUB_OFFLINE"] = "1"
    env_base["PYTHONPATH"] = str(VENDOR) + os.pathsep + env_base.get("PYTHONPATH", "")

    pending = [(tag, extra) for tag, extra in VLLM_ARMS if not (OUT_DIR / f"{tag}.json").exists()]
    procs: list[tuple[str, subprocess.Popen, Path]] = []
    queue = list(pending)
    free = list(gpus)
    while queue or procs:
        while queue and free:
            tag, extra = queue.pop(0)
            gpu = free.pop(0)
            env = dict(env_base, CUDA_VISIBLE_DEVICES=gpu)
            log = OUT_DIR / f"{tag}.log"
            cmd = [str(VLLM_PY), str(WORKER), "--model", VLLM_MODEL, "--out", str(OUT_DIR / f"{tag}.json"), *extra]
            p = subprocess.Popen(cmd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT, cwd=str(ROOT))
            procs.append((tag, p, log))
            setattr(p, "_gpu", gpu)
        time.sleep(5)
        for item in list(procs):
            tag, p, log = item
            if p.poll() is not None:
                procs.remove(item)
                free.append(getattr(p, "_gpu"))
                if p.returncode != 0:
                    tail = log.read_text()[-4000:]
                    raise RuntimeError(f"parity worker {tag} failed (rc={p.returncode}):\n{tail}")
    return {tag: json.loads((OUT_DIR / f"{tag}.json").read_text()) for tag, _ in VLLM_ARMS}


def _compare(a: dict, b: dict) -> dict:
    """Max |Δ log-prob| over teacher-forced positions, argmax agreement, greedy-token agreement."""
    max_d = 0.0
    n = 0
    greedy_same = 0
    greedy_total = 0
    first_div = []
    for ra, rb in zip(a["records"], b["records"]):
        assert ra["prompt_token_ids"] == rb["prompt_token_ids"]
        for x, y in zip(ra["teacher_forced_logprobs"], rb["teacher_forced_logprobs"]):
            if x is None or y is None:
                continue
            max_d = max(max_d, abs(x - y))
            n += 1
        ga, gb = ra["greedy_token_ids"], rb["greedy_token_ids"]
        same = 0
        for x, y in zip(ga, gb):
            if x != y:
                break
            same += 1
        greedy_same += same
        greedy_total += max(len(ga), len(gb))
        first_div.append(same if same < max(len(ga), len(gb)) else -1)
    return {
        "max_abs_dlogprob": max_d,
        "n_positions": n,
        "greedy_prefix_match_frac": greedy_same / max(1, greedy_total),
        "greedy_first_divergence_per_prompt": first_div,
    }


def _write_report(name: str, rows: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(json.dumps(rows, indent=1))


def test_vllm_zero_init_loop_matches_stock(vllm_dumps):
    d = vllm_dumps
    noise = _compare(d["stock_a"], d["stock_b"])
    tol = max(2.0 * noise["max_abs_dlogprob"], ABS_FLOOR)
    rows = {"noise_floor_stock_a_vs_stock_b": noise, "tolerance": tol}
    failures = []
    for tag, ref in IDENTITY_PAIRS:
        cmp = _compare(d[ref], d[tag])
        rows[f"{tag}_vs_{ref}"] = cmp
        if cmp["max_abs_dlogprob"] > tol:
            failures.append(f"{tag} vs {ref}: max|dlogprob|={cmp['max_abs_dlogprob']:.3e} > tol {tol:.3e}")
        if cmp["greedy_prefix_match_frac"] < noise["greedy_prefix_match_frac"] - 1e-9:
            failures.append(
                f"{tag} vs {ref}: greedy prefix match {cmp['greedy_prefix_match_frac']:.4f} below stock noise "
                f"{noise['greedy_prefix_match_frac']:.4f} (divergence at {cmp['greedy_first_divergence_per_prompt']})"
            )

    # Kernel-variant difference: stock fused vs stock unfused (same weights, same wiring) bounds what
    # the default-numerics looped engine may differ from stock by.
    kernel = _compare(d["stock_a"], d["stock_unfused"])
    serving = _compare(d["stock_a"], d["looped_T3"])
    rows["kernel_variant_stock_fused_vs_unfused"] = kernel
    rows["looped_T3_default_numerics_vs_stock_a"] = serving
    if serving["max_abs_dlogprob"] > 2.0 * kernel["max_abs_dlogprob"] + ABS_FLOOR:
        failures.append(
            f"looped_T3 (default numerics) differs from stock by {serving['max_abs_dlogprob']:.3e}, more than "
            f"2x the fused/unfused kernel difference {kernel['max_abs_dlogprob']:.3e}"
        )

    # The per-layer core trace of the zero-init T=2 arm: pass 2 must reproduce pass 1 exactly.
    trace = d["looped_T2_unfused"].get("core_trace") or {}
    if trace:
        worst_layer = max((max(v.values()) for v in trace.get("layers", {}).values()), default=0.0)
        rows["core_trace_T2_unfused"] = {
            "entry_gate_out_minus_anchor_max": trace.get("entry_gate_out_minus_anchor_max"),
            "worst_layer_pass2_minus_pass1": worst_layer,
        }
        if worst_layer > 0.0 or float(trace.get("entry_gate_out_minus_anchor_max") or 0.0) > 0.0:
            failures.append(f"zero-init T=2 core trace is not a no-op: {rows['core_trace_T2_unfused']}")

    rows["meta"] = {t: d[t]["meta"] for t, _ in VLLM_ARMS}
    _write_report("vllm_parity_report.json", rows)
    print(json.dumps({k: v for k, v in rows.items() if k != "meta"}, indent=1))
    assert not failures, "\n".join(failures)
    assert noise["n_positions"] >= 600, "too few teacher-forced positions compared"
    assert noise["max_abs_dlogprob"] == 0.0, "stock engine is not deterministic under the pinned settings"


# ----------------------------------------------------------------------------------- MLX half
@pytest.fixture(scope="module")
def mlx_models():
    try:
        import mlx.core as mx  # noqa: F401
    except ImportError:
        pytest.skip("MLX not installed in this interpreter (use /opt/mlx/bin/python)")
    if not (MLX_MODEL / "config.json").is_file():
        pytest.skip(f"{MLX_MODEL} not converted yet (scripts/prepare_qwen4_35b_mlx.py)")
    sys.path.insert(0, str(VENDOR))
    from looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash
    from qwen4_exp_mlx import load_qwen4_exp_model

    base, tok = load_qwen4_exp_model(str(MLX_MODEL))
    base.eval()
    lm = base.language_model if hasattr(base, "language_model") else base
    n_layers = len(lm.model.layers)
    assert n_layers == 40, n_layers
    cfg = FlashLoopConfig.for_num_layers(40, num_passes=3, delta_rms_match=True)
    looped = LoopedQwen38Flash(base, cfg)
    looped.eval()
    return base, looped, tok, cfg


def _mlx_probe_batches(tok):
    sys.path.insert(0, str(ROOT / "tests"))
    from parity_vllm_worker import CHAT_PROMPTS, PLAIN_TEXTS
    from qwen4_chat_utils import render_chat_ids

    seqs = [tok.encode(t, add_special_tokens=False) for t in PLAIN_TEXTS]
    for text, think in CHAT_PROMPTS:
        seqs.append(
            render_chat_ids(
                tok,
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                enable_thinking=think,
                reasoning_effort="high" if think else None,
            )
        )
    return [[int(x) for x in s] for s in seqs]


def test_mlx_zero_init_loop_matches_stock(mlx_models):
    import mlx.core as mx

    base, looped, tok, cfg = mlx_models
    lm = base.language_model if hasattr(base, "language_model") else base
    assert (cfg.core_start, cfg.core_end, cfg.coda_lora_layers) == (12, 28, 8)
    rows = {}
    worst = {"T1": 0.0, "T2": 0.0, "T3": 0.0, "control_t1": 0.0}
    for i, ids in enumerate(_mlx_probe_batches(tok)):
        toks = mx.array([ids], dtype=mx.int32)
        stock = lm(toks)
        mx.eval(stock)
        outs = {
            "T1": looped(toks, num_passes=1),
            "T2": looped(toks, num_passes=2),
            "T3": looped(toks, num_passes=3),
            "control_t1": looped(toks, control_t1=True),
        }
        mx.eval(*outs.values())
        row = {}
        for k, v in outs.items():
            d = float(mx.max(mx.abs(v.astype(mx.float32) - stock.astype(mx.float32))).item())
            am_same = bool(mx.all(mx.argmax(v, axis=-1) == mx.argmax(stock, axis=-1)).item())
            row[k] = {"max_abs_dlogit": d, "argmax_identical": am_same}
            worst[k] = max(worst[k], d)
        row["n_tokens"] = len(ids)
        row["logit_abs_max"] = float(mx.max(mx.abs(stock.astype(mx.float32))).item())
        rows[f"prompt_{i}"] = row
        mx.clear_cache()
    rows["worst"] = worst
    _write_report("mlx_parity_report.json", rows)
    print(json.dumps(rows, indent=1))
    # bf16 logits: identical computation gives exactly 0; any reordering would show >= one bf16 ulp
    # (0.0625 at |logit| in [8,16)). 1e-2 therefore only passes when the loop is a true no-op.
    for k, d in worst.items():
        assert d < 1e-2, f"{k}: max|dlogit| vs stock = {d}"
    for k, row in rows.items():
        if k.startswith("prompt_"):
            for arm in ("T1", "T2", "T3", "control_t1"):
                assert row[arm]["argmax_identical"], f"{k}/{arm}: argmax differs from stock"


def test_mlx_trainable_parameter_budget(mlx_models):
    """The reference describes the adapter as ~58M trainable parameters for the 40-layer model."""
    _, looped, _, _ = mlx_models
    n = looped.num_trainable_parameters()
    print(f"trainable params: {n:,}")
    assert 40_000_000 < n < 80_000_000, n
