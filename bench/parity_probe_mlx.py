#!/usr/bin/env python3
"""Trainer-side half of the MLX-trainer vs vLLM-plugin parity probe (run with /opt/mlx/bin/python).

Rebuilds the SFT trainer's held-out validation set EXACTLY as train_flash_loop.py does (same code-data
hold-out rows, the same build_coding_split("val") items, the same shuffle seed, the same encode_supervised
settings), loads the base model plus an adapter the same way the trainer does, and reports the held-out NLL
(nats/token) at d=1 (forward_control_t1), T=2 and T=3 (forward_from_stem) per item and token-weighted --
the quantities the trainer logs to val.jsonl.  It dumps every item's token ids and prompt length so
bench/parity_probe_vllm.py can score the identical sequences through the serving plugin.

It also runs a causality test on the trainer's teacher-forced forward: tokens AFTER a split position are
replaced by random ids and the normalised hidden states at and before the split are compared; a causal
forward leaves them unchanged (up to kernel noise), a forward that leaks future tokens does not.

  CUDA_VISIBLE_DEVICES=1 /opt/mlx/bin/python bench/parity_probe_mlx.py --ckpt <adapter.safetensors> \
      --code-data /dev/shm/data/v3_bugopt/sft_train_4k_curated.jsonl --out /dev/shm/bench/parity/mlx_loop.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party" / "loopedqwen"
for p in (VENDOR, VENDOR / "scripts"):
    sys.path.insert(0, str(p))

import mlx.core as mx  # noqa: E402
from looped_qwen38 import install_chunked_gated_delta_training  # noqa: E402
from looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash  # noqa: E402
from qwen4_exp_mlx import load_qwen4_exp_model  # noqa: E402
from train_loop import build_coding_split, encode_supervised, load_external_coding_dataset  # noqa: E402

DEFAULT_MLX = "/dev/shm/qwen4_35b_mlx_bf16"


def log(msg: str) -> None:
    print(f"[parity-mlx] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def build_val(tok, code_data: str, seq_len: int, seed: int, val_n: int):
    """train_flash_loop.py's validation set, verbatim logic."""
    ext_coding = load_external_coding_dataset(code_data) if code_data else []
    val_rng = random.Random(seed + 9091)
    val_pool = build_coding_split("val", max(32, val_n * 2), seed=seed)
    if len(ext_coding) > 32:
        val_ext = ext_coding[-min(32, max(8, len(ext_coding) // 20)) :]
        val_pool = val_ext + val_pool
    val_rng.shuffle(val_pool)
    batches = []
    for vc in val_pool:
        enc = encode_supervised(
            tok, vc, min(seq_len, 2048), enable_thinking=bool(vc.get("reasoning")), reasoning_effort="high", drop_truncated=True
        )
        if enc is not None:
            batches.append(enc)
            if len(batches) >= val_n:
                break
    return batches


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MLX)
    ap.add_argument("--ckpt", default="", help="adapter .safetensors (its .json sidecar gives the loop config); empty = zero-init adapter")
    ap.add_argument("--cfg-from", default="", help="loop-config .json to use when --ckpt is empty")
    ap.add_argument("--control", action="store_true", help="the adapter is the single-pass control (control_t1 config)")
    ap.add_argument("--code-data", default="/dev/shm/data/v3_bugopt/sft_train_4k_curated.jsonl")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0, help="train_flash_loop.py --seed of the stage (default 0)")
    ap.add_argument("--val-n", type=int, default=20)
    ap.add_argument("--delta-chunk-size", type=int, default=128, help="the stage's --delta-chunk-size (installs the same chunked gated-delta path)")
    ap.add_argument("--causality-items", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.delta_chunk_size > 0:
        install_chunked_gated_delta_training(args.delta_chunk_size)
    t0 = time.time()
    base, tok = load_qwen4_exp_model(args.model)
    log(f"base model loaded in {time.time() - t0:.0f}s")
    meta_path = Path(args.ckpt).with_suffix(".json") if args.ckpt else Path(args.cfg_from)
    meta = json.loads(meta_path.read_text())
    cfg = FlashLoopConfig.from_metadata(meta, num_passes=4, deep_supervision=True, grad_checkpoint=False, max_passes=8, control_t1=bool(args.control))
    model = LoopedQwen38Flash(base, cfg)
    if args.ckpt:
        model.load_adapters(args.ckpt, strict=False)
        log(f"adapter loaded: {args.ckpt}")
    else:
        log("no adapter loaded (zero-initialised adapter = the stock network)")
    super(LoopedQwen38Flash, model).train(False)  # exactly what train_flash_loop.py's _run_val does

    batches = build_val(tok, args.code_data, args.seq_len, args.seed, args.val_n)
    log(f"validation set: {len(batches)} items from {args.code_data} (seed {args.seed})")

    items = []
    s_d1 = s_t2 = s_t3 = 0.0
    tot = 0
    for i, (v_ids, v_plen) in enumerate(batches):
        L = int(v_ids.shape[1])
        nt = L - v_plen
        if nt <= 0:
            continue
        v_anc, v_s0, _ = model.compute_stem(v_ids)
        v_sl = slice(v_plen - 1, -1)
        v_tgt = v_ids[:, v_plen:]
        h_d1 = model.forward_control_t1(v_anc, logit_slice=v_sl, skip_lm_head=True)
        c_d1 = float(model.chunked_lm_ce_loss(h_d1, v_tgt, chunk_size=64).item())
        del h_d1
        if args.control:
            c_t2 = c_t3 = c_d1
        else:
            h_t2 = model.forward_from_stem(v_anc, v_s0, num_passes=2, deep_supervision=False, logit_slice=v_sl, skip_lm_head=True)
            c_t2 = float(model.chunked_lm_ce_loss(h_t2, v_tgt, chunk_size=64).item())
            del h_t2
            h_t3 = model.forward_from_stem(v_anc, v_s0, num_passes=3, deep_supervision=False, logit_slice=v_sl, skip_lm_head=True)
            c_t3 = float(model.chunked_lm_ce_loss(h_t3, v_tgt, chunk_size=64).item())
            del h_t3
        del v_anc, v_s0
        mx.clear_cache()
        items.append({"i": i, "L": L, "prompt_len": int(v_plen), "n_tokens": nt, "nll_d1": c_d1, "nll_t2": c_t2, "nll_t3": c_t3, "ids": [int(x) for x in v_ids.tolist()[0]]})
        s_d1 += c_d1 * nt
        s_t2 += c_t2 * nt
        s_t3 += c_t3 * nt
        tot += nt
        log(f"item {i}: L={L} plen={v_plen} nll d1={c_d1:.5f} t2={c_t2:.5f} t3={c_t3:.5f}")
    summary = {"tokens": tot, "nll_d1": round(s_d1 / tot, 5), "nll_t2": round(s_t2 / tot, 5), "nll_t3": round(s_t3 / tot, 5)}
    log(f"token-weighted: {json.dumps(summary)}")

    # ---- causality test on the teacher-forced forward
    caus = []
    rng = random.Random(123)
    for it in items[: max(0, args.causality_items)]:
        ids = it["ids"]
        L, plen = it["L"], it["prompt_len"]
        j = plen + (L - plen) // 2  # split inside the supervised span
        pert = list(ids)
        for t in range(j + 1, L):
            pert[t] = rng.randrange(1000, 100000)
        x1 = mx.array([ids], dtype=mx.int32)
        x2 = mx.array([pert], dtype=mx.int32)
        rec = {"i": it["i"], "L": L, "prompt_len": plen, "split": j, "perturbed_positions": L - (j + 1)}
        for depth in ((1,) if args.control else (1, 2, 3)):
            hs = []
            for x in (x1, x2):
                anc, s0, _ = model.compute_stem(x)
                if depth == 1:
                    h = model.forward_control_t1(anc, logit_slice=slice(0, L), skip_lm_head=True)
                else:
                    h = model.forward_from_stem(anc, s0, num_passes=depth, deep_supervision=False, logit_slice=slice(0, L), skip_lm_head=True)
                h = h.astype(mx.float32)
                mx.eval(h)
                hs.append(h)
                del anc, s0
            diff = mx.abs(hs[0] - hs[1])
            scale = float(mx.mean(mx.abs(hs[0])).item())
            pre = float(mx.max(diff[:, : j + 1]).item())
            post = float(mx.max(diff[:, j + 1 :]).item()) if j + 1 < L else 0.0
            rec[f"d{depth}"] = {"max_abs_diff_at_or_before_split": pre, "max_abs_diff_after_split": post, "mean_abs_hidden": scale, "prefix_rel": pre / max(scale, 1e-9)}
            del hs, diff
            mx.clear_cache()
        caus.append(rec)
        log(f"causality item {it['i']}: {json.dumps({k: v for k, v in rec.items() if k.startswith('d')})}")

    out = {
        "side": "mlx_trainer", "model": args.model, "ckpt": args.ckpt or None, "control": bool(args.control), "cfg_from": str(meta_path),
        "loop_config": meta.get("loop_config", meta), "code_data": args.code_data, "seq_len": args.seq_len, "seed": args.seed,
        "delta_chunk_size": args.delta_chunk_size, "summary": summary, "causality": caus, "items": items,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out) + "\n")
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
