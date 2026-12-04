#!/usr/bin/env python3
"""Native MTP head calibration for Looped Qwen4-35B-A3B (port of `train_drafter.py --mode mtp`).

Reference (Looped-Qwen3.8-27B v3, `train_drafter.py`): with the looped trunk frozen at `--depth 2`,
the stock 1-layer MTP head (wrapped with rank-16 LoRA, pre-fc norms unfrozen) takes hidden state
`h_t` and token `x_{t+1}` and is trained with `0.5 * CE + 0.5 * KL_top-128` against the looped
model's `t+2` logit distribution (`t_logits[:, 1:-1, :]`), AdamW `1e-4` with the shared
warmup/cosine schedule, `grad_accum 4`, 400 steps at `--seq-len 1536`.

This port drives the same procedure through `LoopedQwen38Flash` / `Qwen4ExpMTP` (4-stream
hyper-connection states, `pos_offset=1` rotary alignment) and writes:
  * `mtp_lora.safetensors` (+ `.json`): the calibrated MTP LoRA / norm parameters, reloadable with
    `speculative.attach_mtp(model, mtp_weights_path=<stock head>, lora_rank=16)` followed by
    `model.mtp.load_weights(...)`;
  * `calibration.jsonl`: per-step loss and draft top-1 agreement with the looped model, plus a
    before/after held-out agreement summary in `summary.json`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[1]
VENDOR = REPO / "third_party" / "loopedqwen"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(VENDOR / "scripts"))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from data.coding_tasks import CODING_RETENTION_ITEMS, build_coding_split, load_external_coding_dataset  # noqa: E402
from looped_qwen38 import install_chunked_gated_delta_training  # noqa: E402
from looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash  # noqa: E402
from qwen4_exp_mlx import load_qwen4_exp_model  # noqa: E402
from speculative import attach_mtp, resolve_mtp_file  # noqa: E402
from train_loop import encode_retention, extract_topk_teacher, lr_at, sparse_kl_div  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="BF16 MLX Qwen4-35B-A3B directory")
    ap.add_argument("--checkpoint", required=True, help="Trained looped adapter .safetensors")
    ap.add_argument("--mtp-weights", required=True, help="Stock model-mtp.safetensors to calibrate")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1536)
    ap.add_argument("--kl-topk", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--code-data", default=None)
    ap.add_argument("--delta-chunk-size", type=int, default=128)
    ap.add_argument("--memory-limit-gb", type=float, default=0.0)
    ap.add_argument("--heldout-n", type=int, default=24)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    mx.set_cache_limit(4 * 1024**3)
    if args.memory_limit_gb > 0:
        try:
            mx.set_memory_limit(int(args.memory_limit_gb * (1024**3)))
        except Exception:
            pass
    if args.delta_chunk_size > 0:
        install_chunked_gated_delta_training(args.delta_chunk_size)

    base, tok = load_qwen4_exp_model(args.model)
    meta = json.loads(Path(args.checkpoint).with_suffix(".json").read_text())
    cfg = FlashLoopConfig.from_metadata(
        meta, num_passes=args.depth, deep_supervision=False, grad_checkpoint=False, max_passes=8, control_t1=False
    )
    model = LoopedQwen38Flash(base, cfg)
    model.load_adapters(args.checkpoint, strict=False)
    model.freeze()
    model.eval()
    print(f"loaded looped trunk from {args.checkpoint} (T={args.depth}, frozen)", flush=True)

    mtp = attach_mtp(
        model,
        mtp_weights_path=resolve_mtp_file(args.model, args.mtp_weights),
        lora_rank=args.lora_rank,
        freeze_pretrained=True,
    )
    mtp.pre_fc_norm_hidden.unfreeze()
    mtp.pre_fc_norm_embedding.unfreeze()
    mtp.train()
    flat_init = dict(tree_flatten(mtp.trainable_parameters()))
    nowd_keys = [k for k in flat_init if "norm" in k]
    wd_keys = [k for k in flat_init if "norm" not in k]
    n_tr = sum(v.size for v in flat_init.values())
    print(f"calibrating stock Qwen4 MTP head with rank-{args.lora_rank} LoRA + norms: {n_tr:,} trainable params "
          f"({len(wd_keys)} wd / {len(nowd_keys)} no-wd tensors)", flush=True)
    opt_nowd = optim.AdamW(learning_rate=args.lr, weight_decay=0.0)
    opt_wd = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)
    if nowd_keys:
        opt_nowd.init({k: flat_init[k] for k in nowd_keys})
    if wd_keys:
        opt_wd.init({k: flat_init[k] for k in wd_keys})

    pool = (
        build_coding_split("train", 600, seed=args.seed)
        + list(CODING_RETENTION_ITEMS)
        + (load_external_coding_dataset(args.code_data) if args.code_data else [])
    )
    rng.shuffle(pool)
    heldout = pool[: args.heldout_n]
    pool = pool[args.heldout_n :]
    print(f"calibration pool: {len(pool)} items (+{len(heldout)} held out)", flush=True)

    def teacher_batch(item: dict, think: bool):
        ids = encode_retention(tok, item, args.seq_len, enable_thinking=think)
        if ids.shape[1] < 4:
            return None
        t_logits, t_hid = model.forward(ids, num_passes=args.depth, deep_supervision=False, return_hidden=True)
        # row t (h_t, tok_{t+1}) -> predicts tok_{t+2}; teacher distribution is the looped logits at t+1
        h_in = mx.stop_gradient(t_hid[:, :-2, :])
        tok_in = ids[:, 1:-1]
        tgt_tok = ids[:, 2:]
        ref_idx, ref_lp = extract_topk_teacher(t_logits[:, 1:-1, :], k=args.kl_topk)
        del t_logits, t_hid
        mx.eval(h_in, ref_idx, ref_lp)
        mx.clear_cache()
        return h_in, tok_in, tgt_tok, ref_idx, ref_lp

    def mtp_loss_fn(mtp_mod, h_in, tok_in, tgt_tok, ref_idx, ref_lp):
        model.mtp = mtp_mod
        logits = model.mtp_forward(h_in, tok_in, pos_offset=1).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_tok.reshape(-1)).mean()
        kl = sparse_kl_div(logits, ref_idx, ref_lp)
        teacher_top1 = mx.take_along_axis(ref_idx, mx.argmax(ref_lp, axis=-1)[..., None], axis=-1)[..., 0]
        agree = mx.mean((mx.argmax(logits, axis=-1) == teacher_top1).astype(mx.float32))
        return 0.5 * ce + 0.5 * kl, (ce, kl, agree)

    loss_and_grad = nn.value_and_grad(mtp, mtp_loss_fn)

    def eval_heldout() -> Dict[str, float]:
        mtp.eval()
        ces, kls, ags = [], [], []
        for it in heldout:
            tb = teacher_batch(it, think=True)
            if tb is None:
                continue
            loss, (ce, kl, ag) = mtp_loss_fn(mtp, *tb)
            mx.eval(loss, ce, kl, ag)
            ces.append(float(ce.item())); kls.append(float(kl.item())); ags.append(float(ag.item()))
            mx.clear_cache()
        mtp.train()
        n = max(1, len(ces))
        return {"ce": sum(ces) / n, "kl": sum(kls) / n, "draft_top1_agree": sum(ags) / n, "n": len(ces)}

    before = eval_heldout()
    print(f"[heldout before] {json.dumps(before)}", flush=True)

    log_f = (out_dir / "calibration.jsonl").open("w")
    for step in range(args.steps):
        t0 = time.time()
        accum = {k: mx.zeros_like(v) for k, v in tree_flatten(mtp.trainable_parameters())}
        losses: List[float] = []
        agrees: List[float] = []
        for _ in range(max(1, args.grad_accum)):
            tb = teacher_batch(rng.choice(pool), think=(rng.random() < 0.6))
            if tb is None:
                continue
            (loss, (_, _, agree)), grads = loss_and_grad(mtp, *tb)
            inv = 1.0 / float(max(1, args.grad_accum))
            for k, g in tree_flatten(grads):
                if k in accum:
                    accum[k] = accum[k] + g * inv
            del grads, tb
            mx.eval(loss, agree, *accum.values())
            mx.clear_cache()
            losses.append(float(loss.item()))
            agrees.append(float(agree.item()))

        scale = lr_at(step, args.steps)
        cur_p = dict(tree_flatten(mtp.trainable_parameters()))
        upd: Dict[str, mx.array] = {}
        if nowd_keys:
            opt_nowd.learning_rate = args.lr * scale
            upd.update(opt_nowd.apply_gradients({k: accum[k] for k in nowd_keys}, {k: cur_p[k] for k in nowd_keys}))
        if wd_keys:
            opt_wd.learning_rate = args.lr * scale
            upd.update(opt_wd.apply_gradients({k: accum[k] for k in wd_keys}, {k: cur_p[k] for k in wd_keys}))
        mtp.load_weights(list(upd.items()), strict=False)
        mx.eval(mtp.trainable_parameters(), *([opt_nowd.state] if nowd_keys else []), *([opt_wd.state] if wd_keys else []))
        mx.clear_cache()

        rec = {
            "step": step,
            "loss": sum(losses) / max(1, len(losses)),
            "draft_top1_agree": sum(agrees) / max(1, len(agrees)),
            "lr": args.lr * scale,
            "sec": round(time.time() - t0, 1),
        }
        log_f.write(json.dumps(rec) + "\n"); log_f.flush()
        print(f"mtp step {step:4d} loss={rec['loss']:.4f} draft_top1_agree={rec['draft_top1_agree']:.3f} {rec['sec']}s", flush=True)
        if (step + 1) % 100 == 0 or step + 1 == args.steps:
            mx.save_safetensors(str(out_dir / "mtp_lora.safetensors"), dict(tree_flatten(mtp.trainable_parameters())))

    after = eval_heldout()
    print(f"[heldout after] {json.dumps(after)}", flush=True)
    mx.save_safetensors(str(out_dir / "mtp_lora.safetensors"), dict(tree_flatten(mtp.trainable_parameters())))
    (out_dir / "mtp_lora.json").write_text(json.dumps({
        "base_mtp_weights": str(args.mtp_weights),
        "trunk_checkpoint": str(args.checkpoint),
        "depth": args.depth,
        "lora_rank": args.lora_rank,
        "trainable_params": n_tr,
        "steps": args.steps,
        "seq_len": args.seq_len,
    }, indent=2) + "\n")
    (out_dir / "summary.json").write_text(json.dumps({"heldout_before": before, "heldout_after": after}, indent=2) + "\n")
    print(f"saved calibrated MTP LoRA to {out_dir / 'mtp_lora.safetensors'}", flush=True)


if __name__ == "__main__":
    main()
