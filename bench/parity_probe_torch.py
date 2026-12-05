#!/usr/bin/env python3
"""Trainer-side half of the PyTorch-trainer vs vLLM-plugin parity probe.

Run with the trainer's interpreter and package path:

  PYTHONPATH=third_party/loopedqwen_next/src CUDA_VISIBLE_DEVICES=1 /dev/shm/venv/looptrain/bin/python \\
      bench/parity_probe_torch.py --ckpt <run>/ckpt_best_alesha_v3.safetensors \\
      --anchor-store /dev/shm/data/anchors_b12 --out /dev/shm/bench/parity/torch_loop_t3.json

It loads the base model the way the trainer does (loopedqwen_next.anchor_store.load_qwen4_fp8_causal_lm_selective,
here with the prelude kept and the PLE table on the host) plus the adapter (LoopedQwen4Exp.from_checkpoint,
SHA-256 verified) and scores the trainer's held-out validation rows -- the anchor store's `val` bucket, exactly the
rows evaluate_validation_ablations() uses in train_fp8_sft.py -- teacher-forced at T = 1, 2, 3 in two ways:

  * from the stored boundary anchors (forward_from_anchor + chunked_head_ce_kl_stop): the trainer's own val metric,
    so the token-weighted numbers reproduce the run's val.jsonl / ckpt_best.json `val` block;
  * from the token ids with the prelude run live (forward): what a server computes.

Every item's ids and prompt_len are dumped so bench/parity_probe_vllm.py can score the identical sequences through
the serving plugin (`prompt_logprobs`); bench/parity_summary.py joins the two halves. The causality test replaces
every token after a split position by random ids and checks that no hidden state at or before the split changes
(a loop that leaked future tokens would change them).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch

DEFAULT_MODEL = "/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"


def log(msg: str) -> None:
    print(f"[parity-torch {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _cfg_dict(cfg) -> dict:
    if dataclasses.is_dataclass(cfg):
        return {k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v)) for k, v in dataclasses.asdict(cfg).items()}
    return {k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v)) for k, v in vars(cfg).items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="base snapshot directory")
    ap.add_argument("--ckpt", required=True, help="adapter .safetensors (alesha_v3 or looped-qwen4-exp-v1; its .json sidecar gives the loop config)")
    ap.add_argument("--anchor-store", default="/dev/shm/data/anchors_b12")
    ap.add_argument("--core-start", type=int, default=12)
    ap.add_argument("--pin-layers", default="all")
    ap.add_argument("--depths", default="1,2,3")
    ap.add_argument("--val-n", type=int, default=48, help="how many `val` rows (all 48 by default)")
    ap.add_argument("--stop-token-ids", default="248069,248046", help="train_fp8_sft.py --stop-token-ids")
    ap.add_argument("--causality-items", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from looped_qwen_next.anchor_store import BoundaryAnchorStore, load_qwen4_fp8_causal_lm_selective
    from looped_qwen_next.loop_math import chunked_head_ce_kl_stop
    from looped_qwen_next.model import LoopedQwen4Exp

    device = torch.device("cuda")
    depths = [int(d) for d in args.depths.split(",") if d.strip()]
    stop_ids = [int(x) for x in args.stop_token_ids.split(",") if x.strip()]
    ckpt_path = Path(args.ckpt)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    t0 = time.time()
    base = load_qwen4_fp8_causal_lm_selective(
        args.model, mode="full_text", core_start=args.core_start, compute_dtype=torch.bfloat16,
        device=device, ple_device=torch.device("cpu"), pin_layers=args.pin_layers,
    )
    model = LoopedQwen4Exp.from_checkpoint(base, str(ckpt_path), verify_sha256=True)
    model.eval()
    loop_cfg = _cfg_dict(model.loop_cfg)
    log(f"base + adapter loaded in {time.time() - t0:.0f}s from {ckpt_path.name} (sha256 {ckpt_sha[:16]}); loop config: {json.dumps(loop_cfg)}")

    store = BoundaryAnchorStore(args.anchor_store)
    val = store.entries("val")[: args.val_n]
    if not val:
        sys.exit(f"no `val` entries in {args.anchor_store}")
    log(f"{len(val)} val rows from {args.anchor_store}; depths {depths}; stop ids {stop_ids}")

    items = []
    sums = {f"{src}_t{d}": 0.0 for src in ("anchor", "live") for d in depths}
    tot = 0
    t_items = time.time()
    with torch.inference_mode():
        for i, meta in enumerate(val):
            _, tensors = store.load_entry(meta.row_id, verify_sha256=True, device=device)
            ah = tensors["anchor_h"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            ids = tensors["input_ids"].to(device=device)
            L = int(ids.shape[0])
            plen = int(meta.prompt_len)
            labels = torch.full((1, L), -100, dtype=torch.long, device=device)
            labels[0, : L - 1] = ids[1:]
            if plen > 1:
                labels[0, : plen - 1] = -100
            n_val = int((labels != -100).sum().item())
            rec = {"i": i, "row_id": meta.row_id, "bucket": meta.bucket, "L": L, "prompt_len": plen, "n_tokens": n_val}
            for d in depths:
                h_a = model.forward_from_anchor(ah, num_passes=d).last_hidden_state
                ce_a = float(chunked_head_ce_kl_stop(h_a, model.lm_head.weight, labels, stop_token_ids=stop_ids)["ce"].item())
                h_l = model.forward(ids.unsqueeze(0), num_passes=d, return_logits=False).last_hidden_state
                ce_l = float(chunked_head_ce_kl_stop(h_l, model.lm_head.weight, labels, stop_token_ids=stop_ids)["ce"].item())
                rec[f"nll_anchor_t{d}"] = ce_a
                rec[f"nll_live_t{d}"] = ce_l
                sums[f"anchor_t{d}"] += ce_a * n_val
                sums[f"live_t{d}"] += ce_l * n_val
            # keys bench/parity_probe_vllm.py copies into its per-item records (live forward = what a server does)
            rec["nll_d1"] = rec.get("nll_live_t1")
            rec["nll_t2"] = rec.get("nll_live_t2")
            rec["nll_t3"] = rec.get("nll_live_t3")
            rec["ids"] = [int(x) for x in ids.tolist()]
            items.append(rec)
            tot += n_val
            if i % 8 == 0 or i == len(val) - 1:
                log(f"item {i}: L={L} prompt_len={plen} n_tokens={n_val} " + " ".join(f"{k}={rec[k]:.4f}" for k in rec if k.startswith("nll_") and k not in ("nll_d1", "nll_t2", "nll_t3")))
    summary = {"tokens": tot, "items": len(items), "seconds": round(time.time() - t_items, 1)}
    summary.update({f"nll_{k}": round(v / max(1, tot), 5) for k, v in sums.items()})
    for d in depths:
        if d > 1:
            summary[f"loop_gain_anchor_t{d}"] = round(summary["nll_anchor_t1"] - summary[f"nll_anchor_t{d}"], 5) if "nll_anchor_t1" in summary else None
            summary[f"loop_gain_live_t{d}"] = round(summary["nll_live_t1"] - summary[f"nll_live_t{d}"], 5) if "nll_live_t1" in summary else None
    log(f"token-weighted: {json.dumps(summary)}")

    # ---- causality test on the live teacher-forced forward
    caus = []
    rng = random.Random(123)
    with torch.inference_mode():
        for it in items[: max(0, args.causality_items)]:
            ids = torch.tensor(it["ids"], device=device)
            L, plen = it["L"], it["prompt_len"]
            j = plen + (L - plen) // 2  # split inside the supervised span
            pert = ids.clone()
            for t in range(j + 1, L):
                pert[t] = rng.randrange(1000, 100000)
            rec = {"i": it["i"], "L": L, "prompt_len": plen, "split": j, "perturbed_positions": L - (j + 1)}
            for d in depths:
                hc = model.forward(ids.unsqueeze(0), num_passes=d, return_logits=False).last_hidden_state[0].float()
                hp = model.forward(pert.unsqueeze(0), num_passes=d, return_logits=False).last_hidden_state[0].float()
                pre = float((hc[: j + 1] - hp[: j + 1]).abs().max().item())
                post = float((hc[j + 1 :] - hp[j + 1 :]).abs().max().item()) if j + 1 < L else 0.0
                scale = float(hc.abs().mean().item())
                rec[f"t{d}"] = {
                    "max_abs_diff_at_or_before_split": pre,
                    "max_abs_diff_after_split": post,
                    "mean_abs_hidden": scale,
                    "prefix_rel": pre / max(scale, 1e-9),
                }
            caus.append(rec)
            log(f"causality item {it['i']}: {json.dumps({k: v for k, v in rec.items() if k.startswith('t')})}")

    out = {
        "side": "torch_trainer",
        "model": args.model,
        "ckpt": str(ckpt_path),
        "ckpt_sha256": ckpt_sha,
        "loop_config": loop_cfg,
        "anchor_store": args.anchor_store,
        "core_start": args.core_start,
        "stop_token_ids": stop_ids,
        "depths": depths,
        "summary": summary,
        "causality": caus,
        "items": items,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out) + "\n")
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
