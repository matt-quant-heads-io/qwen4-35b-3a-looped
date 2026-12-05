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
the serving plugin (`prompt_logprobs`); bench/parity_summary.py joins the two halves. The causality section replaces
every token after a split position by random ids and reports the change of the prefix next-token log-probabilities
next to a batch-composition control (the same sequence scored as row 0 of a two-row batch), because this MoE's bf16
forward amplifies any rounding difference into O(1) log-prob changes at some positions; causality itself is shown
per position-mixing component in fp32 (sparse attention against the transformers reference, GDN kernel, conv).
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

    # ---- causality. Full-model perturbation statistics are dominated by numerical chaos: this MoE's bf16 forward is
    # bit-deterministic for a given batch, but any change of batch composition -- even scoring the same sequence twice in
    # one batch -- changes the grouped-GEMM tiling, and the rounding differences flip expert choices and move next-token
    # log-probabilities by O(1) nats at some positions (vLLM behaves the same between its own prefill paths). Replacing
    # the tokens after a split therefore changes prefix statistics even in a causal model. The test reports the
    # suffix-perturbation effect on the prefix next to the batch-composition control (the unchanged sequence as row 0 of a
    # [clean, clean] batch versus alone): a leak would make the former systematically larger. Causality itself is
    # established per position-mixing component in fp32 below (unit tests), where the floor is exactly zero.
    def prefix_logprobs(h: torch.Tensor, ids_: torch.Tensor, upto: int) -> torch.Tensor:
        """log p(ids[t+1] | <= t) for t < upto, float32, computed in chunks."""
        W = model.lm_head.weight
        outs = []
        for s0 in range(0, upto, 512):
            s1 = min(upto, s0 + 512)
            logits = (h[s0:s1].to(W.dtype) @ W.T).float()
            lp = torch.log_softmax(logits, dim=-1)
            outs.append(lp.gather(1, ids_[s0 + 1 : s1 + 1].unsqueeze(1)).squeeze(1))
        return torch.cat(outs)

    def _hid(x: torch.Tensor, d: int) -> torch.Tensor:
        return model.forward(x, num_passes=d, return_logits=False).last_hidden_state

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
                ha = _hid(ids.unsqueeze(0), d)[0]
                hb = _hid(ids.unsqueeze(0), d)[0]                       # same input again: determinism
                hp = _hid(pert.unsqueeze(0), d)[0]                      # suffix replaced
                hc = _hid(torch.stack([ids, ids]), d)[0] if L <= 4096 else None   # batch-composition control
                lpa, lpb, lpp = (prefix_logprobs(h, ids, j) for h in (ha, hb, hp))
                fa, fp = ha.float(), hp.float()
                r = {
                    "deterministic": bool(torch.equal(ha, hb)),
                    "hidden_prefix_perturbed": float((fa[: j + 1] - fp[: j + 1]).abs().max().item()),
                    "hidden_after_split_perturbed": float((fa[j + 1 :] - fp[j + 1 :]).abs().max().item()) if j + 1 < L else 0.0,
                    "hidden_abs_max": float(fa.abs().max().item()),
                    "logprob_prefix_perturbed_max": float((lpa - lpp).abs().max().item()),
                    "logprob_prefix_perturbed_mean_abs": float((lpa - lpp).abs().mean().item()),
                    "nll_prefix_clean": float(-lpa.mean().item()),
                    "nll_prefix_perturbed": float(-lpp.mean().item()),
                    "prefix_tokens": int(lpa.numel()),
                }
                if hc is not None:
                    lpc = prefix_logprobs(hc, ids, j)
                    r.update({
                        "hidden_prefix_control": float((fa[: j + 1] - hc.float()[: j + 1]).abs().max().item()),
                        "logprob_prefix_control_max": float((lpa - lpc).abs().max().item()),
                        "logprob_prefix_control_mean_abs": float((lpa - lpc).abs().mean().item()),
                        "nll_prefix_control": float(-lpc.mean().item()),
                    })
                rec[f"t{d}"] = r
            caus.append(rec)
            log(f"causality item {it['i']} (split {j}/{L}): " + json.dumps({k: {m: round(x, 6) if isinstance(x, float) else x for m, x in v.items()} for k, v in rec.items() if k.startswith("t")}))

    # ---- component unit tests in fp32 (floor exactly zero): the position-mixing modules of the trainer's forward.
    unit = {"qsa": [], "gdn_kernel": None, "conv": None}
    with torch.inference_mode():
        import copy

        from looped_qwen_next.h200_kernels import patched_qwen4_attention_forward
        from transformers.models.qwen4_exp.modeling_qwen4_exp import causal_conv1d_fn, torch_chunk_gated_delta_rule

        gen = torch.Generator(device=device).manual_seed(0)
        S, jj = 1024, 600
        for lid in [l for l in (3, 7, 11) if l < model.loop_cfg.core_start]:   # prelude QSA layers: plain modules, loaded here
            layer = model.text_model.layers[lid]
            if getattr(layer, "layer_type", "") != "indexed_attention":
                continue
            attn = copy.deepcopy(layer.self_attn).float()
            x = torch.randn(1, S, attn.config.hidden_size, device=device, dtype=torch.float32, generator=gen)
            pos = tuple(p.float() for p in model._compute_position_embeddings(x, None))
            xp = x.clone()
            xp[:, jj + 1 :] = torch.randn(xp[:, jj + 1 :].shape, device=device, dtype=torch.float32, generator=gen)
            ref = copy.deepcopy(attn)
            ref.config = copy.deepcopy(attn.config)
            ref.config._attn_implementation = "sdpa"
            mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=device))[None, None]
            o_p = patched_qwen4_attention_forward(attn, x, pos)[0][0]
            o_pp = patched_qwen4_attention_forward(attn, xp, pos)[0][0]
            o_r = ref(x, pos, mask, None)[0][0]
            o_rp = ref(xp, pos, mask, None)[0][0]
            unit["qsa"].append({
                "layer": lid, "seq_len": S, "split": jj, "attn_implementation_reference": "sdpa",
                "patched_vs_reference_max_abs_diff": float((o_p - o_r).abs().max().item()),
                "output_mean_abs": float(o_r.abs().mean().item()),
                "patched_prefix_change_max": float((o_p[: jj + 1] - o_pp[: jj + 1]).abs().max().item()),
                "reference_prefix_change_max": float((o_r[: jj + 1] - o_rp[: jj + 1]).abs().max().item()),
                "after_split_change": float((o_p[jj + 1 :] - o_pp[jj + 1 :]).abs().max().item()),
            })
            del attn, ref
        gdn = model.text_model.layers[0].linear_attn
        H, Dk, Dv = int(gdn.num_v_heads), int(gdn.head_k_dim), int(gdn.head_v_dim)
        q = torch.randn(1, S, H, Dk, device=device, dtype=torch.bfloat16, generator=gen)
        k = torch.randn(1, S, H, Dk, device=device, dtype=torch.bfloat16, generator=gen)
        v = torch.randn(1, S, H, Dv, device=device, dtype=torch.bfloat16, generator=gen)
        g = -torch.rand(1, S, H, device=device, dtype=torch.float32, generator=gen) * 0.1
        beta = torch.rand(1, S, H, device=device, dtype=torch.bfloat16, generator=gen)
        qn = (q.float() * torch.rsqrt((q.float() ** 2).sum(-1, keepdim=True) + 1e-6)).to(q.dtype)
        kn = (k.float() * torch.rsqrt((k.float() ** 2).sum(-1, keepdim=True) + 1e-6)).to(k.dtype)
        q2, k2, v2, g2, b2 = (t.clone() for t in (qn, kn, v, g, beta))
        for t in (q2, k2, v2):
            t[:, jj + 1 :] = torch.randn(t[:, jj + 1 :].shape, device=device, dtype=t.dtype, generator=gen)
        for t in (q2, k2):  # the model feeds l2-normalised q/k; un-normalised replacements overflow the state (NaN suffix)
            t[:, jj + 1 :] = (t[:, jj + 1 :].float() * torch.rsqrt((t[:, jj + 1 :].float() ** 2).sum(-1, keepdim=True) + 1e-6)).to(t.dtype)
        g2[:, jj + 1 :] = -torch.rand(g2[:, jj + 1 :].shape, device=device, dtype=torch.float32, generator=gen) * 0.1
        b2[:, jj + 1 :] = torch.rand(b2[:, jj + 1 :].shape, device=device, dtype=torch.bfloat16, generator=gen)
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_rule

            o1, _ = fla_rule(qn, kn, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
            o2, _ = fla_rule(q2, k2, v2, g=g2, beta=b2, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
            # transformers decorates torch_chunk_gated_delta_rule with use_kernel_func_from_hub_with_fallback, which
            # dispatches to the fla kernel whenever fla is importable; the pure-torch reference is the wrapped function.
            torch_ref = getattr(torch_chunk_gated_delta_rule, "__wrapped__", None)
            pure_torch = torch_ref is not None
            if torch_ref is None:
                torch_ref = torch_chunk_gated_delta_rule
            r1, _ = torch_ref(qn, kn, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
            r2, _ = torch_ref(q2, k2, v2, g=g2, beta=b2, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
            unit["gdn_kernel"] = {
                "kernel": "fla.ops.gated_delta_rule.chunk_gated_delta_rule", "seq_len": S, "split": jj,
                "reference": "transformers torch_chunk_gated_delta_rule" + (".__wrapped__ (pure torch)" if pure_torch else " (dispatcher; NOT pure torch)"),
                "reference_is_pure_torch": pure_torch,
                "prefix_change_max": float((o1.float()[:, : jj + 1] - o2.float()[:, : jj + 1]).abs().max().item()),
                "reference_prefix_change_max": float((r1.float()[:, : jj + 1] - r2.float()[:, : jj + 1]).abs().max().item()),
                "after_split_change": float((o1.float()[:, jj + 1 :] - o2.float()[:, jj + 1 :]).abs().max().item()),
                "fla_vs_torch_reference_max_abs_diff": float((o1.float() - r1.float()).abs().max().item()),
                "output_mean_abs": float(o1.float().abs().mean().item()),
            }
        except Exception as e:  # noqa: BLE001
            unit["gdn_kernel"] = {"error": repr(e)}
        xc = torch.randn(1, gdn.conv1d.weight.shape[0], S, device=device, dtype=torch.bfloat16, generator=gen)
        xcp = xc.clone()
        xcp[..., jj + 1 :] = torch.randn(xcp[..., jj + 1 :].shape, device=device, dtype=torch.bfloat16, generator=gen)
        w = gdn.conv1d.weight.squeeze(1)
        c1 = causal_conv1d_fn(xc, w, gdn.conv1d.bias, activation=gdn.activation)
        c2 = causal_conv1d_fn(xcp, w, gdn.conv1d.bias, activation=gdn.activation)
        unit["conv"] = {"kernel_width": int(w.shape[-1]), "seq_len": S, "split": jj,
                        "prefix_change_max": float((c1.float()[..., : jj + 1] - c2.float()[..., : jj + 1]).abs().max().item())}
    log("unit tests: " + json.dumps(unit))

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
        "unit_tests": unit,
        "items": items,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out) + "\n")
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
