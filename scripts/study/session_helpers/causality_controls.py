"""Two controls inside the trainer's model:
 A. batch composition: the clean sequence scored alone (B=1) vs as row 0 of a 2-row batch whose row 1 is the
    perturbed sequence (no attention / recurrence crosses rows: any change in row 0 is numerical, from the MoE
    grouped GEMMs seeing a different token set) -- the noise-chaos floor the perturbation test must be read against;
 B. the sparse-attention module in isolation (layer 3, fp32, random input, S=1024 -> block-sparse path):
    patched_qwen4_attention_forward vs the transformers reference forward with a causal mask, and the causality
    of each under suffix perturbation.
Run from main with the trainer venv and PYTHONPATH=third_party/loopedqwen_next/src."""
import copy
import json
import random
import sys

import torch

MODEL = "/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"
CKPT = "/dev/shm/hf/ref_adapter/ckpt_best_alesha_v3.safetensors"


def main() -> None:
    from looped_qwen_next.anchor_store import load_qwen4_fp8_causal_lm_selective
    from looped_qwen_next.h200_kernels import patched_qwen4_attention_forward
    from looped_qwen_next.model import LoopedQwen4Exp

    it = json.loads(open("/dev/shm/bench/parity/torch_ref.json").read())["items"][0]
    device = torch.device("cuda")
    base = load_qwen4_fp8_causal_lm_selective(MODEL, mode="full_text", core_start=12, compute_dtype=torch.bfloat16,
                                              device=device, ple_device=torch.device("cpu"), pin_layers="all")
    model = LoopedQwen4Exp.from_checkpoint(base, CKPT, verify_sha256=True)
    model.eval()
    ids = torch.tensor(it["ids"], device=device)
    L, plen = len(ids), int(it["prompt_len"])
    j = plen + (L - plen) // 2
    rng = random.Random(7)
    pert = ids.clone()
    for t in range(j + 1, L):
        pert[t] = rng.randrange(1000, 100000)

    def lp_of(h, x, upto):
        W = model.lm_head.weight
        outs = []
        for s0 in range(0, upto, 512):
            s1 = min(upto, s0 + 512)
            logits = (h[s0:s1].to(W.dtype) @ W.T).float()
            outs.append(torch.log_softmax(logits, -1).gather(1, x[s0 + 1 : s1 + 1].unsqueeze(1)).squeeze(1))
        return torch.cat(outs)

    def describe(name, h, lp, h_ref, lp_ref, upto_h, upto_lp):
        dh = (h[:upto_h] - h_ref[:upto_h]).abs().max(dim=1).values
        dlp = (lp[:upto_lp] - lp_ref[:upto_lp]).abs()
        ph = torch.nonzero(dh > 1e-6).flatten().tolist()
        pl = torch.nonzero(dlp > 1e-6).flatten().tolist()
        print(f"[{name}] hidden<= {upto_h - 1}: {len(ph)} positions changed, max {dh.max().item():.4g} at {int(dh.argmax())} | "
              f"logprob< {upto_lp}: {len(pl)} positions changed, max {dlp.max().item():.4g} at {int(dlp.argmax())}, mean abs {dlp.mean().item():.3g}", flush=True)

    with torch.inference_mode():
        h1 = model.forward(ids.unsqueeze(0), num_passes=1, return_logits=False).last_hidden_state[0]
        lp1 = lp_of(h1, ids, j)
        hb = model.forward(torch.stack([ids, pert]), num_passes=1, return_logits=False).last_hidden_state
        describe("A: clean row 0 of [clean, perturbed] batch vs clean alone", hb[0].float(), lp_of(hb[0], ids, j), h1.float(), lp1, j + 1, j)
        describe("A: perturbed row 1 of that batch vs clean alone (prefix)", hb[1].float(), lp_of(hb[1], pert, j), h1.float(), lp1, j + 1, j)
        hc = model.forward(torch.stack([ids, ids]), num_passes=1, return_logits=False).last_hidden_state
        describe("A: clean row 0 of [clean, clean] batch vs clean alone", hc[0].float(), lp_of(hc[0], ids, j), h1.float(), lp1, j + 1, j)

    # ---- B. QSA module in isolation (fp32)
    layer = model.text_model.layers[3]
    attn = copy.deepcopy(layer.self_attn).float()
    cfg_impl = getattr(attn.config, "_attn_implementation", None)
    print(f"[B] layer 3 type {layer.layer_type}; attn implementation {cfg_impl}; indexer budget {attn.indexer.token_budget} compress {attn.indexer.compress_ratio} block_topk {attn.indexer.block_topk}", flush=True)
    torch.manual_seed(0)
    S = 1024
    x = torch.randn(1, S, attn.config.hidden_size, device=device, dtype=torch.float32)
    pos = model._compute_position_embeddings(x, None)
    pos = tuple(p.float() for p in pos)
    jj = 600
    xp = x.clone()
    xp[:, jj + 1 :] = torch.randn_like(xp[:, jj + 1 :])
    ref_cfg = copy.deepcopy(attn.config)
    ref_cfg._attn_implementation = "sdpa"
    ref = copy.deepcopy(attn)
    ref.config = ref_cfg
    ref.indexer.config = ref_cfg if hasattr(ref.indexer, "config") else None
    mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=device))[None, None]
    with torch.inference_mode():
        o_p = patched_qwen4_attention_forward(attn, x, pos)[0][0]
        o_pp = patched_qwen4_attention_forward(attn, xp, pos)[0][0]
        o_r = ref(x, pos, mask, None)[0][0]
        o_rp = ref(xp, pos, mask, None)[0][0]
    dpr = (o_p - o_r).abs()
    print(f"[B] patched vs reference (clean, fp32): max abs diff {dpr.max().item():.3g} at position {int(dpr.max(dim=1).values.argmax())}, mean abs {dpr.mean().item():.3g}, output scale {o_r.abs().mean().item():.3g}", flush=True)
    for name, a, b in (("patched", o_p, o_pp), ("reference", o_r, o_rp)):
        d = (a[: jj + 1] - b[: jj + 1]).abs().max(dim=1).values
        pl = torch.nonzero(d > 1e-6).flatten().tolist()
        print(f"[B] {name}: suffix perturbation changes {len(pl)} prefix positions (<= {jj}), max {d.max().item():.3g}, first {pl[:6]} last {pl[-6:]}; after split {(a[jj + 1:] - b[jj + 1:]).abs().max().item():.3g}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
