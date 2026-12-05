"""Localize the non-causal dependence seen in the trainer's live forward (parity probe, ref adapter): for one val
item, replace single tokens after the split (j+1, j+2, ...) or the whole suffix and report WHICH prefix positions'
hidden states / next-token log-probs change; also compare the full forward with a prefix-only forward, and the
whole-suffix case at T=2 and T=3. Run from main with the trainer venv and PYTHONPATH=third_party/loopedqwen_next/src."""
import json
import random
import sys
from pathlib import Path

import torch

MODEL = "/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"
CKPT = "/dev/shm/hf/ref_adapter/ckpt_best_alesha_v3.safetensors"


def main() -> None:
    from looped_qwen_next.anchor_store import load_qwen4_fp8_causal_lm_selective
    from looped_qwen_next.model import LoopedQwen4Exp

    item_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    it = json.loads(Path("/dev/shm/bench/parity/torch_ref.json").read_text())["items"][item_idx]
    device = torch.device("cuda")
    base = load_qwen4_fp8_causal_lm_selective(MODEL, mode="full_text", core_start=12, compute_dtype=torch.bfloat16,
                                              device=device, ple_device=torch.device("cpu"), pin_layers="all")
    model = LoopedQwen4Exp.from_checkpoint(base, CKPT, verify_sha256=True)
    model.eval()
    ids = torch.tensor(it["ids"], device=device)
    L, plen = len(ids), int(it["prompt_len"])
    j = plen + (L - plen) // 2
    print(f"item {item_idx}: L={L} prompt_len={plen} split j={j}", flush=True)

    def run(x, d=1):
        with torch.inference_mode():
            h = model.forward(x.unsqueeze(0), num_passes=d, return_logits=False).last_hidden_state[0]
            W = model.lm_head.weight
            lp = []
            for s0 in range(0, len(x) - 1, 512):
                s1 = min(len(x) - 1, s0 + 512)
                logits = (h[s0:s1].to(W.dtype) @ W.T).float()
                lp.append(torch.log_softmax(logits, -1).gather(1, x[s0 + 1 : s1 + 1].unsqueeze(1)).squeeze(1))
            return h.float(), torch.cat(lp)

    def describe(name, h, lp, h_ref, lp_ref, upto_h, upto_lp):
        dh = (h[:upto_h] - h_ref[:upto_h]).abs().max(dim=1).values
        dlp = (lp[:upto_lp] - lp_ref[:upto_lp]).abs()
        ph = torch.nonzero(dh > 1e-6).flatten().tolist()
        pl = torch.nonzero(dlp > 1e-6).flatten().tolist()
        print(f"[{name}] hidden<= {upto_h - 1}: {len(ph)} positions changed, first {ph[:6]}, last {ph[-6:]}, max {dh.max().item():.4g} at {int(dh.argmax())} | "
              f"logprob< {upto_lp}: {len(pl)} positions changed, first {pl[:6]}, last {pl[-6:]}, max {dlp.max().item():.4g} at {int(dlp.argmax())}", flush=True)

    h0, lp0 = run(ids)
    rng = random.Random(7)
    for k in (1, 2, 3, 4, 8, 64, 200):
        if j + k < L:
            x = ids.clone()
            x[j + k] = rng.randrange(1000, 100000)
            h, lp = run(x)
            describe(f"T=1 single token at j+{k}", h, lp, h0, lp0, j + 1, j)
    x = ids.clone()
    for t in range(j + 1, L):
        x[t] = rng.randrange(1000, 100000)
    h, lp = run(x)
    describe("T=1 whole suffix", h, lp, h0, lp0, j + 1, j)
    hp, lpp = run(ids[: j + 1])
    describe("T=1 prefix-only forward vs full", hp, lpp, h0, lp0, j + 1, j)
    for d in (2, 3):
        hd, lpd = run(ids, d)
        hx, lpx = run(x, d)
        describe(f"T={d} whole suffix", hx, lpx, hd, lpd, j + 1, j)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
