#!/usr/bin/env python3
"""Serving-side half of the PyTorch-trainer vs vLLM-plugin parity probe (run with /opt/vllm/bin/python).

Scores the token sequences dumped by bench/parity_probe_torch.py through the benchmark engine
(bench/common.py build_engine: the same plugin, settings and adapter hot-swap the benchmarks use) with
teacher forcing: `prompt_logprobs` gives the log-probability of every actual token, so the held-out NLL over
the supervised span (positions prompt_len .. L-1) is directly comparable with the trainer's held-out NLL
(metrics.jsonl / ckpt_best sidecar). One topology per run (stock / looped T).

  CUDA_VISIBLE_DEVICES=1 /opt/vllm/bin/python bench/parity_probe_vllm.py --items /dev/shm/bench/parity/torch_loop_t2.json \
      --arms "loop_t2|looped|2|<ckpt>" --out /dev/shm/bench/parity/vllm_loop_t2.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_MODEL, activate_arm, build_engine, parse_arms  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--items", required=True, help="bench/parity_probe_torch.py output (its `items` carry ids + prompt_len)")
    ap.add_argument("--arms", nargs="+", required=True, help="tag|mode|passes|ckpt (one topology per run)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    args = ap.parse_args()

    arms = parse_arms(args.arms)
    items = json.loads(Path(args.items).read_text())["items"]
    max_len = max(it["L"] for it in items) + 16
    llm, tok = build_engine(args.model, arms, max_model_len=max(4096, max_len), max_num_seqs=8, gpu_mem=args.gpu_mem)
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0, skip_special_tokens=False)
    results = {}
    for arm in arms:
        activate_arm(llm, arm)
        t0 = time.time()
        outs = llm.generate([TokensPrompt(prompt_token_ids=list(it["ids"])) for it in items], sp)
        per = []
        tot_nll = 0.0
        tot_tok = 0
        for it, o in zip(items, outs):
            plp = o.prompt_logprobs
            ids = it["ids"]
            plen = it["prompt_len"]
            assert plp is not None and len(plp) == len(ids), f"prompt_logprobs length {len(plp) if plp else None} != {len(ids)}"
            nlls = []
            for t in range(plen, len(ids)):
                d = plp[t]
                assert d is not None and ids[t] in d, f"no logprob for position {t}"
                nlls.append(-float(d[ids[t]].logprob))
            per.append({"i": it["i"], "n_tokens": len(nlls), "nll": sum(nlls) / len(nlls), "nll_sum": sum(nlls), "trainer_live": {k: it[k] for k in ("nll_d1", "nll_t2", "nll_t3")}})
            tot_nll += sum(nlls)
            tot_tok += len(nlls)
        results[arm.tag] = {
            "arm": {"tag": arm.tag, "mode": arm.mode, "passes": arm.passes, "ckpt": arm.ckpt, "base": arm.base, "kv_cache_dtype": arm.kv}, "tokens": tot_tok,
            "nll_token_weighted": round(tot_nll / tot_tok, 5), "items": per, "seconds": round(time.time() - t0, 1),
        }
        print(f"[parity-vllm] {arm.tag}: token-weighted NLL {tot_nll / tot_tok:.5f} over {tot_tok} tokens ({len(items)} items)", flush=True)
    out = {"side": "vllm_plugin", "model": arms[0].model_dir, "base": arms[0].base, "kv_cache_dtype": arms[0].kv, "items_file": args.items, "results": results}   # the served checkpoint (base=fp8 arms are served from FP8_MODEL, not --model)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"[parity-vllm] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
