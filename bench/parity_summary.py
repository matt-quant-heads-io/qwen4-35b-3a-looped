#!/usr/bin/env python3
"""Join the two halves of the trainer / serving parity probe into one table.

  /opt/vllm/bin/python bench/parity_summary.py --torch /dev/shm/bench/parity/torch_loop_t3.json \\
      --vllm /dev/shm/bench/parity/vllm_stock.json /dev/shm/bench/parity/vllm_loop_t3.json \\
      --out /dev/shm/bench/parity/summary_loop_t3.json

For every vLLM arm the token-weighted held-out NLL is compared with the trainer's live forward (prelude recomputed, what
a server does) and with its anchor forward (the trainer's own val metric) at the arm's depth; per-item differences
(mean / max absolute) and the causality test are reported. Stock arms (mode `stock`, or `passes` 1) compare against
the trainer's T = 1 path, which is the unmodified base model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torch", required=True, help="bench/parity_probe_torch.py output")
    ap.add_argument("--vllm", nargs="+", required=True, help="bench/parity_probe_vllm.py outputs scored on that items file")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tj = json.loads(Path(args.torch).read_text())
    titems = {it["i"]: it for it in tj["items"]}
    rows = []
    lines = ["| arm | depth | tokens | trainer anchor fwd | trainer live fwd | vLLM plugin | live − vLLM | mean abs per-item | max abs per-item |", "|---|---|---|---|---|---|---|---|---|"]
    for vf in args.vllm:
        vj = json.loads(Path(vf).read_text())
        if vj.get("items_file") and Path(vj["items_file"]).resolve() != Path(args.torch).resolve():
            print(f"[parity-summary] WARNING: {vf} was scored on {vj['items_file']}, not {args.torch}")
        for tag, res in vj["results"].items():
            arm = res["arm"]
            d = 1 if arm["mode"] == "stock" else int(arm["passes"])
            ka, kl = f"nll_anchor_t{d}", f"nll_live_t{d}"
            diffs = []
            for per in res["items"]:
                ti = titems[per["i"]]
                if kl in ti:
                    diffs.append(per["nll"] - ti[kl])
            tr_anchor = tj["summary"].get(ka)
            tr_live = tj["summary"].get(kl)
            v = res["nll_token_weighted"]
            row = {
                "arm": tag, "mode": arm["mode"], "depth": d, "ckpt": arm["ckpt"], "tokens": res["tokens"],
                "trainer_anchor_nll": tr_anchor, "trainer_live_nll": tr_live, "vllm_nll": v,
                "live_minus_vllm": (round(tr_live - v, 5) if tr_live is not None else None),
                "anchor_minus_vllm": (round(tr_anchor - v, 5) if tr_anchor is not None else None),
                "per_item_mean_abs_diff": (round(sum(abs(x) for x in diffs) / len(diffs), 5) if diffs else None),
                "per_item_max_abs_diff": (round(max(abs(x) for x in diffs), 5) if diffs else None),
                "items": len(diffs),
            }
            rows.append(row)
            lines.append(
                f"| {tag} | {d} | {res['tokens']} | {tr_anchor} | {tr_live} | {v} | {row['live_minus_vllm']} | "
                f"{row['per_item_mean_abs_diff']} | {row['per_item_max_abs_diff']} |"
            )
    caus = tj.get("causality", [])
    caus_summary = {}
    for rec in caus:
        for k, v in rec.items():
            if k.startswith("t") and isinstance(v, dict):
                c = caus_summary.setdefault(k, {"max_prefix_abs_diff": 0.0, "min_after_split_abs_diff": float("inf"), "items": 0})
                c["max_prefix_abs_diff"] = max(c["max_prefix_abs_diff"], v["max_abs_diff_at_or_before_split"])
                c["min_after_split_abs_diff"] = min(c["min_after_split_abs_diff"], v["max_abs_diff_after_split"])
                c["items"] += 1
    out = {
        "torch_file": args.torch, "vllm_files": args.vllm, "ckpt": tj["ckpt"], "ckpt_sha256": tj["ckpt_sha256"],
        "trainer_summary": tj["summary"], "rows": rows, "causality": caus_summary, "markdown": "\n".join(lines),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(lines))
    print("causality:", json.dumps(caus_summary))
    print(f"[parity-summary] wrote {args.out}")


if __name__ == "__main__":
    main()
