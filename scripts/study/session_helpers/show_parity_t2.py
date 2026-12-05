import json
for name in ("summary_loop_t2.json", "summary_ref.json"):
    s = json.load(open(f"/dev/shm/bench/parity/{name}"))
    print("=====", name, "ckpt", s["ckpt"], "sha", s["ckpt_sha256"][:16])
    for r in s["rows"]:
        print(" row:", {k: r[k] for k in ("arm", "depth", "tokens", "trainer_anchor_nll", "trainer_live_nll", "vllm_nll", "live_minus_vllm", "anchor_minus_vllm", "per_item_mean_abs_diff", "per_item_max_abs_diff", "items")})
    ts = s["trainer_summary"]
    print(" trainer_summary:", {k: ts[k] for k in sorted(ts) if k.startswith(("nll", "loop_gain", "tokens", "items"))})
    for d, c in sorted(s["causality"].items()):
        print(f" causality {d}:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in c.items()})
    u = s.get("unit_tests") or {}
    for q in u.get("qsa", []):
        print(" qsa:", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in q.items()})
    print(" gdn:", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in (u.get("gdn_kernel") or {}).items()})
    print(" conv:", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in (u.get("conv") or {}).items()})
