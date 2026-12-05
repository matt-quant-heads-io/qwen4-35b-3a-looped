#!/usr/bin/env python3
"""Fill the `{{PLACEHOLDER}}` fields of results/PROTOCOL_adapter_study.md from the run artefacts.

  /opt/vllm/bin/python scripts/fill_protocol.py [--protocol results/PROTOCOL_adapter_study.md] [--write]

Each value is read from the artefact that produced it (the self-distillation manifest, the rows / anchors summaries,
the arms' `ckpt_best_alesha_v3.json` and `metrics.jsonl`, the smoke and serving-check logs, the parity summaries).
A placeholder whose artefact is missing is left in place and reported, so the script can be re-run as the study
advances; the prose around the placeholders is never changed. Without --write it only prints the values.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

DATA = Path("/dev/shm/data/self_distill")
ANCHORS = Path("/dev/shm/data/anchors_b12")
RUNS = Path("/dev/shm/runs/adapter_study")
LOGS = Path("/dev/shm/logs/adapter_study")
PARITY = Path("/dev/shm/bench/parity")
STEPS, ACCUM, PACK, RET_FRAC = 240, 4, 8192, 0.22


def rj(p: Path):
    return json.loads(p.read_text()) if p.is_file() else None


def utc(s: str) -> str:
    return s.replace("T", " ").replace("Z", " UTC") if s else s


def gib(n: int) -> str:
    return f"{n / 1024**3:.1f} GiB"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default="results/PROTOCOL_adapter_study.md")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    vals: dict[str, str] = {}

    m = rj(DATA / "manifest.json")
    if m and m.get("rows_total") is not None:
        bm = m["rows_by_mode"]
        dom = m.get("rows_by_mode_domain", {})
        parts = []
        for mode in ("think", "direct"):
            ds = ", ".join(f"{k.split('/', 1)[1]} {v:,}" for k, v in sorted(dom.items()) if k.startswith(mode + "/"))
            if ds:
                parts.append(f"{mode}: {ds}")
        vals.update({
            "DISTILL_ROWS": f"{m['rows_total']:,}", "DISTILL_THINK": f"{bm.get('think', 0):,}", "DISTILL_DIRECT": f"{bm.get('direct', 0):,}",
            "DISTILL_DOMAINS": "; ".join(parts), "DISTILL_TOKENS": f"{m['tokens_total']:,}",
            "DISTILL_FINISHED": utc(m.get("finished_utc", "")), "DISTILL_SHA": m.get("output_sha256", ""),
        })

    rs = rj(DATA / "rows_summary.json")
    if rs:
        bb = rs["by_bucket"]
        vals.update({
            "ROWS_TOTAL": f"{rs['rows']:,}",
            "ROWS_BUCKETS": ", ".join(f"{bb.get(k, 0):,} {k}" for k in ("val", "ret", "sup")),
            "ROWS_TOKENS": f"{rs['tokens_total']:,}", "ROWS_SUP_TOKENS": f"{rs['supervised_tokens_total']:,}",
        })
        rows_file = DATA / "rows.jsonl"
        if rows_file.is_file():
            sup_tokens = sum(len(json.loads(l)["input_ids"]) for l in open(rows_file) if json.loads(l)["bucket"] == "sup")
            if sup_tokens:
                vals["EPOCHS"] = f"≈ {STEPS * ACCUM * PACK * (1 - RET_FRAC) / sup_tokens:.1f}"

    an = rj(DATA / "anchors_summary.json")
    if an:
        vals.update({"ANCHOR_ENTRIES": f"{an['entries']:,}", "ANCHOR_BYTES": gib(int(an["bytes"]))})

    tensors = params = None
    trained = []
    for T in (2, 3):
        d = RUNS / f"loop_t{T}"
        side = rj(d / "ckpt_best_alesha_v3.json")
        metrics = d / "metrics.jsonl"
        if not (side and metrics.is_file()):
            continue
        rows = [json.loads(l) for l in open(metrics) if l.strip()]
        steps_done = max(int(r.get("step", 0)) for r in rows) if rows else 0
        v = side.get("val") or {}
        k = f"nll_t{T}"
        base = v.get("nll_base_t1")
        best = v.get(k)
        gain = v.get(f"loop_gain_t{T}")
        r60 = next((r for r in rows if int(r.get("step", -1)) == 60 and f"loop_gain_t{T}" in r), None)
        if r60 is not None:
            vals[f"GUARD_T{T}"] = f"T={T}: loop_gain_t{T} = {r60[f'loop_gain_t{T}']:+.5f} at step 60"
        last = next((r for r in reversed(rows) if k in r), None)
        launch = d / "launch_command.txt"
        final = d / "ckpt_final_alesha_v3.safetensors"
        dur = ""
        if launch.is_file() and final.is_file():
            secs = final.stat().st_mtime - launch.stat().st_mtime
            dur = f" in {int(secs // 3600)} h {int(secs % 3600 // 60)} min"
        gpu = ""
        if launch.is_file():
            mm = re.search(r"GPU (\d+)", launch.read_text())
            gpu = f" on GPU {mm.group(1)}" if mm else ""
        vals[f"TRAIN_T{T}_SUMMARY"] = (
            f"**T={T} arm**: {steps_done} steps{dur}{gpu}; held-out NLL (nats/token) base T=1 {base:.5f} → {k} {best:.5f} at the selected "
            f"step {side.get('step')} (loop gain {gain:+.5f}); {k} at step {last.get('step') if last else '?'} = {last.get(k) if last else float('nan'):.5f}."
        )
        tensors, params = side.get("num_tensors"), side.get("num_parameters")
        try:
            import torch
            from safetensors.torch import load_file

            sd = load_file(str(d / "ckpt_best_alesha_v3.safetensors"))
            nz = sum(int((t != 0).sum().item()) for t in sd.values())
            nz_t = sum(1 for t in sd.values() if bool((t != 0).any().item()))
            trained.append((T, nz, nz_t))
        except Exception as e:  # noqa: BLE001
            print(f"[fill] non-zero count for T={T} skipped: {e}")
    if tensors is not None:
        vals["ADAPTER_TENSORS"] = f"{tensors:,}"
        vals["ADAPTER_PARAMS"] = f"{params:,}"
    if trained:
        vals["ADAPTER_TRAINED_PARAMS"] = " / ".join(f"{nz:,} in {nz_t} tensors (T={T})" for T, nz, nz_t in trained)

    smoke = sorted(LOGS.glob("trainer_smoke_t*.log"))
    if smoke:
        f = smoke[-1]
        txt = f.read_text(errors="replace")
        ok = "ckpt_final" in txt and "Traceback" not in txt
        vals["SMOKE_DATE"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(f.stat().st_mtime))
        vals["SMOKE_RESULT"] = ("two steps, step-0 and per-step validation, checkpoints written; no error" if ok else "see the smoke log")

    sc = LOGS / "ref_adapter_serve_check.log"
    if sc.is_file():
        txt = sc.read_text(errors="replace")
        ans = re.findall(r"\[serve-check\] Q: (.*?) \| A: (\".*?\") \| tokens (\d+)", txt)
        load = re.search(r"Loaded \S+ adapters from \S+ \((T=\d+, [^)]*)\)", txt)
        side = rj(Path("/dev/shm/hf/ref_adapter/ckpt_best_alesha_v3.json")) or {}
        lc = side.get("loop_config") or {}
        if ans:
            vals["REF_SERVE_CHECK"] = ("greedy answers " + "; ".join(f"{q!r} → {a}" for q, a, _ in ans)
                                       + (f"; plugin load line `{load.group(1)}`" if load else "")
                                       + (f"; sidecar mixer_layers {lc.get('mixer_layers')}, mixer_source {lc.get('mixer_source')}" if lc else ""))

    sums = [rj(p) for p in sorted(PARITY.glob("summary_loop_t*.json"))]
    sums = [s for s in sums if s]
    if sums:
        tables = []
        for s in sums:
            tables.append(f"Adapter `{Path(s['ckpt']).parent.name}` (SHA-256 `{s['ckpt_sha256'][:16]}…`):\n\n" + s["markdown"])
        vals["PARITY_TABLE"] = "\n\n".join(tables)
        vals["PARITY_TOKENS"] = f"{sums[0]['trainer_summary']['tokens']:,}"
        cs = [c for s in sums for c in s["causality"].values()]
        lp_p = max(c["logprob_prefix_perturbed_max"] for c in cs); lp_pm = max(c["logprob_prefix_perturbed_mean_abs"] for c in cs)
        lp_c = max(c["logprob_prefix_control_max"] for c in cs); lp_cm = max(c["logprob_prefix_control_mean_abs"] for c in cs)
        det = all(c["deterministic"] for c in cs)
        vals["CAUSALITY_RESULT"] = (f"the next-token log-probabilities before the split by at most {lp_p:.2f} nats at a token and {lp_pm:.4f} nats per token on "
                                    f"average, against {lp_c:.2f} and {lp_cm:.4f} for the batch-composition control (the unchanged sequence scored as row 0 of a "
                                    f"two-row batch); the forward is {'bit-deterministic' if det else 'NOT deterministic'} for a fixed batch")
        us = [s.get("unit_tests") for s in sums if s.get("unit_tests")]
        if us:
            u = us[0]
            qsa = u.get("qsa") or []; gk = u.get("gdn_kernel") or {}; cv = u.get("conv") or {}
            vals["UNIT_TESTS"] = ("sparse attention (trainer path vs transformers reference, layers " + ", ".join(str(q["layer"]) for q in qsa)
                                  + f"): max abs difference {max(q['patched_vs_reference_max_abs_diff'] for q in qsa):.1e} on outputs of mean magnitude "
                                  f"{min(q['output_mean_abs'] for q in qsa):.2f}, prefix change under suffix replacement {max(q['patched_prefix_change_max'] for q in qsa):g} "
                                  f"(reference {max(q['reference_prefix_change_max'] for q in qsa):g}) while the suffix changes by {min(q['after_split_change'] for q in qsa):.3g}; "
                                  f"gated-delta-rule kernel (fla, the trainer's path) prefix change {gk.get('prefix_change_max', float('nan')):g}, pure-torch reference "
                                  f"{gk.get('reference_prefix_change_max', float('nan')):g}, fla vs {'pure-torch' if gk.get('reference_is_pure_torch') else 'DISPATCHED (not pure-torch)'} "
                                  f"reference max abs difference {gk.get('fla_vs_torch_reference_max_abs_diff', float('nan')):.2e} on outputs of mean magnitude "
                                  f"{gk.get('output_mean_abs', float('nan')):.3g}; causal conv prefix change {cv.get('prefix_change_max', float('nan')):g}")

    p = Path(args.protocol)
    text = p.read_text()
    found = sorted(set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", text)))
    filled, missing = [], []
    for k in found:
        if k in vals:
            text = text.replace("{{" + k + "}}", vals[k])
            filled.append(k)
        else:
            missing.append(k)
    for k in filled:
        print(f"[fill] {k} = {vals[k][:160]}")
    print(f"[fill] filled {len(filled)}; still open: {missing}")
    if args.write and filled:
        p.write_text(text)
        print(f"[fill] wrote {p}")


if __name__ == "__main__":
    main()
