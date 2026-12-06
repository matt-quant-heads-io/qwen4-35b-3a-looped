#!/usr/bin/env python3
"""Write the Hugging Face model card (README.md) for the open-channel loop adapters.

  /opt/vllm/bin/python scripts/study/hf_model_card.py --stage results/adapters_study/_hf_stage \\
      --results results/RESULTS.md --protocol results/PROTOCOL_adapter_study.md [--repo Msip/Looped-Qwen4-35B-A3B]

The card is assembled only from artefacts: the "Arms", "Headline table" and "Benchmarks deliberately not run" sections of
results/RESULTS.md (copied verbatim; the headline section is the published comparison: against Qwen's published figures on the model card's benchmarks this study ran, and the strict six-suite table; every measured cell this study's own, its chart paths rewritten to results/), the adapters' `ckpt_best_alesha_v3.json` sidecars (selected step, held-out NLLs), the
launch records (trainer command), and the SHA-256 of every file in the staging directory.  Nothing is typed in by hand, so
the card cannot disagree with RESULTS.md.  A missing section stops the script unless --allow-incomplete is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

TRAINER = "jasontitus/loopedqwen-next"
PLUGIN = "jasontitus/loopedqwen (vllm_looped_qwen38)"
BASE = "Qwen/Qwen4-35B-A3B"


def section(md: str, title: str) -> str | None:
    """Return the body of the `## <title>` section (up to the next `## `), or None."""
    m = re.search(rf"^## {re.escape(title)}[^\n]*\n(.*?)(?=^## |\Z)", md, re.S | re.M)
    return m.group(1).strip() if m else None


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev(cwd: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def human(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} kB"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, help="staging directory mirroring the repo layout (loop_t2/, loop_t3/, results/)")
    ap.add_argument("--results", default="results/RESULTS.md")
    ap.add_argument("--protocol", default="results/PROTOCOL_adapter_study.md")
    ap.add_argument("--repo", default="Msip/Looped-Qwen4-35B-A3B")
    ap.add_argument("--license", default="apache-2.0", help="SPDX id for the front matter (the base model is Apache-2.0)")
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()

    stage = Path(args.stage)
    results_md = Path(args.results).read_text(encoding="utf-8") if Path(args.results).is_file() else ""
    missing = []
    parts = {}
    for title in ("Arms", "Headline table", "Benchmarks deliberately not run"):
        body = section(results_md, title)
        if body is None:
            missing.append(title)
        parts[title] = body or f"_(section `{title}` of results/RESULTS.md not available when this card was written)_"
    if missing and not args.allow_incomplete:
        sys.exit(f"[card] results/RESULTS.md lacks the section(s) {missing}; run scripts/make_results.py first or pass --allow-incomplete")
    if re.search(r"\|\s*pending\s*\|", parts["Headline table"]) and not args.allow_incomplete:   # a pending cell, not the word in the notes
        sys.exit("[card] the headline table still has pending cells (an arm of the published comparison has not been measured or re-scored: a Terminal-Bench or DeepSWE run "
                 "or a strict re-scoring still to come); finish the runs, run scripts/study/strict_rescore.sh and scripts/make_results.py, or pass --allow-incomplete")

    adapters = []
    for T in (2, 3):
        d = stage / f"loop_t{T}"
        side = d / "ckpt_best_alesha_v3.json"
        if not side.is_file():
            missing.append(f"loop_t{T} sidecar")
            continue
        sj = json.loads(side.read_text())
        v = sj.get("val") or {}
        launch = (d / "launch_command.txt").read_text().strip().splitlines() if (d / "launch_command.txt").is_file() else []
        adapters.append({
            "T": T, "step": sj.get("step"), "nll_base": v.get("nll_base_t1"), "nll_own": v.get(f"nll_t{T}"),
            "gain": v.get(f"loop_gain_t{T}"), "tensors": sj.get("num_tensors"), "params": sj.get("num_parameters"),
            "loop_config": sj.get("loop_config"), "launch_header": launch[0] if launch else "",
            "command": "\n".join(launch[1:]) if len(launch) > 1 else "",
        })
    if len(adapters) < 2 and not args.allow_incomplete:
        sys.exit(f"[card] adapter sidecars missing in {stage}: {missing}")

    files = sorted(p for p in stage.rglob("*") if p.is_file() and p.name != "README.md")
    file_rows = [f"| `{p.relative_to(stage)}` | {human(p.stat().st_size)} | `{sha256(p)}` |" for p in files]

    lc = adapters[0]["loop_config"] if adapters else {}
    mixers = lc.get("mixer_layers") if isinstance(lc, dict) else None
    rev = git_rev(Path(__file__).resolve().parents[2])

    fm = "\n".join([
        "---", f"license: {args.license}", "base_model:", f"  - {BASE}", "library_name: safetensors", "pipeline_tag: text-generation",
        "tags:", "  - looped-transformer", "  - recurrent-depth", "  - qwen4", "  - qwen4-moe", "  - vllm", "  - adapter", "---", "",
    ])
    md = [fm]
    md.append(f"# Looped-Qwen4-35B-A3B: open-channel loop adapters (T=2 and T=3)\n")
    md.append(
        f"Two small adapters that let `{BASE}` run its core layers (L12..27) two or three times per token. Each adapter was "
        f"trained **at one loop depth only** and is served at that depth: `loop_t2/` for `T=2`, `loop_t3/` for `T=3`. They are "
        f"\"open-channel, Phase A\" adapters (the vendored trainer's frozen-LoRA phase): the only "
        f"trained tensors are the 4-stream HyperConnection workspace entry and the cross-pass mixers at the sparse-attention "
        f"boundaries (mixer layers {mixers}); every LoRA matrix is exactly zero, so at `T=1` the adapter is the stock network. "
        f"Training data was self-distilled from the stock model (no teacher LLM), so any gain is attributable to the loop alone.\n"
    )
    md.append("The full study (protocol, deviations, parity and causality evidence, raw summaries) is in `results/` of this repo; "
              f"`results/RESULTS.md` is the authoritative results document and `results/PROTOCOL_adapter_study.md` the pre-registered protocol.\n")
    md.append("## Arms\n\n" + parts["Arms"] + "\n")
    md.append("## Headline results\n\n" + parts["Headline table"].replace("](chart", "](results/chart") + "\n")   # the section embeds both charts
    md.append("## Adapters\n")
    md.append("| adapter | served depth | selected step | held-out NLL, stock T=1 | held-out NLL at own depth | loop gain | tensors / parameters |")
    md.append("|---|---|---|---|---|---|---|")
    for a in adapters:
        md.append(f"| `loop_t{a['T']}/ckpt_best_alesha_v3.safetensors` | T={a['T']} | {a['step']} | {a['nll_base']:.5f} | {a['nll_own']:.5f} | "
                  f"{a['gain']:+.5f} | {a['tensors']} / {a['params']:,} |")
    md.append("\nHeld-out NLL is nats per supervised token on the 48 validation rows (the trainer's own metric, `ckpt_best` selected on it at the arm's "
              "own depth). `ckpt_best.safetensors` is the same checkpoint in the trainer's canonical format; `metrics.jsonl` holds every "
              "training step and `launch_command.txt` the exact trainer invocation.\n")
    md.append("## Serving with vLLM\n")
    md.append(f"The adapters load through the `vllm_looped_qwen38` plugin of `{PLUGIN}` (entry point `vllm.general_plugins`). The benchmark "
              "arms were served with exactly these settings (the base model is the BF16 `Qwen/Qwen4-35B-A3B` snapshot):\n")
    md.append("```bash\n"
              "# T=3 arm; use loop_t2 and VLLM_LOOPED_NUM_PASSES=2 for the T=2 arm. No LoopCD (CD_OMEGA=0.0): what was trained.\n"
              "hf download " + args.repo + " --include 'loop_t3/*' --local-dir ./looped\n"
              "VLLM_LOOPED_CKPT=./looped/loop_t3/ckpt_best_alesha_v3.safetensors VLLM_LOOPED_NUM_PASSES=3 \\\n"
              "VLLM_LOOPED_CD_OMEGA=0.0 VLLM_LOOPED_NO_AUTO_DOWNLOAD=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \\\n"
              f"vllm serve {BASE} --trust-remote-code --tokenizer-mode qwen4 --seed 0 \\\n"
              "  --hf-overrides '{\"architectures\":[\"LoopedQwen4MoeForCausalLM\"]}' \\\n"
              "  --max-model-len 65536 --max-num-seqs 32 --gpu-memory-utilization 0.90 --disable-prefix-caching \\\n"
              "  --compilation-config '{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}' \\\n"
              "  --additional-config '{\"gdn_prefill_backend\":\"triton\"}' --attention-config '{\"indexer_kv_dtype\":\"fp8\"}' \\\n"
              "  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4\n"
              "```\n")
    md.append("The server log must report `Loaded ... adapters from ckpt_best_alesha_v3.safetensors (T=3, control_t1=False, mode=gated_workspace, "
              "delta_rms=True, ...)`. Sampling in the study followed the model's `generation_config.json`.\n")
    md.append("## Training\n")
    for a in adapters:
        md.append(f"**T={a['T']}** ({a['launch_header'].lstrip('# ')}):\n\n```\n{a['command']}\n```\n")
    md.append(f"Trainer: `{TRAINER}` `scripts/train_fp8_sft.py` (vendored in the study repo as `third_party/loopedqwen_next`, with a local "
              "`--select-depth` option so that `ckpt_best` and the budget guard use the arm's own depth). Both arms share every "
              "hyper-parameter except `--train-passes` / `--select-depth`.\n")
    md.append("## Benchmarks deliberately not run\n\n" + parts["Benchmarks deliberately not run"] + "\n")
    md.append("## Files\n\n| path | size | SHA-256 |\n|---|---|---|\n" + "\n".join(file_rows) + "\n")
    md.append(f"## Provenance\n\nStudy repository commit `{rev}`; results generated by `scripts/make_results.py`, protocol filled by "
              "`scripts/fill_protocol.py`, this card by `scripts/study/hf_model_card.py`. Base model and sampling: "
              f"`{BASE}` BF16 release. Adapters are the `ckpt_best` checkpoints selected on held-out NLL at the arm's own depth.\n")
    out = stage / "README.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"[card] wrote {out} ({out.stat().st_size:,} bytes); sections missing: {missing or 'none'}")


if __name__ == "__main__":
    main()
