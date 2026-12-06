#!/usr/bin/env python3
"""Batch-1 decode cost of one engine configuration -- the speed / memory part of the adapter study's Rapid-MLX ablation
(author's instruction of 2026-12-05; the post at x.com/rapidmlx/status/2128922602962104701 claims Qwen4-35B-A3B decodes 3x
slower than Qwen3.6-35B locally because of its gated residuals, its n-gram table and its sparse attention, with "31 % of
the time" in the gated residuals).  Measured here on the study's own serving stack (vLLM, one RTX PRO 6000 Blackwell):

  * tokens per second and milliseconds per generated token at batch size 1, greedy, `ignore_eos` (every run generates
    exactly the requested number of tokens): decode ms/token = (wall(prefill + D tokens) - wall(prefill + 1 token)) / D,
    paired runs, median over --repeats, for each prompt length in --prompt-tokens;
  * GPU memory: allocated / reserved after the engine start, the model's tensors by component on the GPU and on the host
    (the PLE n-gram table lives on host memory / disk in the study's engine), and the table's size on disk;
  * a kernel-time attribution of a decode run under the torch profiler (CUDA kernel activities): the trace's kernel
    durations are summed per component by kernel name -- hyper-connection gated residuals, MoE (incl. the shared expert),
    GatedDeltaNet linear attention, QSA indexer + top-k, QSA attention, PLE n-gram layer, norms, dense GEMMs (projections
    and the lm head), sampling, copies, other.  The regexes are KERNEL_CATEGORIES below; every kernel name with its summed
    time is kept in the output so the attribution can be audited or recomputed (--reattribute).

One arm = one engine = one process, with bench/common.py's study engine (the same settings as every benchmark):

    bench/decode_profile.py --arm "stock|stock|1|none" --out /dev/shm/bench/adapter_study/decode_profile
    bench/decode_profile.py --arm "abl_nople|stock|1|none|ple=off" --out ...
    bench/decode_profile.py --arm "abl_qsa8k|stock|1|none|qsa_budget=8192" --out ...
    bench/decode_profile.py --arm "loop_t2|looped|2|<ckpt>" --out ...
    bench/decode_profile.py --arm "stock|stock|1|none" --mtp 1 --tag stock_mtp1 --out ...   # speed-only row: the checkpoint's
                                                                                            # own MTP head as the draft model
    bench/decode_profile.py --reattribute <out>/decode_profile_stock.json                   # recompute the categories only

Writes <out>/decode_profile_<tag>.json (and the raw traces under <out>/traces/<tag>/).  The numbers describe this GPU and
this vLLM build; the post's numbers come from Apple silicon through MLX, so only the structure of the breakdown is
comparable, not the absolute values.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import re
import statistics
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_MODEL, ArmSpec, activate_arm, build_engine, chat_prompt, parse_arms  # noqa: E402

# (category, regex over the lower-cased kernel name); the first match wins, so the specific names come first.
KERNEL_CATEGORIES: List[Tuple[str, str]] = [
    ("hyper_connections", r"_hc_|hc_down_silu|hc_up_gate|hcupgatemix|hc down|grouped_gemma_rmsnorm|hc_combine|hc_gate_mix|hc_silu|hyper_conn"),
    ("ple_ngram", r"_ple_|ple_conv|ple_gate|ple_ngram|ngram|engram|lookup_.*embedding"),
    ("qsa_indexer_topk", r"_qsa_mqa_paged|qsa_select|cooperative_topk|persistent_topk|gvr2|gvr_2|topk_varlen|_compress_qsa|_store_qsa_rows|"
                         r"qsa_prepare|_norm_rope|_store_rotated|fused_pre_indexer|indexer"),
    ("qsa_attention", r"qsa|sparse_attn|hisparse|_sigmoid_gate_mul|_zero_partial_tail|_merge_splitk|flashinfer|fmha|flash_attn|paged_attn|"
                      r"attention"),
    ("linear_attention_gdn", r"gated_delta|delta_rule|causal_conv1d|fused_recurrent|chunk_fwd|chunk_gated|chunk_.*_fwd|fla_|gdn|l2norm|"
                             r"rmsnorm_gated|fused_gdn|sigmoid_gating|solve_tril|wy_fast|chunk_o_|chunk_h_|chunk_scaled|recompute_w_u|"
                             r"chunk_cumsum|prepare_wy"),
    ("moe", r"fused_moe|moe_|topk_softmax|grouped_topk|moe_align|silu_and_mul|moe_sum|grouped_gemm|group_gemm|fused_experts|batched_moe|"
            r"invoke_fused|expert|router|gating|topk_gating|sglang|_grouped_|deepgemm|cutlass_moe|w8a8_block|shared_expert"),
    ("norms", r"rms_norm|rmsnorm|layer_norm|layernorm|gemma_rms|fused_add_rms|norm_kernel"),
    ("dense_gemm", r"gemm|nvjet|cutlass|xmma|cublas|gemv|splitk|matmul|_mm_|sm100|sm120|sm90|ampere|bmm|dot_kernel|lmhead|lm_head"),
    ("sampling", r"sampl|argmax|softmax|topk|top_k|top_p|multinomial|gumbel|logit|penalt|repeat_|random|philox|curand|bincount|"
                 r"apply_temperature"),
    ("copies_memops", r"memcpy|memset|copy|fill_|fill|zero_|cat_|concat|gather|scatter|index_select|index_put|slice|transpose|permute|"
                      r"contiguous|clone|unrolled_elementwise|direct_copy"),
    ("rotary_embedding", r"rotary|rope"),
    ("other", r"."),
]
PARAM_CATEGORIES: List[Tuple[str, str]] = [
    ("ple_ngram", r"\.ple\.|ngram"),
    ("hyper_connections", r"hyper_connection|hc_norm|mix_weight|inject|final_mixer|\.hc\."),
    ("loop_adapter", r"workspace_entry|\.mixer\.|residual_gates|lora_|loop_"),
    ("moe_experts", r"\.experts\."),
    ("moe_router_shared", r"\.mlp\.|shared_expert|router"),
    ("linear_attention_gdn", r"linear_attn"),
    ("qsa_attention", r"self_attn|indexer"),
    ("embeddings_lm_head", r"embed_tokens|lm_head"),
    ("mtp", r"mtp"),
    ("norms", r"norm"),
    ("other", r"."),
]
FILLER = ("A thermally insulated vessel contains an ideal monatomic gas at equilibrium. A piston compresses the gas slowly, "
          "so the process is quasi-static and adiabatic; the temperature rises while entropy stays constant, and the work done "
          "on the gas equals the change of its internal energy. ")


def categorize(name: str, table: List[Tuple[str, str]]) -> str:
    low = name.lower()
    for cat, rx in table:
        if re.search(rx, low):
            return cat
    return "other"


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ple_table_on_disk(model_dir: str) -> Dict[str, Any]:
    """Size of the PLE / n-gram tensors in the checkpoint's safetensors files (headers only; nothing is loaded)."""
    idx_path = Path(model_dir) / "model.safetensors.index.json"
    if not idx_path.is_file():
        return {}
    files = sorted(set(json.loads(idx_path.read_text())["weight_map"].values()))
    total = ple = 0
    dtypes: Dict[str, int] = defaultdict(int)
    n = 0
    for f in files:
        with open(Path(model_dir) / f, "rb") as fh:
            hl = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hl))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            nb = v["data_offsets"][1] - v["data_offsets"][0]
            total += nb
            if ".ple." in k or "ngram" in k.lower():
                ple += nb
                n += 1
                dtypes[v["dtype"]] += nb
    return {"ple_tensors": n, "ple_gib": round(ple / 2**30, 3), "ple_dtypes_gib": {d: round(b / 2**30, 3) for d, b in dtypes.items()},
            "checkpoint_gib": round(total / 2**30, 3)}


def build_prompt(tok, target_tokens: int, *, thinking: bool = True) -> Tuple[Dict[str, List[int]], int]:
    """A chat prompt (thinking on, effort xhigh, like the study's suites) whose rendered length is close to target_tokens."""
    def render(n_words: int):
        text = " ".join((FILLER * (n_words // len(FILLER.split()) + 2)).split()[:n_words])
        return chat_prompt(tok, [{"role": "user", "content": text}], thinking=thinking, effort="xhigh")

    lo, hi = 1, max(8, int(target_tokens * 1.5))
    obj, n = render(hi)
    while n < target_tokens:   # grow until the rendered prompt is at least as long as asked
        hi *= 2
        obj, n = render(hi)
    while lo < hi:   # then the smallest word count whose rendered prompt reaches the target
        mid = (lo + hi) // 2
        o, m = render(mid)
        if m >= target_tokens:
            hi, obj, n = mid, o, m
        else:
            lo = mid + 1
    return obj, n


def timed_generate(llm, prompt_obj, n_tokens: int) -> float:
    from vllm import SamplingParams

    sp = SamplingParams(max_tokens=n_tokens, ignore_eos=True, temperature=0.0, skip_special_tokens=False)
    t0 = time.perf_counter()
    outs = llm.generate([prompt_obj], sp, use_tqdm=False)
    wall = time.perf_counter() - t0
    got = len(outs[0].outputs[0].token_ids)
    if got != n_tokens:
        raise RuntimeError(f"asked for {n_tokens} tokens, got {got}")
    return wall


def measure(llm, prompt_obj, plen: int, decode_tokens: int, repeats: int) -> Dict[str, Any]:
    # Untimed warm-up first: the first call down a fresh engine path (the speculative/MTP path's lazy initialisation, for
    # one) can take ~1 s instead of ~45 ms, which would distort the first repeat's derived decode time.
    timed_generate(llm, prompt_obj, 1)
    timed_generate(llm, prompt_obj, 8)
    t1: List[float] = []
    td: List[float] = []
    for _ in range(repeats):
        t1.append(timed_generate(llm, prompt_obj, 1))
        td.append(timed_generate(llm, prompt_obj, decode_tokens + 1))
    per_tok_ms = [(b - a) / decode_tokens * 1000.0 for a, b in zip(t1, td)]
    med = statistics.median(per_tok_ms)
    return {
        "prompt_tokens": plen, "decode_tokens": decode_tokens, "repeats": repeats,
        "warmup_untimed_calls": [1, 8],
        "prefill_plus_first_token_s": {"median": round(statistics.median(t1), 4), "min": round(min(t1), 4), "max": round(max(t1), 4)},
        "wall_prefill_plus_decode_s": {"median": round(statistics.median(td), 4), "min": round(min(td), 4), "max": round(max(td), 4)},
        "decode_ms_per_token": {"median": round(med, 3), "min": round(min(per_tok_ms), 3), "max": round(max(per_tok_ms), 3),
                                "all": [round(x, 3) for x in per_tok_ms]},
        "decode_tok_per_s": round(1000.0 / med, 2) if med > 0 else None,
    }


def summarize_inventory(state: Dict[str, Any]) -> Dict[str, Any]:
    """Client-side summary of one worker's `qwen4_tensor_inventory` read-back (the plugin's worker extension, called by name):
    CUDA memory counters and the model's tensors by component (PARAM_CATEGORIES over the tensor names)."""
    cats: Dict[str, Dict[str, int]] = {}
    for name, dev, nbytes, _dtype in state.get("tensors") or []:
        cat = categorize(name, PARAM_CATEGORIES)
        d = cats.setdefault(cat, {"cuda_bytes": 0, "host_bytes": 0, "tensors": 0})
        d["cuda_bytes" if dev == "cuda" else "host_bytes"] += int(nbytes)
        d["tensors"] += 1
    out: Dict[str, Any] = {k: state[k] for k in ("device", "allocated_gib", "max_allocated_gib", "reserved_gib", "free_gib", "total_gib") if k in state}
    out["model_tensors_by_component"] = {k: {"cuda_gib": round(v["cuda_bytes"] / 2**30, 3), "host_gib": round(v["host_bytes"] / 2**30, 3),
                                             "tensors": v["tensors"]} for k, v in sorted(cats.items())}
    out["model_tensors_cuda_gib"] = round(sum(v["cuda_bytes"] for v in cats.values()) / 2**30, 3)
    out["model_tensors_host_gib"] = round(sum(v["host_bytes"] for v in cats.values()) / 2**30, 3)
    return out


def parse_traces(paths: List[Path]) -> Tuple[Dict[str, float], Dict[str, int], float, float]:
    """kernel name -> summed duration (us), kernel name -> count, trace span (us), and the device-op total (us) over the
    `kernel`, `gpu_memcpy` and `gpu_memset` events of Kineto traces."""
    dur: Dict[str, float] = defaultdict(float)
    cnt: Dict[str, int] = defaultdict(int)
    t_min, t_max = None, None
    for p in paths:
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        for ev in data.get("traceEvents", []):
            cat = str(ev.get("cat", "")).lower()
            if cat not in ("kernel", "gpu_memcpy", "gpu_memset") or ev.get("ph") != "X":
                continue
            name = ev.get("name", "?")
            if cat != "kernel":
                name = f"[{cat}] {name}"
            d = float(ev.get("dur", 0.0))
            dur[name] += d
            cnt[name] += 1
            ts = float(ev.get("ts", 0.0))
            t_min = ts if t_min is None else min(t_min, ts)
            t_max = ts + d if t_max is None else max(t_max, ts + d)
    span = (t_max - t_min) if (t_min is not None and t_max is not None) else 0.0
    return dict(dur), dict(cnt), span, sum(dur.values())


def attribute(kernel_us: Dict[str, float], kernel_count: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    by_cat: Dict[str, float] = defaultdict(float)
    members: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for name, us in kernel_us.items():
        cat = categorize(name, KERNEL_CATEGORIES)
        by_cat[cat] += us
        members[cat].append((name, us))
    total = sum(by_cat.values()) or 1.0
    order = [c for c, _ in KERNEL_CATEGORIES]
    return {
        "categories": order,
        "by_category_ms": {c: round(by_cat.get(c, 0.0) / 1000.0, 3) for c in order},
        "by_category_pct": {c: round(100.0 * by_cat.get(c, 0.0) / total, 2) for c in order},
        "top_kernels": [{"name": n, "ms": round(us / 1000.0, 3), "pct": round(100.0 * us / total, 2), "category": categorize(n, KERNEL_CATEGORIES),
                         "count": (kernel_count or {}).get(n)} for n, us in sorted(kernel_us.items(), key=lambda kv: -kv[1])[:40]],
        "other_top": [{"name": n, "ms": round(us / 1000.0, 3), "pct": round(100.0 * us / total, 2)}
                      for n, us in sorted(members.get("other", []), key=lambda kv: -kv[1])[:25]],
    }


def nvidia_smi() -> Dict[str, str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        idx = int((os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]) if out else 0
        line = out[min(idx, len(out) - 1)] if out else ""
        name, drv, mem = [x.strip() for x in line.split(",")] if line else ("?", "?", "?")
        return {"gpu": name, "driver": drv, "memory_total": mem}
    except Exception as e:  # informational only
        return {"error": f"{type(e).__name__}: {e}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", help="tag|mode|passes|ckpt[|key=value,...] (one engine)")
    ap.add_argument("--tag", default=None, help="output tag (default: the arm's tag)")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-model-len", type=int, default=40960, help="GPQA's engine setting (bench/gpqa_diamond.py)")
    ap.add_argument("--max-num-seqs", type=int, default=24)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--prompt-tokens", type=int, nargs="+", default=[256, 16384])
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--profile-prompt-tokens", type=int, default=32)
    ap.add_argument("--profile-tokens", type=int, default=128)
    ap.add_argument("--mtp", type=int, default=0, help="speculative tokens from the checkpoint's MTP head (0 = off); speed-only row")
    ap.add_argument("--reattribute", help="recompute the kernel attribution of an existing result JSON and exit")
    args = ap.parse_args()

    if args.reattribute:
        p = Path(args.reattribute)
        d = json.loads(p.read_text())
        prof = d.get("profile") or {}
        if not prof.get("kernel_us"):
            sys.exit("no kernel_us in that result")
        prof.update(attribute(prof["kernel_us"], prof.get("kernel_count")))
        prof["reattributed_utc"] = utcnow()
        p.write_text(json.dumps(d, indent=1))
        print(json.dumps(prof["by_category_pct"], indent=1))
        return
    if not (args.arm and args.out):
        ap.error("--arm and --out are required (or --reattribute)")

    arms = parse_arms([args.arm])
    arm: ArmSpec = arms[0]
    tag = args.tag or arm.tag
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trace_dir = out / "traces" / tag
    trace_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Any] = {
        "tag": tag, "arm": args.arm, "topology": arm.topology, "mode": arm.mode, "passes": arm.passes, "ckpt": arm.ckpt,
        "ple": arm.ple, "qsa_budget": arm.qsa_budget_for(args.max_model_len), "cd_omega": arm.cd_omega if arm.loopcd else 0.0,
        "base": arm.base, "kv_cache_dtype": arm.kv, "model_dir": arm.model_dir,
        "started_utc": utcnow(), "host": nvidia_smi(),
        "engine": {"max_model_len": args.max_model_len, "max_num_seqs": args.max_num_seqs, "gpu_memory_utilization": args.gpu_mem,
                   "mtp_speculative_tokens": args.mtp, "settings": "bench/common.py build_engine (the study's benchmark engine)"},
        "ple_table_on_disk": ple_table_on_disk(arm.model_dir),
    }
    extra: Dict[str, Any] = {
        "profiler_config": {"profiler": "torch", "torch_profiler_dir": str(trace_dir), "torch_profiler_activities": ["CUDA"],
                            "torch_profiler_with_stack": False, "torch_profiler_record_shapes": False, "torch_profiler_use_gzip": True},
    }
    if args.mtp > 0:
        extra["speculative_config"] = {"method": "qwen4_exp_mtp", "num_speculative_tokens": int(args.mtp)}
    import vllm
    import torch

    result["engine"]["vllm_version"] = getattr(vllm, "__version__", "?")
    result["engine"]["torch_version"] = torch.__version__
    t0 = time.time()
    llm, tok = build_engine(args.model, arms, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs, gpu_mem=args.gpu_mem,
                            extra_llm_kw=extra)
    result["engine"]["build_s"] = round(time.time() - t0, 1)
    activate_arm(llm, arm, thinking=True)
    states = [summarize_inventory(st) for st in llm.collective_rpc("qwen4_tensor_inventory")]
    result["memory"] = states[0] if len(states) == 1 else {"workers": states}
    print(f"[profile] {tag}: memory {json.dumps(result['memory'])[:600]}", flush=True)

    # warm-up (CUDA graphs are captured at engine start; this settles caches and the first-request path)
    warm, _ = build_prompt(tok, 64)
    timed_generate(llm, warm, 8)
    timed_generate(llm, warm, 8)

    result["timing"] = []
    for p_tok in args.prompt_tokens:
        if p_tok + args.decode_tokens + 8 > args.max_model_len:
            print(f"[profile] skipping prompt length {p_tok}: does not fit max_model_len {args.max_model_len}", flush=True)
            continue
        obj, plen = build_prompt(tok, p_tok)
        m = measure(llm, obj, plen, args.decode_tokens, args.repeats)
        result["timing"].append(m)
        print(f"[profile] {tag}: prompt {plen} tok -> decode {m['decode_ms_per_token']['median']} ms/token "
              f"({m['decode_tok_per_s']} tok/s; min {m['decode_ms_per_token']['min']}, max {m['decode_ms_per_token']['max']}); "
              f"prefill+1 {m['prefill_plus_first_token_s']['median']} s", flush=True)

    # kernel-time attribution of a decode run (short prompt, so the single prefill step is a negligible part of the trace)
    obj, plen = build_prompt(tok, args.profile_prompt_tokens)
    before = {p for p in trace_dir.rglob("*") if p.is_file()}
    llm.start_profile()
    t0 = time.perf_counter()
    wall = timed_generate(llm, obj, args.profile_tokens)
    llm.stop_profile()
    deadline = time.time() + 120
    new_files: List[Path] = []
    while time.time() < deadline:
        new_files = sorted(p for p in trace_dir.rglob("*") if p.is_file() and p not in before and "trace" in p.name)
        if new_files and all(p.stat().st_size > 0 for p in new_files):
            time.sleep(2)
            break
        time.sleep(2)
    prof: Dict[str, Any] = {"prompt_tokens": plen, "generated_tokens": args.profile_tokens, "wall_s": round(wall, 4),
                            "trace_files": [str(p) for p in new_files]}
    if new_files:
        kernel_us, kernel_count, span_us, total_us = parse_traces(new_files)
        prof.update({"kernel_total_ms": round(total_us / 1000.0, 3), "trace_span_ms": round(span_us / 1000.0, 3),
                     "gpu_busy_fraction_of_wall": round(total_us / 1e6 / wall, 4) if wall > 0 else None,
                     "kernel_ms_per_generated_token": round(total_us / 1000.0 / args.profile_tokens, 4),
                     "distinct_kernels": len(kernel_us), "kernel_launches": sum(kernel_count.values()),
                     "kernel_us": {k: round(v, 1) for k, v in sorted(kernel_us.items(), key=lambda kv: -kv[1])},
                     "kernel_count": kernel_count})
        prof.update(attribute(kernel_us, kernel_count))
        print(f"[profile] {tag}: {prof['kernel_launches']} kernel launches, {prof['kernel_total_ms']} ms of GPU kernels over "
              f"{wall:.2f} s wall (summed kernel time = {100 * (prof['gpu_busy_fraction_of_wall'] or 0):.1f} % of wall; above 100 % when kernels overlap on several streams); share by component: "
              + ", ".join(f"{c} {v:.1f}%" for c, v in prof["by_category_pct"].items() if v >= 0.5), flush=True)
        if prof["other_top"]:
            print("[profile] unattributed ('other') kernels, largest first: " + "; ".join(f"{k['name'][:70]} {k['pct']}%" for k in prof["other_top"][:12]), flush=True)
    else:
        prof["error"] = "no trace file appeared within 120 s of stop_profile()"
        print(f"[profile] WARNING: {prof['error']}", flush=True)
    result["profile"] = prof
    result["finished_utc"] = utcnow()
    (out / f"decode_profile_{tag}.json").write_text(json.dumps(result, indent=1))
    print(f"[profile] wrote {out / f'decode_profile_{tag}.json'}", flush=True)


if __name__ == "__main__":
    main()
