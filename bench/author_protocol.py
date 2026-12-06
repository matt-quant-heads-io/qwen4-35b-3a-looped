#!/usr/bin/env python3
"""Reproduction of the released model card's evaluation protocol on this instance (the author's order of 2026-12-06, after the
question "how are we getting different numbers than this" of 2026-12-05): the stock model and the released adapter, served
and scored the way third_party/loopedqwen/docs/SCORECARD_QWEN4_35B.md and the README of sliderforthewin/Looped-Qwen4-35B-A3B
describe.

The author's own harness, third_party/loopedqwen/scripts/vllm_eval_v4_six_arm.py, is imported from the vendored file and
supplies, unchanged: the eight suites and their items (HumanEval+ direct 164, BFCL v3 multiple + parallel-multiple 120,
agentic state planner 80, HumanEvalFix think 164, LiveCodeBench v6 stratified 60, AIME 2024 30, AIME 2025 30, the LCB
"DSV4.1" hard 33), the prompt builders, the per-suite sampling (temperature 0.6 / top_p 0.95 / top_k 20 on the reasoning
suites, greedy on HumanEval+ direct, BFCL and the hard-33 set; the reasoning effort per suite; max_tokens 28,672 on
LiveCodeBench and AIME, 20,480 on the planner and HumanEvalFix, 8,192 on BFCL, 1,536 on HumanEval+ direct, 32,768 on the
hard-33 set), the deterministic seeds (42 + item index whenever the temperature is above zero), the chat rendering
(qwen4_chat_utils.make_vllm_prompt) and the stop-only symmetric grading: an item counts only when finish_reason == "stop"
AND the suite's grader accepts the completion (grade_v4).

The engine is this study's builder (bench/common.py build_engine) with the model card's serving recipe as arm options: the
official FP8 checkpoint (base=fp8), an FP8 KV cache (kv=fp8; `--kv-cache-dtype fp8` in the card), FP8 indexer KV, the PLE
table host-offloaded, max_model_len = 28,672 + 4,096 = 32,768, max_num_seqs 104 and max_num_batched_tokens 16,384 as the
harness sets them for a 90-120 GB GPU, prefix caching off, FULL_DECODE_ONLY CUDA graphs, gpu_memory_utilization 0.93.
The harness hot-swapped its arms inside one engine per depth; here each arm is one process with its own engine (the
plugin state per arm is the same).  Every summary records the engine's own answer (served checkpoint, quantization,
KV-cache dtype), the adapter's sha256 and the harness file's sha256.

    bench/author_protocol.py --arm "ap_stock|stock|1|none|base=fp8,kv=fp8" --out <dir> [--cache-dir <dir>] [--smoke]
    bench/author_protocol.py --prepare --out <dir> [--cache-dir <dir>]   # suites (downloads), the released adapter's sha256; no GPU
    bench/author_protocol.py --report --out <dir>                        # the per-arm table beside the scorecard's numbers

Model-generated code is executed by the vendored graders in subprocesses -- run the arms under scripts/as_grader.sh
(scripts/study/author_protocol.sh does).  Output: <out>/<tag>/<suite>_<tag>.jsonl (the harness's per-item fields -- i,
question_id, passed, tokens, finish -- plus prompt_tokens, the completion text and, for the LCB suites, the difficulty and
hard-33 membership) and <out>/<tag>/<suite>_<tag>.summary.json (the harness's summary fields plus provenance).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import VENDOR, ArmSpec, activate_arm, build_engine, parse_arms  # noqa: E402

if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
import scripts.vllm_eval_v4_six_arm as V4  # noqa: E402  the author's harness: suites, prompts, sampling table, grading

HARNESS = VENDOR / "scripts" / "vllm_eval_v4_six_arm.py"
SCORECARD = VENDOR / "docs" / "SCORECARD_QWEN4_35B.md"
THINK_CAP = 28672                       # the scorecard's max_tokens on LiveCodeBench and AIME (`--think-cap`)
MAX_NUM_BATCHED_TOKENS = 16384          # vllm_eval_v4_six_arm.run_worker for a Qwen4 model
GPU_MEM = 0.93
SUITE_ORDER = ("humaneval_plus_direct", "bfcl_tool_calling", "agentic_state_planner", "humanevalfix_think",
               "livecodebench_v6", "aime_2024", "aime_2025", "lcb_dsv41_all33")
EXPECTED_N = {"humaneval_plus_direct": 164, "bfcl_tool_calling": 120, "agentic_state_planner": 80, "humanevalfix_think": 164,
              "livecodebench_v6": 60, "aime_2024": 30, "aime_2025": 30, "lcb_dsv41_all33": 33}
REF_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
REF_FILE = "ckpt_best_alesha_v3.safetensors"
# The Hub's LFS sha256 of REF_FILE (HfApi.get_paths_info, 2026-12-06); the local copy /dev/shm/hf/ref_adapter/ matches.
REF_SHA256 = "cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494"
# Passed counts the scorecard reports (SCORECARD_QWEN4_35B.md section 2), by this script's arm tags.
AUTHOR = {
    "ap_stock":    {"livecodebench_v6": 29, "lcb_dsv41_all33": 6,  "aime_2024": 26, "aime_2025": 26, "bfcl_tool_calling": 108, "agentic_state_planner": 78, "humaneval_plus_direct": 127, "humanevalfix_think": 161},
    "ap_d1":       {"livecodebench_v6": 24, "lcb_dsv41_all33": 10, "aime_2024": 26, "aime_2025": 28, "bfcl_tool_calling": 108, "agentic_state_planner": 80, "humaneval_plus_direct": 128, "humanevalfix_think": 157},
    "ap_t2":       {"livecodebench_v6": 29, "lcb_dsv41_all33": 8,  "aime_2024": 27, "aime_2025": 26, "bfcl_tool_calling": 109, "agentic_state_planner": 76, "humaneval_plus_direct": 128, "humanevalfix_think": 162},
    "ap_t2_cd020": {"livecodebench_v6": 33, "lcb_dsv41_all33": 10, "aime_2024": 26, "aime_2025": 27, "bfcl_tool_calling": 109, "agentic_state_planner": 80, "humaneval_plus_direct": 127, "humanevalfix_think": 160},
    "ap_t3":       {"livecodebench_v6": 40, "lcb_dsv41_all33": 10, "aime_2024": 28, "aime_2025": 27, "bfcl_tool_calling": 112, "agentic_state_planner": 79, "humaneval_plus_direct": 128, "humanevalfix_think": 161},
    "ap_t3_cd015": {"livecodebench_v6": 39, "lcb_dsv41_all33": 11, "aime_2024": 27, "aime_2025": 27, "bfcl_tool_calling": 111, "agentic_state_planner": 80, "humaneval_plus_direct": 128, "humanevalfix_think": 161},
}
AUTHOR_LABEL = {"ap_stock": "Stock T=1", "ap_d1": "d=1 control", "ap_t2": "Looped T=2", "ap_t2_cd020": "T=2 + LoopCD 0.20",
                "ap_t3": "Looped T=3", "ap_t3_cd015": "T=3 + LoopCD 0.15", "ap_stock_kvbf16": "Stock T=1, BF16 KV cache (control, not in the scorecard)"}


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sampling_of(scfg: dict) -> Dict[str, Any]:
    return {k: scfg[k] for k in ("thinking", "effort", "max_tokens", "temp", "top_p", "top_k")}


def load_suites(cache_dir: Path, only: str = "") -> Dict[str, dict]:
    """The harness's eight suites, in its order; refuses a size that differs from the scorecard (a failed dataset fetch
    would otherwise shrink or drop a suite silently -- load_bfcl_suite catches its download errors)."""
    suites = V4.load_all_v4_suites(cache_dir, think_cap=THINK_CAP, include_dsv41_all33=True)
    wrong = {k: (len(v["items"]), EXPECTED_N.get(k)) for k, v in suites.items() if len(v["items"]) != EXPECTED_N.get(k)}
    missing = [k for k in EXPECTED_N if k not in suites]
    if wrong or missing:
        raise RuntimeError(f"suite sizes differ from the scorecard: wrong {wrong}, missing {missing} (did a dataset download fail?)")
    extra = [k for k in suites if k not in EXPECTED_N]
    if extra:
        raise RuntimeError(f"the harness returned suites the scorecard does not list: {extra}")
    ordered = {k: suites[k] for k in SUITE_ORDER}
    if only:
        keep = {s.strip() for s in only.split(",") if s.strip()}
        ordered = {k: v for k, v in ordered.items() if k in keep}
    return ordered


def engine_evidence(llm, arm: ArmSpec, max_model_len: int, max_num_seqs: int, vram_gb: float) -> Dict[str, Any]:
    import torch
    import vllm

    vc = llm.llm_engine.vllm_config
    mc, cc = vc.model_config, vc.cache_config
    return {
        "vllm_version": vllm.__version__, "gpu": torch.cuda.get_device_name(0), "vram_gb": round(vram_gb, 1),
        "model": str(mc.model), "quantization": getattr(mc, "quantization", None), "dtype": str(getattr(mc, "dtype", None)),
        "kv_cache_dtype": str(getattr(cc, "cache_dtype", None)), "max_model_len": max_model_len, "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS, "gpu_memory_utilization": GPU_MEM, "indexer_kv_dtype": "fp8",
        "engram_cpu_offload": True, "enable_prefix_caching": False, "cudagraph_mode": "FULL_DECODE_ONLY",
        "topology": arm.topology, "arm_options": {"base": arm.base, "kv": arm.kv, "cd_omega": arm.cd_omega, "cd_ref": arm.cd_ref},
    }


def provenance(arm: ArmSpec, ckpt_sha: str | None) -> Dict[str, Any]:
    return {
        "protocol": "released model card / SCORECARD_QWEN4_35B.md: stop-only symmetric grading, FP8 checkpoint, FP8 KV cache",
        "harness": {"file": str(HARNESS.relative_to(VENDOR.parent.parent)), "sha256": sha256_file(str(HARNESS))},
        "scorecard": {"file": str(SCORECARD.relative_to(VENDOR.parent.parent)), "sha256": sha256_file(str(SCORECARD))},
        "ckpt": arm.ckpt, "ckpt_sha256": ckpt_sha, "released_adapter": {"repo": REF_REPO, "file": REF_FILE, "sha256": REF_SHA256},
        "seed_rule": "seed = 42 + item index when temperature > 0 (greedy suites unseeded)",
        "grading": "finish_reason == 'stop' and vllm_eval_v4_six_arm.grade_v4(suite, item, completion, thinking)",
    }


def run_arm(args: argparse.Namespace) -> None:
    arm = parse_arms([args.arm])[0]
    out = Path(args.out) / arm.tag
    out.mkdir(parents=True, exist_ok=True)
    suites = load_suites(Path(args.cache_dir), args.only_suites)
    pending = [s for s in suites if not (out / f"{s}_{arm.tag}.summary.json").exists()]
    print(f"[ap] arm {arm.tag} ({arm.topology}); suites: " + ", ".join(f"{k}({len(v['items'])})" for k, v in suites.items())
          + f"; pending: {pending}", flush=True)
    if not pending and not args.smoke:
        print(f"[ap] {arm.tag}: every suite already scored", flush=True)
        return
    import torch

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    max_model_len = min(THINK_CAP + 4096, 40960)                              # run_worker: max_model_len = min(think_cap + 4096, 40960)
    max_num_seqs = 128 if vram_gb >= 120 else (104 if vram_gb >= 90 else 80)  # run_worker's Qwen4 rule by GPU memory
    llm, tok = build_engine(arm.model_dir, [arm], max_model_len=max_model_len, max_num_seqs=max_num_seqs, gpu_mem=GPU_MEM,
                            extra_llm_kw={"max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS})
    engine = engine_evidence(llm, arm, max_model_len, max_num_seqs, vram_gb)
    print(f"[ap] engine evidence: {json.dumps(engine)}", flush=True)
    ckpt_sha = sha256_file(arm.ckpt) if arm.ckpt.lower() != "none" else None
    if ckpt_sha is not None:
        print(f"[ap] adapter {arm.ckpt} sha256 {ckpt_sha}" + (" == the released file" if ckpt_sha == REF_SHA256 else " (NOT the released file)"), flush=True)
    from vllm import SamplingParams

    from qwen4_chat_utils import decode_tokens_keep_think, make_vllm_prompt

    if args.smoke:
        sname = "livecodebench_v6"
        scfg = suites[sname]
        activate_arm(llm, arm, thinking=True)
        objs = [make_vllm_prompt(tok, V4.build_prompt_v4(sname, it), enable_thinking=True, reasoning_effort=scfg["effort"]) for it in scfg["items"][:2]]
        outs = llm.generate([o for o, _ in objs], [SamplingParams(max_tokens=16, temperature=0.0, skip_special_tokens=False)] * 2, use_tqdm=False)
        rows = [{"question_id": it.get("question_id"), "prompt_tokens": n, "token_ids": list(o.outputs[0].token_ids),
                 "text": decode_tokens_keep_think(tok, o.outputs[0].token_ids, o.outputs[0].text)} for (it, (_, n), o) in zip(scfg["items"][:2], objs, outs)]
        res = {"smoke": True, "arm": args.arm, "engine": engine, "provenance": provenance(arm, ckpt_sha), "rows": rows, "utc": utcnow()}
        (out / f"smoke_{arm.tag}.json").write_text(json.dumps(res, indent=1))
        for r in rows:
            print(f"[ap] smoke {r['question_id']}: {r['text']!r}", flush=True)
        print("SMOKE PASSED", flush=True)
        return

    dsv41 = set(V4.DSV41_ALL33_IDS)
    for sname in pending:
        scfg = suites[sname]
        thinking = bool(scfg["thinking"])
        activate_arm(llm, arm, thinking=thinking)   # the harness: omega for thinking suites, 0.0 for direct ones; control arm: adapter only
        items = scfg["items"]
        prompts: List[Any] = []
        sps: List[SamplingParams] = []
        plens: List[int] = []
        for i, it in enumerate(items):
            up = V4.build_prompt_v4(sname, it)
            p_obj, plen = make_vllm_prompt(tok, up, enable_thinking=thinking, reasoning_effort=scfg.get("effort") if thinking else None)
            req_max = max(256, min(int(scfg["max_tokens"]), max_model_len - plen - 64))
            sp_kw: Dict[str, Any] = {"temperature": float(scfg["temp"]), "top_p": float(scfg["top_p"]), "max_tokens": req_max, "skip_special_tokens": False}
            if int(scfg["top_k"]) > 0:
                sp_kw["top_k"] = int(scfg["top_k"])
            if float(scfg["temp"]) > 0.0:
                sp_kw["seed"] = 42 + i
            prompts.append(p_obj)
            sps.append(SamplingParams(**sp_kw))
            plens.append(plen)
        started = utcnow()
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sps, use_tqdm=False)
        wall_s = time.perf_counter() - t0
        n_pass = tot = n_trunc = 0
        rows: List[dict] = []
        for i, (it, o, plen) in enumerate(zip(items, outs, plens)):
            g = o.outputs[0]
            ntok = len(g.token_ids)
            tot += ntok
            fin = str(g.finish_reason or "stop")
            if fin == "length":
                n_trunc += 1
            raw_txt = decode_tokens_keep_think(tok, g.token_ids, g.text)
            full_txt = f"<think>\n{raw_txt}" if (thinking and not raw_txt.lstrip().startswith("<think>")) else raw_txt
            ok = (fin == "stop") and bool(V4.grade_v4(sname, it, full_txt, thinking=thinking))
            n_pass += int(ok)
            qid = str(it.get("question_id") or it.get("task_id") or it.get("id") or i)
            row = {"i": i, "question_id": qid, "passed": ok, "tokens": ntok, "finish": fin, "prompt_tokens": plen, "raw": full_txt}
            if sname in ("livecodebench_v6", "lcb_dsv41_all33"):
                row["difficulty"] = str(it.get("difficulty", ""))
                row["in_dsv41_all33"] = qid in dsv41
            rows.append(row)
        with (out / f"{sname}_{arm.tag}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summary: Dict[str, Any] = {
            "arm": arm.tag, "suite": sname, "T": 1 if arm.mode in ("stock", "control") else arm.passes, "control_t1": arm.mode == "control",
            "omega": float(arm.cd_omega), "n": len(items), "passed": n_pass, "acc_pct": round(100.0 * n_pass / max(1, len(items)), 2),
            "mean_tokens": round(tot / max(1, len(items)), 1), "total_tokens": tot, "wall_sec": round(wall_s, 2),
            "tok_per_sec": round(tot / max(wall_s, 1e-6), 1), "trunc_pct": round(100.0 * n_trunc / max(1, len(items)), 2),
            "length_truncated": n_trunc, "sampling": sampling_of(scfg), "arm_spec": args.arm, "mode": arm.mode, "passes": arm.passes,
            "base": arm.base, "kv_cache_dtype": arm.kv, "model_dir": arm.model_dir, "engine": engine, **provenance(arm, ckpt_sha),
            "author_passed": AUTHOR.get(arm.tag, {}).get(sname), "started_utc": started, "finished_utc": utcnow(),
        }
        (out / f"{sname}_{arm.tag}.summary.json").write_text(json.dumps(summary, indent=1))
        print(f"[ap] {arm.tag} {sname}: {n_pass}/{len(items)} = {summary['acc_pct']} % (scorecard {summary['author_passed']}); "
              f"mean tokens {summary['mean_tokens']}, truncated {n_trunc}; {summary['tok_per_sec']} tok/s", flush=True)
    print(f"[ap] ARM DONE {arm.tag}", flush=True)


def prepare(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suites = load_suites(Path(args.cache_dir))
    rep: Dict[str, Any] = {"utc": utcnow(), "suites": {}}
    for k, v in suites.items():
        ids = [str(it.get("question_id") or it.get("task_id") or it.get("id") or i) for i, it in enumerate(v["items"])]
        rep["suites"][k] = {"n": len(ids), "sampling": sampling_of(v), "first_ids": ids[:5]}
        if k in ("livecodebench_v6", "lcb_dsv41_all33"):
            rep["suites"][k]["difficulty"] = {d: sum(1 for it in v["items"] if str(it.get("difficulty", "")).lower() == d) for d in ("easy", "medium", "hard")}
            rep["suites"][k]["ids"] = ids
        print(f"[prepare] {k}: n={len(ids)} sampling={sampling_of(v)} first={ids[:3]}", flush=True)
    local = Path(args.ref)
    rep["released_adapter"] = {"local": str(local), "local_sha256": sha256_file(str(local)) if local.is_file() else None, "hub_sha256": REF_SHA256, "repo": REF_REPO, "file": REF_FILE}
    try:
        from huggingface_hub import HfApi

        info = HfApi().get_paths_info(REF_REPO, [REF_FILE], repo_type="model")
        rep["released_adapter"]["hub_sha256_now"] = getattr(getattr(info[0], "lfs", None), "sha256", None) if info else None
    except Exception as e:  # offline: the pinned sha stands
        rep["released_adapter"]["hub_check"] = f"{type(e).__name__}: {str(e)[:200]}"
    rep["harness_sha256"] = sha256_file(str(HARNESS))
    rep["scorecard_sha256"] = sha256_file(str(SCORECARD))
    (out / "prepare.json").write_text(json.dumps(rep, indent=1))
    ok = rep["released_adapter"]["local_sha256"] == REF_SHA256
    print(f"[prepare] released adapter sha256 local==hub: {ok}; wrote {out / 'prepare.json'}", flush=True)
    if not ok:
        sys.exit(3)


def report(args: argparse.Namespace) -> None:
    out = Path(args.out)
    arms = sorted(p.name for p in out.iterdir() if p.is_dir() and not p.name.startswith("_"))
    print(f"{'arm':16s} {'suite':22s} {'n':>3s} {'ours':>5s} {'acc':>6s} {'card':>5s} {'mean_tok':>8s} {'trunc':>5s}  kv/base")
    for tag in arms:
        tot_ours = tot_card = tot_n = 0
        for sname in SUITE_ORDER:
            f = out / tag / f"{sname}_{tag}.summary.json"
            if not f.exists():
                continue
            s = json.loads(f.read_text())
            card = AUTHOR.get(tag, {}).get(sname)
            tot_ours += s["passed"]; tot_n += s["n"]; tot_card += card or 0
            print(f"{tag:16s} {sname:22s} {s['n']:3d} {s['passed']:5d} {s['acc_pct']:6.2f} {str(card if card is not None else '-'):>5s} {s['mean_tokens']:8.0f} {s['length_truncated']:5d}  {s['kv_cache_dtype']}/{s['base']}")
        if tot_n:
            print(f"{tag:16s} {'micro total':22s} {tot_n:3d} {tot_ours:5d} {100*tot_ours/tot_n:6.2f} {tot_card if tag in AUTHOR else '-':>5}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="", help="one arm spec (bench/common.py grammar), e.g. 'ap_stock|stock|1|none|base=fp8,kv=fp8'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-dir", default="", help="dataset cache of the harness loaders (default <out>/_cache)")
    ap.add_argument("--only-suites", default="", help="comma-separated subset (smoke tests)")
    ap.add_argument("--ref", default="/dev/shm/hf/ref_adapter/ckpt_best_alesha_v3.safetensors", help="--prepare: the released adapter to check")
    ap.add_argument("--smoke", action="store_true", help="build the engine, verify its evidence, two greedy prompts, exit")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if not args.cache_dir:
        args.cache_dir = str(Path(args.out) / "_cache")
    if args.report:
        report(args)
    elif args.prepare:
        prepare(args)
    else:
        if not args.arm:
            ap.error("--arm is required (or --prepare / --report)")
        run_arm(args)


if __name__ == "__main__":
    main()
