#!/usr/bin/env python3
"""Build the distillation inputs that the reference pipeline downloaded from its private staging
repository (`sliderforthewin/loopedqwen-v3-staging`, which no longer exists), using the vendored
builders unchanged.

Two stages, run as different users:

  fetch-evals   (root, network, HF_TOKEN)   Download the evaluation sets used for contamination
                dedup into the vendored data directory: the reference eval suites (through the
                vendored `build_eval_index`, which also writes `data/public_benchmarks/`), the full
                AIME 2024 / 2025 sets, GSM8K train (CoT retention data) and test (dedup only), and
                the chart benchmarks this project adds (GPQA Diamond, MBPP+).
  build-pool    (grader, no token)          Assemble `data/v3_bugopt/rlvr_pool.jsonl` with the
                vendored `load_unit_tested_pool` (KodCode / LeetCode / MBPP-train problems whose
                reference solutions pass their own unit tests, deduplicated against every file in
                `data/public_benchmarks/` and `data/*.parquet` by the vendored `BenchmarkDedup`).
                Reference solutions are executed in subprocesses, which is why this stage runs as
                the unprivileged user (scripts/as_grader.sh).

The vendored scripts resolve their data paths relative to the vendored root, so the data lives
under third_party/loopedqwen/data/ (git-ignored) and is symlinked to ${DATA_ROOT} (/dev/shm/data
by default) so that nothing large is written to the 32 GB disk.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party" / "loopedqwen"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(VENDOR / "scripts"))

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/dev/shm/data"))
VENDOR_DATA = VENDOR / "data"
# vendored-relative name -> real location under DATA_ROOT
LINKS = {
    "public_benchmarks": "public_benchmarks",
    "v3_bugopt": "v3_bugopt",
    "qwen4_35b_traces": "qwen4_35b_traces",
    "gsm8k_train.parquet": "gsm8k_train.parquet",
    "gsm8k_test.parquet": "gsm8k_test.parquet",
    "aime.parquet": "aime.parquet",
}


def ensure_links() -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    for name, real in LINKS.items():
        target = DATA_ROOT / real
        link = VENDOR_DATA / name
        if not name.endswith(".parquet"):
            target.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            if link.resolve() != target.resolve():
                link.unlink()
                link.symlink_to(target)
        elif link.exists():
            raise SystemExit(f"{link} exists and is not a symlink; refusing to replace it")
        else:
            link.symlink_to(target)


def _single_parquet(repo: str, prefix: str) -> str:
    """The one parquet file under `prefix/` in a dataset repo (hash-suffixed names vary per upload)."""
    from huggingface_hub import HfApi

    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefix) and f.endswith(".parquet")]
    if len(files) != 1:
        raise SystemExit(f"{repo}: expected one parquet under {prefix}, found {files}")
    return files[0]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def fetch_evals(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    ensure_links()
    cache_dir = Path(args.eval_cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pub = DATA_ROOT / "public_benchmarks"

    # GSM8K: train is the CoT-retention set the reference trainer reads (`question`, `answer`);
    # test is only used by the dedup index.
    for split in ("train", "test"):
        dst = DATA_ROOT / f"gsm8k_{split}.parquet"
        if not dst.exists():
            src = hf_hub_download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet", repo_type="dataset")
            dst.write_bytes(Path(src).read_bytes())
        print(f"[fetch] gsm8k {split}: {pq.read_metadata(dst).num_rows} rows -> {dst}", flush=True)

    # AIME 2024 (30) as data/aime.parquet (the vendored suite loader keys on a `url` containing
    # 2024_AIME) and AIME 2025 (30) as public_benchmarks/aime_2025.jsonl.
    aime = DATA_ROOT / "aime.parquet"
    if not aime.exists():
        src = hf_hub_download("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet", repo_type="dataset")
        aime.write_bytes(Path(src).read_bytes())
    rows = pq.read_table(aime).to_pylist()
    print(f"[fetch] aime 2024: {len(rows)} rows, {sum('2024_AIME' in str(r.get('url', '')) for r in rows)} with 2024_AIME url", flush=True)
    a25 = pub / "aime_2025.jsonl"
    if not a25.exists():
        src = hf_hub_download("yentinglin/aime_2025", _single_parquet("yentinglin/aime_2025", "data/"), repo_type="dataset")
        rows25 = [
            {"id": r.get("id", i), "problem": r["problem"], "answer": str(r["answer"])}
            for i, r in enumerate(pq.read_table(src).to_pylist())
        ]
        _write_jsonl(a25, rows25)
    print(f"[fetch] aime 2025: {sum(1 for _ in a25.open())} rows", flush=True)

    # MBPP+ (EvalPlus): the full rows -- `prompt` for the dedup index, `test_list` / `test_imports` /
    # `test` for the vendored `build_mbpp_prompt` / `grade_mbpp_plus` (bench/ref_suites.py).
    mbpp = pub / "mbpp_plus.jsonl"
    if not mbpp.exists():
        src = hf_hub_download("evalplus/mbppplus", _single_parquet("evalplus/mbppplus", "data/"), repo_type="dataset")
        rows_m = [
            {
                "task_id": r["task_id"],
                "prompt": r["prompt"],
                "canonical_solution": r["code"],
                "test_imports": list(r.get("test_imports") or []),
                "test_list": list(r.get("test_list") or []),
                "test": r["test"],
            }
            for r in pq.read_table(src).to_pylist()
        ]
        _write_jsonl(mbpp, rows_m)
    print(f"[fetch] mbpp+: {sum(1 for _ in mbpp.open())} rows", flush=True)
    gpqa = pub / "gpqa_diamond.jsonl"
    if not gpqa.exists():
        try:
            import csv

            src = hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset")
            with open(src, newline="") as fh:
                rows_g = [{"question": r["Question"], "record_id": r["Record ID"]} for r in csv.DictReader(fh)]
            _write_jsonl(gpqa, rows_g)
        except Exception as exc:  # gated dataset: report, do not fail the whole fetch
            print(f"[fetch] WARN gpqa diamond not fetched ({type(exc).__name__}: {str(exc)[:160]})", flush=True)
    if gpqa.exists():
        print(f"[fetch] gpqa diamond: {sum(1 for _ in gpqa.open())} rows", flush=True)

    # Reference eval suites (HumanEval+, HumanEvalPack, LiveCodeBench v6, AIME, BFCL ...): the
    # vendored index builder downloads them into the cache and `data/public_benchmarks/`.
    from verify_zero_contamination import build_eval_index

    recs, exact, grams, he = build_eval_index(cache_dir)
    print(f"[fetch] eval index: {len(recs)} items, {len(exact)} exact hashes, {len(grams):,} 8-grams, {len(he)} HE sigs", flush=True)
    print("[fetch] public_benchmarks:", sorted(p.name for p in pub.iterdir()), flush=True)


def build_pool(args: argparse.Namespace) -> None:
    from build_v3_dataset import BenchmarkDedup
    from distill_v3_direct import load_unit_tested_pool

    out_dir = DATA_ROOT / "v3_bugopt"
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = out_dir / "rlvr_pool.jsonl"
    if pool_path.exists() and pool_path.stat().st_size > 10_000 and not args.force:
        print(f"[pool] {pool_path} exists; use --force to rebuild", flush=True)
        return
    cache_dir = DATA_ROOT / "_pool_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dedup = BenchmarkDedup(VENDOR)
    pool = load_unit_tested_pool(cache_dir, dedup, max_pool=args.max_pool, seed=args.seed, hf_token=None)
    _write_jsonl(pool_path, pool)
    by_src: dict[str, int] = {}
    for p in pool:
        by_src[p["source"]] = by_src.get(p["source"], 0) + 1
    print(f"[pool] wrote {len(pool)} unit-tested problems -> {pool_path} {by_src}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-evals")
    f.add_argument("--eval-cache", default=str(DATA_ROOT / "eval_cache"))
    b = sub.add_parser("build-pool")
    b.add_argument("--max-pool", type=int, default=3000)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.cmd == "fetch-evals":
        fetch_evals(args)
    else:
        build_pool(args)


if __name__ == "__main__":
    main()
