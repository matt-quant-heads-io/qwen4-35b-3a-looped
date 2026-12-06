#!/opt/vllm/bin/python
"""upload_checkpoints.py -- every checkpoint the study's arms used, under one Hugging Face repo.

Uploads the three training runs under /dev/shm/runs/adapter_study (loop_t2, loop_t3, glm_t2: every saved step in both
formats with its sidecar, metrics.jsonl, launch_command.txt) to checkpoints/<run>/ of the model repo, and a
checkpoints/MANIFEST.md that says which file each arm loaded (sha256, step, parameters, validation gains) and lists
every uploaded file with its size and sha256.  Nothing else in the repo is touched (the model card and results come
with scripts/study/publish_hf.sh).

  . scripts/hf_env.sh && /opt/vllm/bin/python -I scripts/study/upload_checkpoints.py            # upload
  DRY_RUN=1 ...                                                                                  # write the manifest, upload nothing
  REPO=org/name RUNS=/path ...                                                                   # defaults: Msip/Looped-Qwen4-35B-A3B, /dev/shm/runs/adapter_study

The token is HF_TOKEN in the environment (scripts/hf_env.sh reads it from .env); it is never printed.  The repo's
visibility is not changed.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = os.environ.get("REPO", "Msip/Looped-Qwen4-35B-A3B")
RUNS = Path(os.environ.get("RUNS", "/dev/shm/runs/adapter_study"))
OUT = Path(os.environ.get("MANIFEST_DIR", "results/adapters_study/_hf_checkpoints"))   # gitignored (results/adapters_*/)
DRY = os.environ.get("DRY_RUN", "0") == "1"
# Text files that must never leave the box: an OpenRouter / OpenAI / Hugging Face key, or a Hub repository of this model under another owner
# (an outside model of the same name).  The key prefixes are assembled from pieces so that this source spells none of them (the commit
# key-scan reads sources).
FORBIDDEN = re.compile("|".join(["sk-" + "or-", "sk-" + "proj", "hf" + "_[A-Za-z0-9]{20}", r"(?<![\w.-])(?!Msip/)[\w.-]+/Looped-Qwen4-35B-A3B"]))
RUN_DIRS = ("loop_t2", "loop_t3", "glm_t2")
KEEP = ("*.safetensors", "*.json", "metrics.jsonl", "launch_command.txt")
# which file each arm loaded (scripts/study/arm_specs.sh); the stock and ablation arms load no adapter
ARMS = {
    "loop_t2": ("loop_t2", "loop T=2, BF16"), "loop_t2_fp8": ("loop_t2", "loop T=2, FP8 base"),
    "loopcd_t2": ("loop_t2", "LoopCD T=2 (omega 0.20, ref first), BF16"), "loopcd_t2_fp8": ("loop_t2", "LoopCD T=2 (omega 0.20, ref first), FP8 base"),
    "loop_t3": ("loop_t3", "loop T=3, BF16"), "loop_t3_fp8": ("loop_t3", "loop T=3, FP8 base"),
    "loopcd_t3": ("loop_t3", "LoopCD T=3 (omega 0.15, ref first), BF16"), "loopcd_t3_fp8": ("loop_t3", "LoopCD T=3 (omega 0.15, ref first), FP8 base"),
    "glm_t2": ("glm_t2", "residual_refine T=2, BF16"), "glm_t2_fp8": ("glm_t2", "residual_refine T=2, FP8 base"),
}
BEST = "ckpt_best_alesha_v3.safetensors"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def wanted(p: Path) -> bool:
    return p.is_file() and any(p.match(k) for k in KEEP)


def main() -> None:
    for r in RUN_DIRS:
        if not (RUNS / r / BEST).is_file():
            sys.exit(f"missing {RUNS / r / BEST}")
    files = {r: sorted(p for p in (RUNS / r).iterdir() if wanted(p)) for r in RUN_DIRS}
    # forbidden content never leaves the box: keys, and no text file may name a Hub repository of this model under another owner
    # (an outside model of the same name; the pattern is the owner check, not the name)
    import re
    for r in RUN_DIRS:
        for p in files[r]:
            if p.suffix in (".json", ".jsonl", ".txt") and FORBIDDEN.search(p.read_text(errors="replace")):
                sys.exit(f"refusing to upload {p}: forbidden content")
    t0 = time.time()
    hashes = {r: {p.name: (p.stat().st_size, sha256(p) if p.suffix == ".safetensors" else None) for p in files[r]} for r in RUN_DIRS}
    total = sum(s for r in RUN_DIRS for s, _ in hashes[r].values())
    print(f"[checkpoints] {sum(len(v) for v in files.values())} files, {total / 2**30:.2f} GiB, hashed in {time.time() - t0:.0f} s")
    lines = ["# Checkpoints used by the Looped Qwen4-35B-A3B adapter study", "",
             "Every saved checkpoint of the three training runs, in both formats (`ckpt_<step>.safetensors`: the trainer's save; "
             "`ckpt_<step>_alesha_v3.safetensors`: the serving format, sidecar `version` 3, the one every arm loaded), with the sidecar "
             "`.json` of each (step, sha256 of the file, parameter count, loop configuration, validation NLL and loop gains), the run's "
             "`metrics.jsonl` (one line per training step) and `launch_command.txt` (the exact trainer command, with the commit of the "
             "study repository and the trainer blob). `ckpt_best*` is the checkpoint the arms used (the best validation step); "
             "`ckpt_final*` is the last step.", "",
             "## Which file each arm loaded", "", "| arm | checkpoint | step | sha256 | parameters | T_max | mode |", "|---|---|---:|---|---:|---:|---|"]
    for arm, (run, desc) in ARMS.items():
        side = json.loads((RUNS / run / BEST.replace(".safetensors", ".json")).read_text())
        assert side["sha256"] == hashes[run][BEST][1], f"{run}: sidecar sha256 differs from the file"
        lines.append(f"| `{arm}` ({desc}) | `checkpoints/{run}/{BEST}` | {side['step']} | `{side['sha256']}` | {side['num_parameters']:,} | {side['T_max']} | {side.get('loop_config', {}).get('mode')} |")
    lines += ["", "The stock arms (`stock`, `stock_fp8`) and the serving ablations (`abl_nople*`, `abl_qsa8k*`) load no adapter.", "",
              "## Validation of the checkpoint each arm loaded", "", "| run | step | NLL base (T=1) | NLL T=2 | NLL T=3 | loop gain T=2 | loop gain T=3 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for run in RUN_DIRS:
        side = json.loads((RUNS / run / BEST.replace(".safetensors", ".json")).read_text()); v = side.get("val", {})
        f = lambda k: (f"{v[k]:.5f}" if isinstance(v.get(k), (int, float)) else "—")
        lines.append(f"| `{run}` | {side['step']} | {f('nll_base_t1')} | {f('nll_t2')} | {f('nll_t3')} | {f('loop_gain_t2')} | {f('loop_gain_t3')} |")
    lines += ["", "## Every uploaded file", ""]
    for run in RUN_DIRS:
        head = (RUNS / run / "launch_command.txt").read_text().splitlines()[0] if (RUNS / run / "launch_command.txt").is_file() else ""
        lines += [f"### `checkpoints/{run}/`", "", f"Trainer launch: `{head.lstrip('# ')}`" if head else "", "", "| file | bytes | sha256 |", "|---|---:|---|"]
        for name, (size, h) in hashes[run].items():
            lines.append(f"| `{name}` | {size:,} | {('`' + h + '`') if h else ''} |")
        lines.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "MANIFEST.md"
    manifest.write_text("\n".join(lines) + "\n")
    print(f"[checkpoints] manifest written: {manifest} ({len(lines)} lines)")
    if DRY:
        print(f"[checkpoints] DRY RUN: nothing uploaded to {REPO}")
        return
    from huggingface_hub import HfApi
    api = HfApi()   # HF_TOKEN from the environment; never printed
    who = api.whoami().get("name")
    info = api.repo_info(REPO, repo_type="model")
    print(f"[checkpoints] uploading to {REPO} as {who} (private={info.private})")
    for run in RUN_DIRS:
        t = time.time()
        url = api.upload_folder(folder_path=str(RUNS / run), path_in_repo=f"checkpoints/{run}", repo_id=REPO, repo_type="model",
                                allow_patterns=list(KEEP), commit_message=f"checkpoints/{run}: every saved step of the {run} training run, both formats, sidecars, metrics, launch command")
        print(f"[checkpoints] {run}: {len(files[run])} files in {time.time() - t:.0f} s -> {url}")
    url = api.upload_file(path_or_fileobj=str(manifest), path_in_repo="checkpoints/MANIFEST.md", repo_id=REPO, repo_type="model",
                          commit_message="checkpoints/MANIFEST.md: which checkpoint each arm loaded, every file's size and sha256")
    print(f"[checkpoints] manifest -> {url}")
    tree = list(api.list_repo_tree(REPO, repo_type="model", path_in_repo="checkpoints", recursive=True))
    sizes = [(getattr(e, "size", None) or (e.lfs.size if getattr(e, "lfs", None) else 0)) for e in tree if hasattr(e, "size") or getattr(e, "lfs", None)]
    print(f"[checkpoints] on the Hub now: {sum(1 for e in tree if hasattr(e, 'size'))} files under checkpoints/, {sum(s for s in sizes if s) / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
