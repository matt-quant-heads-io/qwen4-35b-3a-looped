#!/usr/bin/env python3
"""Populate a local venv's `site-packages` (plus a CUDA runtime lib dir) directly from the
layers of the official `vllm/vllm-openai:qwen4` OCI image over HTTPS, with no Docker daemon.

PyPI `vllm` (0.34.0) has no `qwen4_moe` model; Qwen4 support ships only in that image.
This container cannot run Docker, so the image's Python packages are extracted layer by
layer, honouring OCI whiteouts, into a `uv`-created venv of the same CPython version.

Adapted from the `oci_overlay_py` string inside `scripts/runpod_qwen4_35b_smart.py` of
jasontitus/loopedqwen @ c0cb48b (MIT). Differences from upstream: standalone file; the
image tag, CPython version and temp directory are CLI arguments; the temporary layer
tarball lives on tmpfs instead of the (tiny) root disk; a layer that matches nothing is
reported, and a zero-file total is a hard failure.

Usage:
    oci_overlay_vllm_qwen4.py <dst_site_packages> <dst_cuda_lib64> [--py 3.14] [--tag qwen4]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = "vllm/vllm-openai"


def _token() -> str:
    url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"
    return json.loads(urllib.request.urlopen(url, timeout=30).read())["token"]


def _manifest(tag: str) -> dict:
    hdrs = {
        "Authorization": f"Bearer {_token()}",
        "Accept": ", ".join(
            [
                "application/vnd.oci.image.index.v1+json",
                "application/vnd.docker.distribution.manifest.list.v2+json",
                "application/vnd.oci.image.manifest.v1+json",
                "application/vnd.docker.distribution.manifest.v2+json",
            ]
        ),
    }
    req = urllib.request.Request(f"https://registry-1.docker.io/v2/{REPO}/manifests/{tag}", headers=hdrs)
    m = json.loads(urllib.request.urlopen(req, timeout=30).read())
    if "manifests" in m:
        amd = next(x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64")
        req2 = urllib.request.Request(
            f"https://registry-1.docker.io/v2/{REPO}/manifests/{amd['digest']}", headers=hdrs
        )
        m = json.loads(urllib.request.urlopen(req2, timeout=30).read())
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dst_site_packages")
    ap.add_argument("dst_cuda_lib64")
    ap.add_argument("--py", default="3.14", help="CPython minor version used inside the image")
    ap.add_argument("--tag", default="qwen4")
    ap.add_argument("--tmp-dir", default="/dev/shm", help="Where the per-layer tarball is staged")
    ap.add_argument(
        "--start-layer",
        type=int,
        default=1,
        help="1-based layer to resume from (earlier layers are assumed fully applied already)",
    )
    ap.add_argument(
        "--relocate",
        action="append",
        default=[],
        metavar="REL_DIR=ABS_DIR",
        help=(
            "Store a non-executable data directory of site-packages (e.g. "
            "flashinfer_cubin/cubins) under ABS_DIR and leave a symlink in place, so large data "
            "files do not consume the small root disk. The tarball is written through the symlink."
        ),
    )
    args = ap.parse_args()

    dst_sp = Path(args.dst_site_packages)
    dst_cuda = Path(args.dst_cuda_lib64)
    dst_sp.mkdir(parents=True, exist_ok=True)
    dst_cuda.mkdir(parents=True, exist_ok=True)
    for spec in args.relocate:
        rel, _, abs_dir = spec.partition("=")
        link = dst_sp / rel
        target = Path(abs_dir)
        target.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            continue
        if link.exists():
            for child in link.iterdir():
                shutil.move(str(child), str(target / child.name))
            link.rmdir()
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
        print(f"[oci-qwen4] relocated {link} -> {target}", flush=True)

    py_re = re.escape(args.py)
    sp_pat = re.compile(rf"^usr/local/lib/python{py_re}/(?:dist|site)-packages/(.+)$")
    cuda_pat = re.compile(r"^usr/local/cuda(?:-13(?:\.\d+)?)?/targets/x86_64-linux/lib/(.+)$")

    def _match_root(path_s: str):
        m1 = sp_pat.match(path_s)
        if m1:
            return dst_sp, m1.group(1)
        m2 = cuda_pat.match(path_s)
        if m2:
            return dst_cuda, m2.group(1)
        return None, ""

    m = _manifest(args.tag)
    layers = m.get("layers", [])
    total_mb = sum(l.get("size", 0) for l in layers) / (1024**2)
    print(
        f"[oci-qwen4] Streaming {len(layers)} layers ({total_mb:.0f} MB compressed) from "
        f"{REPO}:{args.tag} into {dst_sp} & {dst_cuda} ...",
        flush=True,
    )

    tmp_tar = Path(args.tmp_dir) / "_oci_layer.tar.gz"
    grand_total = 0
    for idx, lyr in enumerate(layers):
        sz_mb = lyr.get("size", 0) / (1024**2)
        if sz_mb < 0.05 or idx + 1 < args.start_layer:
            continue
        url = f"https://registry-1.docker.io/v2/{REPO}/blobs/{lyr['digest']}"
        b_req = urllib.request.Request(url, headers={"Authorization": f"Bearer {_token()}"})
        with urllib.request.urlopen(b_req, timeout=600) as resp, open(tmp_tar, "wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=8 * 1024 * 1024)
        extracted = 0
        try:
            with tarfile.open(tmp_tar, mode="r:*") as tf:
                for mem in tf:
                    nm = mem.name.lstrip("./")
                    root_dir, rel = _match_root(nm)
                    if root_dir is None:
                        continue
                    if ".wh..wh." in rel:
                        continue
                    if "/.wh." in ("/" + rel):
                        wh_base = rel.rsplit(".wh.", 1)
                        target_rm = root_dir / (wh_base[0] + wh_base[1])
                        if target_rm.is_dir():
                            shutil.rmtree(target_rm, ignore_errors=True)
                        elif target_rm.exists() or target_rm.is_symlink():
                            target_rm.unlink()
                        continue
                    out_path = root_dir / rel
                    if mem.isdir():
                        out_path.mkdir(parents=True, exist_ok=True)
                    elif mem.isfile():
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        if out_path.is_symlink():
                            out_path.unlink()
                        src_f = tf.extractfile(mem)
                        if src_f is not None:
                            with open(out_path, "wb") as wf:
                                shutil.copyfileobj(src_f, wf)
                            if mem.mode & 0o111:
                                os.chmod(out_path, 0o755)
                            extracted += 1
                    elif mem.issym():
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        if out_path.exists() or out_path.is_symlink():
                            out_path.unlink()
                        os.symlink(mem.linkname, out_path)
                    elif mem.islnk():
                        lnk_root, lnk_rel = _match_root(mem.linkname.lstrip("./"))
                        if lnk_root is not None and (lnk_root / lnk_rel).exists():
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            if out_path.exists() or out_path.is_symlink():
                                out_path.unlink()
                            shutil.copy2(lnk_root / lnk_rel, out_path)
                            extracted += 1
        except tarfile.ReadError as e:
            print(f"  [oci-qwen4] layer {idx + 1}: unreadable tar ({e}); skipped", flush=True)
        finally:
            if tmp_tar.exists():
                tmp_tar.unlink()
        grand_total += extracted
        print(
            f"  [oci-qwen4] layer {idx + 1}/{len(layers)} ({sz_mb:.1f}MB): extracted {extracted} files",
            flush=True,
        )

    if grand_total == 0 and args.start_layer <= 1:
        print(f"[oci-qwen4] FAILED: no files matched python{args.py} site-packages in {REPO}:{args.tag}")
        sys.exit(1)
    (dst_sp.parent.parent.parent / ".overlay_complete").write_text(f"{REPO}:{args.tag}\n")
    print(f"[oci-qwen4] done: {grand_total} files extracted", flush=True)


if __name__ == "__main__":
    main()
