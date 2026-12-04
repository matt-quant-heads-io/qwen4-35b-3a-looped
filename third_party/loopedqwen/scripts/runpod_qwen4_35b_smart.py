#!/usr/bin/env python3
"""Autonomous Right-Sized Hopper (80-94 GB H100 / H100 NVL) End-to-End Pipeline
for Looped Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B-FP8`, `qwen4_moe`).

Incorporates all adversarial-review fixes and `Qwen3.8-27B v4.1` learnings:
  1. **Host-RAM & Disk Right-Sizing (`minMemoryInGb=96`, `volumeInGb=220`):**
     `Qwen/Qwen4-35B-A3B-FP8` offloads its 20.5 GB FP8 N-gram table to host RAM
     in `vLLM`, while `prepare_qwen4_35b_mlx.py` streams it into an SSD-mmapped
     `ngram-table.safetensors` sidecar (`0 GB` GPU VRAM during MLX training).
  2. **Automatic `vllm/vllm-openai:qwen4` OCI Overlay:**
     Verifies `vllm.model_executor.models.qwen4_moe` inside `/opt/vllm`; if PyPI
     `vllm` lacks `qwen4_moe`, streams the official `docker.io/vllm/vllm-openai:qwen4`
     Python `dist-packages` layers directly into `/opt/vllm` over HTTPS (no Docker
     daemon required) and verifies `LoopedQwen4MoeForCausalLM` registration.
  3. **Native `Qwen4Tokenizer` (`tiktoken` + `xgrammar` + `TokensPrompt` + `skip_special_tokens=False`):**
     Preserves `<think>` / `</think>` special tokens and maps `reasoning_effort`
     strictly within `("xhigh", "high", "low", "off")`.
  4. **Wide-Open-Channel Two-Phase SFT + Progressive Margins + Non-Thinking `LoopCD` Gate:**
     - Stage 1: On-policy verified trace distillation (`FULL_DECODE_ONLY` CUDAGraphs,
       `>=400`-char `<think>` guard, `0.00%` eval contamination audit).
     - Stage 2: Streaming `FP8 -> 4-bit MLX` conversion (`~20.5 GB` GPU footprint) +
       `150`-step frozen-LoRA Phase-A gate opening + `750`-step Phase-B progressive
       `T=3 < T=2 < d=1` SFT (`--lam-stop 0.0`, CoT elision, joint `Qwen4MoeMTP`).
     - Stage 3: `150`-step Multi-Domain Progressive Contrastive GSPO RLVR.
     - Stage 4: Paired 4-arm `vLLM` benchmark (`stock_t1`, `v41_d1_lora`,
       `v41_t2_cd020`, `v41_t3_cd015`) across `7` suites + `lcb_dsv41_all33` at
       `32,768` cap (auto-disabling `LoopCD` on non-thinking direct/tool suites).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from runpod_v3_eval import scp_to
from runpod_v3_smoke import (
    gql,
    read_gh_token,
    read_hf_token,
    ssh_run,
    terminate_pod,
    wait_for_ssh,
)
from runpod_v4_open_channel import find_runpod_api_key, pod_is_running


def create_qwen4_pod(
    api_key: str,
    *,
    gpu_type: str,
    image: str,
    cloud_type: str,
    hf_token: str,
    gh_token: str,
    ssh_pub: str,
) -> str:
    env = [
        {"key": "PUBLIC_KEY", "value": ssh_pub},
        {"key": "HF_HUB_ENABLE_HF_TRANSFER", "value": "1"},
        {"key": "RUNPOD_API_KEY", "value": api_key},
    ]
    if hf_token:
        env.append({"key": "HF_TOKEN", "value": hf_token})
    if gh_token:
        env.append({"key": "GITHUB_TOKEN", "value": gh_token})

    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus imageName
      }
    }
    """
    variables = {
        "input": {
            "cloudType": cloud_type,
            "gpuCount": 1,
            "volumeInGb": 220,
            "containerDiskInGb": 50,
            "minVcpuCount": 8,
            "minMemoryInGb": 96,
            "gpuTypeId": gpu_type,
            "name": "loopedqwen4-35b-train",
            "imageName": image,
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "env": env,
        }
    }
    res = gql(api_key, mutation, variables)["podFindAndDeployOnDemand"]
    print(f"[runpod-q4] Created pod {res['id']} ({res['name']}) gpu={gpu_type} ({cloud_type})", flush=True)
    return res["id"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="jasontitus/loopedqwen-v3:cu128")
    ap.add_argument("--hf-model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--hf-staging-repo", default="sliderforthewin/loopedqwen-v3-staging")
    ap.add_argument("--hf-out-prefix", default="qwen4_35b_v41")
    ap.add_argument("--n-code", type=int, default=1800)
    ap.add_argument("--n-bugfix", type=int, default=1100)
    ap.add_argument("--n-math", type=int, default=1000)
    ap.add_argument("--n-agent", type=int, default=700)
    ap.add_argument("--steps-phase-a", type=int, default=150)
    ap.add_argument("--steps-phase-b", type=int, default=750)
    ap.add_argument("--rlvr-prompts", type=int, default=260)
    ap.add_argument("--steps-rlvr", type=int, default=150)
    ap.add_argument("--max-hours", type=float, default=8.5, help="Hard self-destruct ceiling")
    ap.add_argument("--skip-distill", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--only-arms", default="v41_t3_cd015,v41_d1_lora,stock_t1,v41_t2_cd020")
    ap.add_argument("--worker-order", default="w3,w1,w2")
    ap.add_argument("--local-out", default="runs/qwen4_35b_v41")
    args = ap.parse_args()

    api_key = find_runpod_api_key()
    hf_token = read_hf_token()
    gh_token = read_gh_token()
    ssh_pub = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()

    local_out = ROOT / args.local_out
    local_out.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("NVIDIA H100 NVL", "COMMUNITY"),
        ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
        ("NVIDIA H100 PCIe", "COMMUNITY"),
        ("NVIDIA H100 NVL", "SECURE"),
        ("NVIDIA H100 PCIe", "SECURE"),
        ("NVIDIA H100 80GB HBM3", "SECURE"),
        ("NVIDIA H200", "COMMUNITY"),
        ("NVIDIA H200 NVL", "COMMUNITY"),
    ]

    pod_id = ""
    host = ""
    port = 0
    chosen_gpu = ""
    t_start = time.time()

    try:
        for _round in range(20):
            for gpu_type, cloud_type in candidates:
                try:
                    cand_id = create_qwen4_pod(
                        api_key,
                        gpu_type=gpu_type,
                        image=args.image,
                        cloud_type=cloud_type,
                        hf_token=hf_token,
                        gh_token=gh_token,
                        ssh_pub=ssh_pub,
                    )
                except RuntimeError as exc:
                    msg = str(exc)
                    if any(tok in msg for tok in ("SUPPLY_CONSTRAINT", "CONCURRENCY_EXCEEDED", "not available", "No instances")):
                        print(f"[q4-pod] {gpu_type} ({cloud_type}) unavailable, trying next...", flush=True)
                        continue
                    print(f"[q4-pod] Skipping {gpu_type} ({cloud_type}): {msg[:120]}", flush=True)
                    continue

                print(f"[q4-pod] Probing SSH + CUDA >=580 + Host RAM >=64GB + Disk IO on {cand_id} ({gpu_type}, {cloud_type})...", flush=True)
                try:
                    cand_host, cand_port = wait_for_ssh(api_key, cand_id, timeout_s=240)
                    if cand_host.startswith(("213.181.", "216.81.")):
                        print(f"[q4-pod] Skipping throttled storage subnet {cand_host}; terminating {cand_id}...", flush=True)
                        terminate_pod(api_key, cand_id)
                        continue
                    ok = False
                    for _ in range(8):
                        if ssh_run(
                            cand_host,
                            cand_port,
                            "curl -fsSL --max-time 8 -o /dev/null https://pypi.org/simple/vllm/ && "
                            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
                            "python3 -c \""
                            "import os, subprocess, time, mlx.core as mx; "
                            "drv=int(subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip().split('.')[0]); "
                            "assert drv>=580, f'driver {drv}<580'; "
                            "ram_gb=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/(1024**3); "
                            "assert ram_gb>=60, f'host RAM {ram_gb:.1f}GB < 60GB'; "
                            "a=mx.ones((256,256)); mx.eval(a @ a); "
                            "t0=time.time(); f=open('/workspace/.io_probe','wb'); f.write(b'0'*(64*1024*1024)); f.flush(); os.fsync(f.fileno()); f.close(); os.remove('/workspace/.io_probe'); "
                            "mbps=64.0/max(1e-3, time.time()-t0); assert mbps>=80.0, f'slow /workspace IO {mbps:.1f}MB/s'; "
                            "print(f'PREFLIGHT_OK drv={drv} ram={ram_gb:.0f}GB mlx={mx.__version__} io={mbps:.0f}MB/s')\"",
                            timeout_s=45,
                        ) == 0:
                            ok = True
                            break
                        time.sleep(4)
                    if not ok:
                        raise RuntimeError("Preflight failed on candidate")
                    pod_id, host, port, chosen_gpu = cand_id, cand_host, cand_port, f"{gpu_type} ({cloud_type})"
                    break
                except Exception as exc:
                    print(f"[q4-pod] Preflight failed on {cand_id} ({exc}); terminating...", flush=True)
                    try:
                        terminate_pod(api_key, cand_id)
                    except Exception:
                        pass
            if pod_id:
                break
            print("[q4-pod] Waiting 30s for right-sized Hopper capacity...", flush=True)
            time.sleep(30)

        if not pod_id:
            raise RuntimeError("Could not boot a healthy right-sized Hopper pod for Qwen4-35B-A3B")

        init_cmd = """set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi
rm -rf /workspace/loopedqwen
git clone --depth 1 https://github.com/jasontitus/loopedqwen.git /workspace/loopedqwen
mkdir -p /workspace/loopedqwen/tests /workspace/loopedqwen/runs/qwen4_35b_v41/eval_6arm /workspace/loopedqwen/data/qwen4_35b_traces /workspace/loopedqwen/data/v3_bugopt
"""
        assert ssh_run(host, port, init_cmd, timeout_s=180) == 0, "Failed cloning repo on Qwen4 pod"

        # Upload latest local files as belt-and-suspenders parity with HEAD
        files_to_upload = [
            "qwen4_chat_utils.py",
            "qwen4_exp_mlx.py",
            "looped_qwen38_flash.py",
            "looped_head_optim.py",
            "speculative.py",
            "train_loop.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/__init__.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/layers.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/worker_ext.py",
            "scripts/prepare_qwen4_35b_mlx.py",
            "scripts/distill_qwen4_35b_traces.py",
            "scripts/train_flash_loop.py",
            "scripts/train_v3_rlvr.py",
            "scripts/vllm_eval_v4_six_arm.py",
            "scripts/verify_zero_contamination.py",
            "tests/test_qwen4_35b_loop.py",
        ]
        for rel in files_to_upload:
            src_p = str(ROOT / rel)
            assert scp_to(host, port, src_p, f"/workspace/loopedqwen/{rel}") == 0, f"Failed scp of {rel}"

        max_secs = int(args.max_hours * 3600)
        oci_overlay_py = """
import json, os, re, shutil, sys, tarfile, urllib.request
from pathlib import Path

dst_sp = Path(sys.argv[1])
dst_cuda = Path(sys.argv[2])
dst_sp.mkdir(parents=True, exist_ok=True)
dst_cuda.mkdir(parents=True, exist_ok=True)
repo = "vllm/vllm-openai"
tag = "qwen4"
tok = json.loads(urllib.request.urlopen(
    f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull", timeout=30
).read())["token"]
hdrs = {
    "Authorization": f"Bearer {tok}",
    "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json",
}
req = urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}", headers=hdrs)
m = json.loads(urllib.request.urlopen(req, timeout=30).read())
if "manifests" in m:
    amd = next(x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64")
    req2 = urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/manifests/{amd['digest']}", headers=hdrs)
    m = json.loads(urllib.request.urlopen(req2, timeout=30).read())

layers = m.get("layers", [])
print(f"[oci-qwen4] Streaming {len(layers)} layers from {repo}:{tag} into {dst_sp} & {dst_cuda} ...", flush=True)
sp_pat = re.compile(r"^usr/local/lib/python3\\.14/(?:dist|site)-packages/(.+)$")
cuda_pat = re.compile(r"^usr/local/cuda(?:-13(?:\\.\\d+)?)?/targets/x86_64-linux/lib/(.+)$")

def _match_root(path_s):
    m1 = sp_pat.match(path_s)
    if m1:
        return dst_sp, m1.group(1)
    m2 = cuda_pat.match(path_s)
    if m2:
        return dst_cuda, m2.group(1)
    return None, ""

tmp_tar = Path("/workspace/_oci_layer.tar.gz")
for idx, lyr in enumerate(layers):
    sz_mb = lyr.get("size", 0) / (1024 ** 2)
    if sz_mb < 0.05:
        continue
    url = f"https://registry-1.docker.io/v2/{repo}/blobs/{lyr['digest']}"
    tok = json.loads(urllib.request.urlopen(
        f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull", timeout=30
    ).read())["token"]
    b_req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
    with urllib.request.urlopen(b_req, timeout=300) as resp, open(tmp_tar, "wb") as out_f:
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
    except tarfile.ReadError:
        pass
    finally:
        if tmp_tar.exists():
            tmp_tar.unlink()
    if extracted:
        print(f"  [oci-qwen4] layer {idx+1}/{len(layers)} ({sz_mb:.1f}MB): extracted {extracted} files", flush=True)
"""

        distill_block = "" if (args.skip_distill or args.eval_only) else f"""
echo "================ STAGE 1: On-Policy Execution-Verified Qwen4-35B Trace Distillation ================"
python3 -c "
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
try:
    p = hf_hub_download(repo_id='{args.hf_staging_repo}', filename='{args.hf_out_prefix}/data/sft_verified_qwen4_35b.jsonl')
    Path('data/qwen4_35b_traces').mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, 'data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl')
    print('[presync-traces] Restored existing partial/complete Qwen4 trace file!')
except Exception:
    pass
"
/opt/vllm/bin/vllm-python -u scripts/distill_qwen4_35b_traces.py \\
  --model "{args.hf_model}" \\
  --code-pool data/v3_bugopt/rlvr_pool.jsonl \\
  --eval-cache runs/qwen4_35b_v41/eval_6arm/_bench_cache \\
  --out data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl \\
  --n-code {args.n_code} \\
  --n-bugfix {args.n_bugfix} \\
  --n-math {args.n_math} \\
  --n-agent {args.n_agent} \\
  --k-think 3 \\
  --min-think-chars 400
python3 -u -c "
import json
from pathlib import Path
from scripts.verify_zero_contamination import build_eval_index, check_text_contaminated
_, eh, g2s, dhf = build_eval_index(Path('runs/qwen4_35b_v41/eval_6arm/_bench_cache'))
p = Path('data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl')
kept, dropped = [], 0
for ln in p.read_text().splitlines():
    if not ln.strip(): continue
    r = json.loads(ln)
    bad, _ = check_text_contaminated(r.get('prompt',''), (r.get('reasoning','') + '\\n' + r.get('answer','')), eh, g2s, dhf)
    if bad: dropped += 1
    else: kept.append(ln)
p.write_text('\\n'.join(kept) + '\\n')
print(f'[ZERO-CONTAMINATION-QWEN4-TRACES PASS] kept={{len(kept)}}, dropped={{dropped}}')
assert len(kept) >= 400, f'Too few verified Qwen4 traces: {{len(kept)}}'
"
sync_hf_dir "data/qwen4_35b_traces" "{args.hf_out_prefix}/data"
"""

        train_block = f"""
echo "=== Downloading completed Qwen4-35B checkpoints from {args.hf_staging_repo}/{args.hf_out_prefix} ==="
mkdir -p runs/qwen4_35b_v41/stage2_phase_b runs/qwen4_35b_v41/stage3_rlvr
python3 -c "
import shutil
from huggingface_hub import hf_hub_download
for sub, stem, dst in [
    ('stage2_phase_b', 'ckpt_best', 'runs/qwen4_35b_v41/stage2_phase_b'),
    ('stage3_rlvr', 'ckpt_final', 'runs/qwen4_35b_v41/stage3_rlvr'),
]:
    for ext in ('.safetensors', '.json'):
        p = hf_hub_download(repo_id='{args.hf_staging_repo}', filename=f'{args.hf_out_prefix}/runs/{{sub}}/{{stem}}{{ext}}')
        shutil.copy2(p, f'{{dst}}/{{stem}}{{ext}}')
"
Q4_SFT_BEST="runs/qwen4_35b_v41/stage2_phase_b/ckpt_best.safetensors"
Q4_FINAL_CKPT="runs/qwen4_35b_v41/stage3_rlvr/ckpt_final.safetensors"
""" if args.eval_only else f"""
echo "================ STAGE 2A: Streaming FP8 -> 4-bit MLX + SSD N-gram Sidecar + Frozen-LoRA Gate Opening ({args.steps_phase_a} steps) ================"
python3 -u scripts/prepare_qwen4_35b_mlx.py \\
  --src "{args.hf_model}" \\
  --dst /workspace/qwen4_35b_mlx4bit

VRAM_GB=$(python3 -c "import subprocess; print(int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).splitlines()[0])//1024)")
TRAIN_MEM_GB=$(python3 -c "v=$VRAM_GB; print(min(115, max(72, v-6)))")
SFT_SEQ_LEN=$(python3 -c "v=$VRAM_GB; print(4096 if v >= 86 else 3584)")
echo "[q4-sizing] VRAM_GB=${{VRAM_GB}}GB -> TRAIN_MEM_GB=${{TRAIN_MEM_GB}}GB, SFT_SEQ_LEN=${{SFT_SEQ_LEN}}"

python3 -u scripts/train_flash_loop.py \\
  --model /workspace/qwen4_35b_mlx4bit \\
  --code-data data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl \\
  --cot-ret data/gsm8k_train.parquet \\
  --ext-coding-frac 0.90 --drop-truncated --respect-item-thinking --match-effort-to-len \\
  --delta-rms-match --freeze-lora-steps {args.steps_phase_a} \\
  --steps {args.steps_phase_a} --grad-accum 4 --seq-len "$SFT_SEQ_LEN" --delta-chunk-size 64 \\
  --gate-lr 2.0e-3 --lr 2.0e-4 --lora-lr 2.0e-5 \\
  --lam-kl 0.14 --kl-on-all --lam-mtp 0.0 --lam-stop 0.0 \\
  --lam-margin 0.0 --lam-prog 0.0 \\
  --t2-prob 0.40 --max-train-passes 3 \\
  --val-every 75 --val-n 20 --ckpt-every 75 --memory-limit-gb "$TRAIN_MEM_GB" \\
  --post-ckpt-cmd "python3 scripts/sync_ckpt_hf.py {{ckpt}} {args.hf_staging_repo} {args.hf_out_prefix}/runs/stage2_phase_a" \\
  --out runs/qwen4_35b_v41/stage2_phase_a
sync_hf_dir "runs/qwen4_35b_v41/stage2_phase_a" "{args.hf_out_prefix}/runs/stage2_phase_a"

if [ -f runs/qwen4_35b_v41/stage2_phase_a/ckpt_best.safetensors ]; then
  Q4_PHASE_A_CKPT="runs/qwen4_35b_v41/stage2_phase_a/ckpt_best.safetensors"
else
  Q4_PHASE_A_CKPT="runs/qwen4_35b_v41/stage2_phase_a/ckpt_{args.steps_phase_a}.safetensors"
fi

echo "================ STAGE 2B: Progressive Open-Channel Joint SFT + Qwen4MoeMTP ({args.steps_phase_b} steps, T=3<T=2<d=1) ================"
python3 -u scripts/train_flash_loop.py \\
  --model /workspace/qwen4_35b_mlx4bit \\
  --resume "$Q4_PHASE_A_CKPT" \\
  --mtp-weights /workspace/qwen4_35b_mlx4bit/model-mtp.safetensors \\
  --mtp-lora-rank 16 \\
  --code-data data/qwen4_35b_traces/sft_verified_qwen4_35b.jsonl \\
  --cot-ret data/gsm8k_train.parquet \\
  --ext-coding-frac 0.92 --drop-truncated --respect-item-thinking --match-effort-to-len \\
  --delta-rms-match --freeze-lora-steps 0 --anchor-dropout 0.20 \\
  --lam-margin 0.35 --state-margin 0.025 \\
  --lam-prog 0.45 --prog-margin 0.012 \\
  --elide-think-prob 0.35 --elide-think-frac 0.20 \\
  --steps {args.steps_phase_b} --grad-accum 4 --seq-len "$SFT_SEQ_LEN" --delta-chunk-size 64 \\
  --gate-lr 4.0e-4 --lr 1.2e-4 --lora-lr 2.0e-5 \\
  --lam-kl 0.14 --kl-on-all --lam-mtp 0.12 --lam-stop 0.0 \\
  --t2-prob 0.35 --max-train-passes 3 \\
  --val-every 150 --val-n 24 --ckpt-every 150 --memory-limit-gb "$TRAIN_MEM_GB" \\
  --post-ckpt-cmd "python3 scripts/sync_ckpt_hf.py {{ckpt}} {args.hf_staging_repo} {args.hf_out_prefix}/runs/stage2_phase_b" \\
  --out runs/qwen4_35b_v41/stage2_phase_b
sync_hf_dir "runs/qwen4_35b_v41/stage2_phase_b" "{args.hf_out_prefix}/runs/stage2_phase_b"

if [ -f runs/qwen4_35b_v41/stage2_phase_b/ckpt_best.safetensors ]; then
  Q4_SFT_BEST="runs/qwen4_35b_v41/stage2_phase_b/ckpt_best.safetensors"
else
  Q4_SFT_BEST="runs/qwen4_35b_v41/stage2_phase_b/ckpt_{args.steps_phase_b}.safetensors"
fi

echo "================ STAGE 3: Multi-Domain Progressive Contrastive GSPO RLVR ({args.rlvr_prompts} prompts, {args.steps_rlvr} steps) ================"
python3 -u scripts/train_v3_rlvr.py \\
  --phase all \\
  --vllm-python /opt/vllm/bin/vllm-python \\
  --model "{args.hf_model}" \\
  --mlx-model /workspace/qwen4_35b_mlx4bit \\
  --resume "$Q4_SFT_BEST" \\
  --mtp-weights /workspace/qwen4_35b_mlx4bit/model-mtp.safetensors \\
  --rlvr-pool data/v3_bugopt/rlvr_pool.jsonl \\
  --cot-ret data/gsm8k_train.parquet \\
  --num-prompts {args.rlvr_prompts} \\
  --group-size 6 \\
  --t2-prob 0.38 \\
  --multi-domain \\
  --contrast-control-t1 \\
  --contrast-t2 \\
  --steps {args.steps_rlvr} \\
  --seq-len "$SFT_SEQ_LEN" \\
  --gate-lr 6e-5 --lr 3.5e-5 --lora-lr 5e-6 \\
  --lam-kl 0.14 --lam-mtp 0.10 \\
  --memory-limit-gb "$TRAIN_MEM_GB" \\
  --ckpt-every 75 \\
  --post-ckpt-cmd "python3 scripts/sync_ckpt_hf.py {{ckpt}} {args.hf_staging_repo} {args.hf_out_prefix}/runs/stage3_rlvr" \\
  --out runs/qwen4_35b_v41/stage3_rlvr
sync_hf_dir "runs/qwen4_35b_v41/stage3_rlvr" "{args.hf_out_prefix}/runs/stage3_rlvr"
Q4_FINAL_CKPT="runs/qwen4_35b_v41/stage3_rlvr/ckpt_final.safetensors"
"""

        remote_script = f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f /etc/rp_environment ]; then set -a; source /etc/rp_environment; set +a; fi
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME=/workspace/.cache/huggingface
export PYTHONPATH="/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen:${{PYTHONPATH:-}}"
if [ -r /proc/1/environ ]; then
  eval "$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^(GITHUB_TOKEN|HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=' | sed 's/^/export /')" || true
fi

sync_hf_dir() {{
  local subdir="$1"
  local remote_path="$2"
  python3 -c "
import time
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi()
d = Path('/workspace/loopedqwen') / '$subdir'
if d.exists():
    for attempt in range(3):
        try:
            api.upload_folder(
                folder_path=str(d),
                path_in_repo='$remote_path',
                repo_id='{args.hf_staging_repo}',
                ignore_patterns=['_*', '*_bench_cache*', '*_tmp_vllm*'],
            )
            break
        except Exception as e:
            print(f'[sync_hf_dir retry {{attempt+1}}]', e)
            time.sleep(5 * (attempt + 1))
" || true
}}

self_terminate() {{
  local ec=$?
  echo "$ec" > /workspace/qwen4_pipeline.rc
  echo "[q4-pod] Exiting ($ec). Uploading final logs/checkpoints & self-terminating pod ${{RUNPOD_POD_ID}}..."
  sync_hf_dir "data/qwen4_35b_traces" "{args.hf_out_prefix}/data"
  sync_hf_dir "runs/qwen4_35b_v41" "{args.hf_out_prefix}/runs"
  python3 -c "
import os, json, urllib.request
from pathlib import Path
try:
    from huggingface_hub import HfApi
    lp = Path('/workspace/qwen4_pipeline.log')
    if lp.exists():
        HfApi().upload_file(path_or_fileobj=str(lp), path_in_repo='{args.hf_out_prefix}/qwen4_pipeline.log', repo_id='{args.hf_staging_repo}')
except Exception as e:
    print('log upload warn:', e)
key = os.environ.get('RUNPOD_API_KEY', '')
pid = os.environ.get('RUNPOD_POD_ID', '')
if key and pid:
    req = urllib.request.Request(
        f'https://api.runpod.io/graphql?api_key={{key}}',
        data=json.dumps({{'query': 'mutation(\\$id: String!) {{ podTerminate(input: {{podId: \\$id}}) }}', 'variables': {{'id': pid}}}}).encode(),
        headers={{'Content-Type': 'application/json', 'User-Agent': 'qwen4-progressive-self-terminate'}},
    )
    try:
        urllib.request.urlopen(req, timeout=20).read()
        print('[q4-pod] Self-terminated pod', pid)
    except Exception as e:
        print('[q4-pod] Self-terminate error:', e)
" || true
}}
trap 'exit 143' TERM INT
trap self_terminate EXIT

cd /workspace/loopedqwen

echo "=== STAGE 0: Install tiktoken/xgrammar, build /opt/vllm (with Qwen4 OCI fallback), & run Unit Gate ==="
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
export UV_CACHE_DIR=/workspace/.uv_cache
export UV_LINK_MODE=copy
export UV_CONCURRENT_DOWNLOADS=10
export UV_HTTP_TIMEOUT=90

pip install -q --no-warn-script-location tiktoken xgrammar hf_transfer pyarrow safetensors huggingface_hub || uv pip install --system tiktoken xgrammar hf_transfer pyarrow safetensors huggingface_hub

echo "[q4-pod] Populating /opt/vllm (Python 3.14) directly from official docker.io/vllm/vllm-openai:qwen4..."
cat <<'EOF_OCI_PY' > /tmp/overlay_qwen4_vllm.py
{oci_overlay_py}
EOF_OCI_PY
uv venv /opt/vllm --python 3.14 --clear
python3 -u /tmp/overlay_qwen4_vllm.py /opt/vllm/lib/python3.14/site-packages /opt/vllm/cuda_lib64
for cand in /usr/local/nvidia/lib64/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1; do
  if [ -e "$cand" ]; then
    ln -sf "$cand" /opt/vllm/cuda_lib64/libcuda.so
    ln -sf "$cand" /opt/vllm/cuda_lib64/libcuda.so.1
    break
  fi
done
cat <<'EOF_VP' > /opt/vllm/bin/vllm-python
#!/usr/bin/env bash
NV_LIBS=$(find /opt/vllm/lib/python3.14/site-packages/nvidia -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd: - || true)
export LD_LIBRARY_PATH="/opt/vllm/lib/python3.14/site-packages/torch/lib:${{NV_LIBS}}:/opt/vllm/cuda_lib64:${{LD_LIBRARY_PATH:-}}"
if ! /opt/vllm/bin/python -c "import hf_transfer" >/dev/null 2>&1; then
  unset HF_HUB_ENABLE_HF_TRANSFER
fi
exec /opt/vllm/bin/python "$@"
EOF_VP
chmod +x /opt/vllm/bin/vllm-python

for pkg_spec in "hf_transfer:hf_transfer" "pyarrow:pyarrow" "tiktoken:tiktoken" "xgrammar:xgrammar"; do
  mod_name="${{pkg_spec%%:*}}"
  whl_name="${{pkg_spec##*:}}"
  if ! /opt/vllm/bin/vllm-python -c "import ${{mod_name}}" >/dev/null 2>&1; then
    uv pip install --python /opt/vllm/bin/python --no-deps "${{whl_name}}" || true
  fi
done

uv pip install --python /opt/vllm/bin/python --no-deps /workspace/loopedqwen/vllm_looped_qwen38
python3 -m unittest tests/test_qwen4_35b_loop.py
/opt/vllm/bin/vllm-python -c "
import torch
assert torch.cuda.is_available(), 'torch.cuda not available in /opt/vllm'
_x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16) @ torch.randn(64, 64, device='cuda', dtype=torch.bfloat16)
torch.cuda.synchronize()
import vllm.models.qwen4_exp.nvidia.model as vq4_nv
from vllm.plugins import load_general_plugins
from vllm import ModelRegistry
load_general_plugins()
archs = ModelRegistry.get_supported_archs()
assert 'LoopedQwen4MoeForCausalLM' in archs, f'Missing LoopedQwen4MoeForCausalLM in {{archs}}'
from vllm_looped_qwen38.modeling_looped_qwen4_exp import (
    LoopedQwen4MoeModel,
    LoopedQwen4MoeForCausalLM,
    LoopedQwen4MoeForConditionalGeneration,
)
print(f'[QWEN4-VLLM-PLUGIN-GATE PASS] Python 3.14 + torch={{torch.__version__}} + {{LoopedQwen4MoeForCausalLM.__name__}} bound onto {{vq4_nv.__name__}}!')
"

echo "=== Pre-fetching Qwen4-35B-A3B-FP8 + scrubbed prompt pools ==="
mkdir -p data/v3_bugopt runs/qwen4_35b_v41/eval_6arm
python3 -c "
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download('{args.hf_model}')
for fname in ['rlvr_pool.jsonl', 'gsm8k_train.parquet']:
    hf_hub_download(repo_id='{args.hf_staging_repo}', filename=f'v3_data/{{fname}}', local_dir='data/v3_bugopt')
try:
    dl = Path(snapshot_download(repo_id='{args.hf_staging_repo}', allow_patterns=['{args.hf_out_prefix}/runs/eval_6arm/*.summary.json', '{args.hf_out_prefix}/runs/eval_6arm/*.jsonl']))
    se = dl / '{args.hf_out_prefix}' / 'runs' / 'eval_6arm'
    if se.exists():
        for fp in se.glob('*'):
            if fp.is_file():
                shutil.copy2(fp, Path('runs/qwen4_35b_v41/eval_6arm') / fp.name)
except Exception:
    pass
"
mv data/v3_bugopt/v3_data/* data/v3_bugopt/ || true
cp -f data/v3_bugopt/gsm8k_train.parquet data/gsm8k_train.parquet
python3 -u scripts/verify_zero_contamination.py --cache-dir runs/qwen4_35b_v41/eval_6arm/_bench_cache --scrub-in-place --strict

{distill_block}
{train_block}

echo "================ STAGE 4: Paired 4-Arm vLLM Evaluation (T=3+CD vs d=1 vs Stock vs T=2+CD + LCBv6 all33) ================"
export VLLM_EVAL_HF_SYNC_REPO="{args.hf_staging_repo}"
export VLLM_EVAL_HF_SYNC_PREFIX="{args.hf_out_prefix}"
/opt/vllm/bin/vllm-python -u scripts/vllm_eval_v4_six_arm.py \\
  --model "{args.hf_model}" \\
  --v41-sft-ckpt "$Q4_SFT_BEST" \\
  --v41-ckpt "$Q4_FINAL_CKPT" \\
  --think-cap 32768 \\
  --include-dsv41-all33 \\
  --only-arms "{args.only_arms}" \\
  --worker-order "{args.worker_order}" \\
  --out-dir runs/qwen4_35b_v41/eval_6arm
sync_hf_dir "runs/qwen4_35b_v41/eval_6arm" "{args.hf_out_prefix}/runs/eval_6arm"
cp -f runs/qwen4_35b_v41/eval_6arm/SCORECARD_V4.md runs/qwen4_35b_v41/SCORECARD_QWEN4_35B.md || true
sync_hf_dir "runs/qwen4_35b_v41" "{args.hf_out_prefix}/runs"

echo "================ ALL QWEN4-35B STAGES COMPLETE ================"
"""

        launch_cmd = (
            f"cat <<'EOF_Q4_PIPE' > /workspace/run_qwen4_pipeline.sh\n{remote_script}\nEOF_Q4_PIPE\n"
            f"chmod +x /workspace/run_qwen4_pipeline.sh\n"
            f"nohup timeout --signal=TERM {max_secs} bash /workspace/run_qwen4_pipeline.sh > /workspace/qwen4_pipeline.log 2>&1 < /dev/null &\n"
            f"sleep 2 && ps aux | grep run_qwen4_pipeline.sh | grep -v grep\n"
        )
        assert ssh_run(host, port, launch_cmd, timeout_s=60) == 0, "Failed launching /workspace/run_qwen4_pipeline.sh"
        print(
            f"[q4-pod] Detached Qwen4-35B-A3B pipeline running on {chosen_gpu} pod {pod_id} ({host}:{port}, max_hours={args.max_hours})!",
            flush=True,
        )

        deadline = t_start + max_secs + 240
        while time.time() < deadline:
            time.sleep(60)
            exists, running = pod_is_running(api_key, pod_id)
            if not exists:
                print(f"[poll {(time.time()-t_start)/60:.1f}m] Pod {pod_id} self-terminated cleanly!", flush=True)
                break
            if not running:
                print(f"[poll {(time.time()-t_start)/60:.1f}m] Pod {pod_id} entered EXITED state; terminating cleanly!", flush=True)
                break
            try:
                out = ssh_run_capture(host, port, "tail -n 3 /workspace/qwen4_pipeline.log 2>/dev/null | tr '\\n' ' | ' | tail -c 380")
                print(f"[poll {(time.time()-t_start)/60:.1f}m] {out}", flush=True)
            except Exception:
                print(f"[poll {(time.time()-t_start)/60:.1f}m] (SSH transient blip; pod {pod_id} RUNNING)", flush=True)

    finally:
        if pod_id:
            try:
                terminate_pod(api_key, pod_id)
            except Exception:
                pass
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=args.hf_staging_repo,
                allow_patterns=[f"{args.hf_out_prefix}/**"],
                local_dir=str(local_out),
            )
        except Exception as exc:
            print(f"[q4-pod] Local download warn: {exc}", flush=True)


def ssh_run_capture(host: str, port: int, cmd: str) -> str:
    import subprocess

    r = subprocess.run(
        [
            "ssh", "-4", "-i", str(Path.home() / ".ssh/id_ed25519"),
            "-p", str(port), "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=12",
            f"root@{host}", cmd,
        ],
        capture_output=True,
        text=True,
        timeout=25,
    )
    return (r.stdout or "").strip()


if __name__ == "__main__":
    main()
