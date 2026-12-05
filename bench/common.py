"""Shared pieces of the chart-benchmark harnesses (GPQA Diamond, HealthBench Professional, ...).

One vLLM engine serves one loop topology (the number of passes is fixed when the CUDA graphs are
captured); adapters are hot-swapped inside that engine through the vendored worker extension, exactly
as `third_party/loopedqwen/scripts/vllm_eval_v4_six_arm.py` does.  Arms are written as

    tag|mode|passes|ckpt      e.g.  stock|stock|1|none
                                    loop_t2|looped|2|/dev/shm/runs/v3_recipe/v31_stopguard/ckpt_200.safetensors
                                    loop_t3|looped|3|/dev/shm/runs/v3_recipe/v31_stopguard/ckpt_200.safetensors
                                    control_t1|control|1|/dev/shm/runs/v3_recipe/control_t1_4k/ckpt_600.safetensors
                                    loopcd_t3|looped|3|<ckpt>|cd_omega=0.15,cd_ref=first

The optional fifth field switches on inference-time LoopCD-Hidden (arXiv:2610.02185) for a looped arm:
`cd_omega` is the extrapolation weight, `cd_ref` the reference pass ("first" = m_0, "prev" = m_{T-2}); the
plugin's RMS matching stays on.  Without the field an arm runs plain T-pass refinement (omega 0.0, what the
adapters were trained for).  LoopCD is applied exactly as the reference six-arm harness applied it
(third_party/loopedqwen/scripts/vllm_eval_v4_six_arm.py): engine-wide, omega for thinking generation and
0.0 for non-thinking (direct) generation -- see activate_arm.

`stock` loads vLLM's own Qwen4 architecture (no plugin); `looped` / `control` load the vendored
`LoopedQwen4MoeForCausalLM` plugin with `VLLM_LOOPED_NUM_PASSES` / `VLLM_LOOPED_CONTROL_T1`.  The engine
settings are the ones `tests/parity_vllm_worker.py` validated on this machine for the BF16 checkpoint
(PLE n-gram table read from the checkpoint files through the page cache).

Sampling follows the Qwen4-35B-A3B model card: thinking mode temperature 1.0 / top_p 0.95 / top_k 20 /
presence 0.0; non-thinking mode temperature 0.7 / top_p 0.80 / top_k 20 / presence 1.5.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party" / "loopedqwen"
for p in (str(VENDOR), str(VENDOR / "scripts"), str(VENDOR / "vllm_looped_qwen38")):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_MODEL = "/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"
LOOP_ARCH = "LoopedQwen4MoeForCausalLM"

# Qwen4-35B-A3B model card ("Best Practices")
SAMPLING_THINK = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
SAMPLING_DIRECT = {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5}


@dataclass(frozen=True)
class ArmSpec:
    tag: str
    mode: str  # stock | looped | control
    passes: int
    ckpt: str  # adapter safetensors or "none"
    cd_omega: float = 0.0  # LoopCD-Hidden extrapolation weight; 0.0 = off (plain T-pass refinement)
    cd_ref: str = "first"  # LoopCD reference pass, "first" (m_0) | "prev" (m_{T-2}); only used when cd_omega > 0

    @staticmethod
    def parse(spec: str) -> "ArmSpec":
        parts = [x.strip() for x in spec.split("|")]
        if len(parts) not in (4, 5):
            raise ValueError(f"arm spec must be tag|mode|passes|ckpt[|cd_omega=<w>,cd_ref=<first|prev>], got {spec!r}")
        tag, mode, passes, ckpt = parts[:4]
        if mode not in ("stock", "looped", "control"):
            raise ValueError(f"unknown arm mode {mode!r} in {spec!r}")
        passes_i = int(passes)
        if mode == "stock" and (passes_i != 1 or ckpt.lower() != "none"):
            raise ValueError(f"stock arm must be passes=1 ckpt=none: {spec!r}")
        if mode == "control" and passes_i != 1:
            raise ValueError(f"control arm runs the single-pass topology (passes=1): {spec!r}")
        if mode in ("looped", "control") and ckpt.lower() != "none" and not Path(ckpt).is_file():
            raise FileNotFoundError(ckpt)
        cd_omega, cd_ref = 0.0, "first"
        if len(parts) == 5:
            cd_omega, cd_ref = parse_loopcd_field(parts[4], spec)
            if mode != "looped":
                raise ValueError(f"LoopCD needs a looped arm (two or more passes): {spec!r}")
        return ArmSpec(tag, mode, passes_i, ckpt, cd_omega, cd_ref)

    @property
    def loopcd(self) -> bool:
        return self.cd_omega > 0.0

    @property
    def topology(self) -> str:
        """One engine serves one topology; LoopCD's reference pass is fixed at engine start, so it is part of it."""
        if self.mode == "stock":
            return "stock"
        if self.mode == "control":
            return "control_t1"
        return f"T{self.passes}" + (f"+loopcd({self.cd_omega:g},{self.cd_ref})" if self.loopcd else "")

    @property
    def loopcd_desc(self) -> str:
        return (f"on (omega {self.cd_omega:g}, ref {self.cd_ref}, thinking generation only)" if self.loopcd
                else "off (omega 0.0)")


def parse_loopcd_field(field: str, spec: str = "") -> Tuple[float, str]:
    """Parse `cd_omega=<w>,cd_ref=<first|prev>` (both keys required, omega > 0; omit the field for LoopCD off).
    bench/run_arm_sweep.sh and bench/automationbench.sh apply the same rules in bash."""
    kv: Dict[str, str] = {}
    for part in field.split(","):
        if "=" not in part:
            raise ValueError(f"LoopCD field must be cd_omega=<w>,cd_ref=<first|prev>, got {field!r} in {spec!r}")
        k, v = (x.strip() for x in part.split("=", 1))
        if k in kv:
            raise ValueError(f"LoopCD field repeats {k}: {field!r} in {spec!r}")
        kv[k] = v
    if set(kv) != {"cd_omega", "cd_ref"}:
        raise ValueError(f"LoopCD field needs exactly cd_omega and cd_ref, got {sorted(kv)} in {spec!r}")
    omega = float(kv["cd_omega"])
    if not (math.isfinite(omega) and omega > 0.0):
        raise ValueError(f"cd_omega must be a finite number > 0 (omit the field for LoopCD off): {spec!r}")
    if kv["cd_ref"] not in ("first", "prev"):
        raise ValueError(f"cd_ref must be first or prev: {spec!r}")
    return omega, kv["cd_ref"]


def parse_arms(specs: Sequence[str]) -> List[ArmSpec]:
    arms = [ArmSpec.parse(s) for s in specs]
    topos = {a.topology for a in arms}
    if len(topos) != 1:
        raise ValueError(f"one engine serves one topology; got {sorted(topos)} -- run them as separate jobs")
    tags = [a.tag for a in arms]
    if len(set(tags)) != len(tags):
        raise ValueError(f"duplicate arm tags: {tags}")
    return arms


def _ple_host_for(model_dir: str) -> bool:
    cfg_path = Path(model_dir) / "config.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text()).get("quantization_config") is None
    return True


def build_engine(
    model_dir: str,
    arms: Sequence[ArmSpec],
    *,
    max_model_len: int,
    max_num_seqs: int,
    gpu_mem: float = 0.90,
    seed: int = 0,
    ple_disk: bool = True,
):
    """Create the vLLM engine for the arms' (single) topology; returns (llm, tokenizer)."""
    first = arms[0]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    for k in list(os.environ):
        if k.startswith("VLLM_LOOPED_"):
            del os.environ[k]
    if first.mode != "stock":
        init_ckpt = next((a.ckpt for a in arms if a.ckpt.lower() != "none"), "none")
        os.environ["VLLM_LOOPED_CKPT"] = init_ckpt
        os.environ["VLLM_LOOPED_NO_AUTO_DOWNLOAD"] = "1"
        # LoopCD-Hidden omega / reference pass as the arm asks (0.0 = off: plain T-pass refinement is what was
        # trained); the plugin reads both at engine start, activate_arm re-asserts omega per arm through the RPC
        os.environ["VLLM_LOOPED_CD_OMEGA"] = f"{first.cd_omega:g}" if first.loopcd else "0.0"
        if first.loopcd:
            os.environ["VLLM_LOOPED_CD_REF"] = first.cd_ref
        if first.mode == "control":
            os.environ["VLLM_LOOPED_CONTROL_T1"] = "1"
            os.environ["VLLM_LOOPED_NUM_PASSES"] = "1"
        else:
            os.environ["VLLM_LOOPED_NUM_PASSES"] = str(first.passes)

    from vllm import LLM

    from qwen4_chat_utils import load_tokenizer_safe

    tok = load_tokenizer_safe(model_dir, local_files_only=True)
    ple_host = _ple_host_for(model_dir)
    llm_kw: Dict[str, Any] = dict(
        model=model_dir,
        trust_remote_code=True,
        dtype="auto",
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_mem,
        enable_prefix_caching=False,
        seed=seed,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
        additional_config={"gdn_prefill_backend": "triton"},
        enable_flashinfer_autotune=False,
        attention_config={"indexer_kv_dtype": "fp8"},
        engram_config={"cpu_offload": ple_host, "disk_offload": bool(ple_disk and ple_host), "dp_shared_memory": False},
    )
    if first.mode != "stock":
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        if LOOP_ARCH not in ModelRegistry.get_supported_archs():
            raise RuntimeError(f"{LOOP_ARCH} not registered -- is the vendored plugin installed in /opt/vllm?")
        llm_kw["hf_overrides"] = {"architectures": [LOOP_ARCH]}
        llm_kw["worker_extension_cls"] = "vllm_looped_qwen38.worker_ext.LoopedWorkerExtension"
    t0 = time.time()
    llm = LLM(**llm_kw)
    print(f"[bench] engine ready for topology {first.topology} in {time.time() - t0:.0f}s", flush=True)
    return llm, tok


def _worker_loop_cd_state(worker) -> Dict[str, Any]:
    """Runs inside every vLLM worker (collective_rpc callable): the plugin's effective loop / LoopCD configuration."""
    lm = worker._unwrap_causal_lm()
    model = getattr(lm, "model", lm)
    cfg = getattr(model, "loop_cfg", None)
    out: Dict[str, Any] = {}
    for k in ("num_passes", "mode", "loop_cd_omega", "loop_cd_ref", "loop_cd_rms_match", "loop_cd_thinking",
              "loop_cd_outlier_thresh", "think_start_token_id", "think_end_token_id"):
        if cfg is not None and hasattr(cfg, k):
            out[k] = getattr(cfg, k)
    for b in ("cd_omega_buf", "cd_thinking_buf"):
        t = getattr(model, b, None)
        if t is not None:
            out[b] = float(t.float().item())
    return out


def loop_cd_state(llm) -> Any:
    """The plugin's effective LoopCD configuration as the workers report it (evidence for the logs / protocol)."""
    try:
        states = llm.collective_rpc(_worker_loop_cd_state)
    except Exception as e:  # a readback, not control: never fail a run on it
        return f"readback unavailable ({type(e).__name__}: {e})"
    return states[0] if states and all(s == states[0] for s in states) else states


def activate_arm(llm, arm: ArmSpec, *, thinking: bool = True) -> None:
    """Hot-swap the adapter weights for `arm` (no-op for the stock engine) and set its LoopCD state.

    LoopCD-Hidden is applied the way the reference six-arm harness applied it (third_party/loopedqwen/scripts/
    vllm_eval_v4_six_arm.py): engine-wide, omega for thinking generation and 0.0 for non-thinking (direct)
    generation, so a LoopCD arm's thinking and direct suites are generated in separate batches.  Arms without
    LoopCD keep omega 0.0 whatever `thinking` is (unchanged behaviour).
    """
    if arm.mode == "stock":
        return
    llm.collective_rpc("reload_loop_adapters", args=(arm.ckpt,))
    if arm.mode == "looped":
        omega = float(arm.cd_omega) if thinking else 0.0
        llm.collective_rpc("set_loop_cd_omega", args=(omega,))
        if arm.loopcd:
            llm.collective_rpc("set_loop_cd_thinking", args=(bool(thinking),))
            print(f"[bench] {arm.tag}: LoopCD omega={omega:g} ref={arm.cd_ref} for thinking={thinking}; "
                  f"engine reports {loop_cd_state(llm)}", flush=True)


def chat_prompt(tok, messages: List[dict], *, thinking: bool, effort: Optional[str]) -> Tuple[Dict[str, List[int]], int]:
    from qwen4_chat_utils import render_chat_ids

    ids = render_chat_ids(
        tok,
        messages,
        add_generation_prompt=True,
        enable_thinking=thinking,
        reasoning_effort=effort if thinking else None,
    )
    return {"prompt_token_ids": ids}, len(ids)


def generate(
    llm,
    tok,
    prompt_objs: Sequence[Dict[str, List[int]]],
    prompt_lens: Sequence[int],
    *,
    thinking: bool,
    max_tokens: int,
    max_model_len: int,
    greedy: bool = False,
    seed_base: int = 42,
    sampling: Optional[Dict[str, Any]] = None,
) -> List[dict]:
    """Generate one completion per prompt; returns dicts with text (with <think> kept), tokens, finish.

    `sampling` overrides the model-card defaults (e.g. a vendored suite's own temperature / top_p /
    top_k); `top_k <= 0` disables top-k.  `greedy` forces temperature 0 (no seed).
    """
    from vllm import SamplingParams

    from qwen4_chat_utils import decode_tokens_keep_think

    base = dict(SAMPLING_THINK if thinking else SAMPLING_DIRECT)
    if sampling:
        base.update(sampling)
        if base.get("top_k", 1) is not None and base.get("top_k", 1) <= 0:
            base.pop("top_k")
    sps = []
    for i, plen in enumerate(prompt_lens):
        req_max = max(64, min(int(max_tokens), max_model_len - plen - 16))
        kw: Dict[str, Any] = {"max_tokens": req_max, "skip_special_tokens": False}
        if greedy or float(base.get("temperature", 1.0)) <= 0.0:
            kw["temperature"] = 0.0
        else:
            kw.update(base)
            kw["seed"] = seed_base + i
        sps.append(SamplingParams(**kw))
    t0 = time.perf_counter()
    outs = llm.generate(list(prompt_objs), sps)
    wall = time.perf_counter() - t0
    rows = []
    for o in outs:
        g = o.outputs[0]
        raw = decode_tokens_keep_think(tok, g.token_ids, g.text)
        if thinking and not raw.lstrip().startswith("<think>"):
            raw = "<think>\n" + raw
        rows.append({"text": raw, "tokens": len(g.token_ids), "finish": str(g.finish_reason or "stop")})
    tot = sum(r["tokens"] for r in rows)
    print(f"[bench] generated {len(rows)} completions, {tot:,} tokens in {wall:.0f}s ({tot / max(wall, 1e-6):,.0f} tok/s)", flush=True)
    return rows


def split_think(text: str) -> Tuple[str, str]:
    """Return (reasoning, answer) from a completion that may carry a <think>...</think> block."""
    if "</think>" in text:
        head, _, tail = text.partition("</think>")
        return head.replace("<think>", "", 1).strip(), tail.strip()
    if text.lstrip().startswith("<think>"):
        return text.replace("<think>", "", 1).strip(), ""
    return "", text.strip()


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[dict]:
    # split on "\n" only: str.splitlines() also breaks on U+2028 / U+0085 etc., which occur inside
    # the multilingual HealthBench strings
    return [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()]
