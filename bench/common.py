"""Shared pieces of the chart-benchmark harnesses (GPQA Diamond, HealthBench Professional, ...).

One vLLM engine serves one loop topology (the number of passes is fixed when the CUDA graphs are
captured); adapters are hot-swapped inside that engine through the vendored worker extension, exactly
as `third_party/loopedqwen/scripts/vllm_eval_v4_six_arm.py` does.  Arms are written as

    tag|mode|passes|ckpt      e.g.  stock|stock|1|none
                                    loop_t2|looped|2|/dev/shm/runs/v3_recipe/v31_stopguard/ckpt_200.safetensors
                                    loop_t3|looped|3|/dev/shm/runs/v3_recipe/v31_stopguard/ckpt_200.safetensors
                                    control_t1|control|1|/dev/shm/runs/v3_recipe/control_t1_4k/ckpt_600.safetensors
                                    loopcd_t3|looped|3|<ckpt>|cd_omega=0.15,cd_ref=first
                                    abl_nople|stock|1|none|ple=off
                                    abl_qsa8k|stock|1|none|qsa_budget=8192

The optional fifth field is a comma-separated list of key=value options (parse_arm_options; bench/run_arm_sweep.sh and
bench/automationbench.sh apply the same rules in bash):

  cd_omega=<w>,cd_ref=<first|prev>  inference-time LoopCD-Hidden (arXiv:2610.02185) for a looped arm: `cd_omega` is the
        extrapolation weight, `cd_ref` the reference pass ("first" = m_0, "prev" = m_{T-2}); the plugin's RMS matching
        stays on.  Without it an arm runs plain T-pass refinement (omega 0.0, what the adapters were trained for).
        LoopCD is applied exactly as the reference six-arm harness applied it (third_party/loopedqwen/scripts/
        vllm_eval_v4_six_arm.py): engine-wide, omega for thinking generation and 0.0 for non-thinking (direct)
        generation -- see activate_arm.
  ple=off          Rapid-MLX ablation: the PLE n-gram layer's contribution is knocked out at inference (the layer still
        runs; its output is replaced by its input).  Env VLLM_QWEN4_ABLATE_PLE=1, applied by the vendored plugin's
        `qwen4_ablation` module in every engine process (vllm_looped_qwen38/qwen4_ablation.py).
  qsa_budget=<N>|dense   Rapid-MLX ablation: the QSA indexer budget (the checkpoint's is 2048 tokens).  Set through vLLM's
        hf_overrides (text_config.indexer_budget) and verified in the workers (env VLLM_QWEN4_QSA_BUDGET=<N>).  This vLLM
        build's top-k kernels support k = 512 / 1024 / 2048 blocks only, i.e. budgets 2048 / 4096 / 8192; the study's arm is
        8192 (dense attention for sequences up to 8192 tokens, 4x the sparse budget beyond; the indexer still runs).  `dense`
        = the engine's max_model_len rounded up to the compress ratio: it only builds when max_model_len <= 8192.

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
# The official FP8 checkpoint (block-wise fp8, weight_block_size [128, 128], dynamic activation scales; tokenizer, chat template and
# generation config byte-identical to the BF16 snapshot, verified 2026-12-05): the base of the FP8 serving pass (author's
# instructions of 2026-12-05, "run everything in fp8 to compare the results" / "you don't have to train it ... just load the
# trained ones with fp8"): every arm is served again from this checkpoint with its adapter unchanged; nothing is retrained.
FP8_MODEL = "/dev/shm/hf/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
BASES = {"bf16": DEFAULT_MODEL, "fp8": FP8_MODEL}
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
    ple: str = "on"  # "on" | "off": Rapid-MLX ablation, PLE n-gram contribution knocked out at inference
    qsa_budget: str = ""  # "" (the checkpoint's 2048) | an integer (the kernels take 2048 / 4096 / 8192) | "dense" (= the context length; builds only up to 8192)
    base: str = "bf16"  # "bf16" (the study's BF16 snapshot) | "fp8" (the official FP8 checkpoint: the FP8 serving pass, same adapters)
    kv: str = "auto"  # "auto" (KV cache in the model dtype, BF16) | "fp8" (vLLM kv_cache_dtype fp8: the released model card's serving recipe)

    @staticmethod
    def parse(spec: str) -> "ArmSpec":
        parts = [x.strip() for x in spec.split("|")]
        if len(parts) not in (4, 5):
            raise ValueError(f"arm spec must be tag|mode|passes|ckpt[|key=value,...] (see parse_arm_options), got {spec!r}")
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
        opts = parse_arm_options(parts[4], spec) if len(parts) == 5 else {}
        cd_omega = float(opts.get("cd_omega", 0.0))
        cd_ref = str(opts.get("cd_ref", "first"))
        if cd_omega > 0.0 and mode != "looped":
            raise ValueError(f"LoopCD needs a looped arm (two or more passes): {spec!r}")
        return ArmSpec(tag, mode, passes_i, ckpt, cd_omega, cd_ref, str(opts.get("ple", "on")), str(opts.get("qsa_budget", "")),
                       str(opts.get("base", "bf16")), str(opts.get("kv", "auto")))

    @property
    def loopcd(self) -> bool:
        return self.cd_omega > 0.0

    @property
    def ablated(self) -> bool:
        """Any Rapid-MLX ablation switch on (PLE knocked out and/or a non-default QSA budget)."""
        return self.ple == "off" or bool(self.qsa_budget)

    @property
    def model_dir(self) -> str:
        """The checkpoint directory this arm is served from (BASES)."""
        return BASES[self.base]

    @property
    def base_desc(self) -> str:
        return ("FP8 checkpoint Qwen/Qwen4-35B-A3B-FP8 (block-wise fp8 [128, 128], dynamic activation scales)" if self.base == "fp8"
                else "BF16 snapshot Qwen/Qwen4-35B-A3B")

    def qsa_budget_for(self, max_model_len: int, compress_ratio: int = 4) -> Optional[int]:
        """The indexer budget (tokens) this arm asks for at a given context length; None = the checkpoint's own."""
        if not self.qsa_budget:
            return None
        if self.qsa_budget == "dense":
            return -(-int(max_model_len) // compress_ratio) * compress_ratio
        return int(self.qsa_budget)

    @property
    def topology(self) -> str:
        """One engine serves one topology; LoopCD's reference pass, the ablation switches, the served checkpoint (base) and the
        KV-cache dtype are fixed at engine start, so they are part of it."""
        if self.mode == "stock":
            base = "stock"
        elif self.mode == "control":
            base = "control_t1"
        else:
            base = f"T{self.passes}" + (f"+loopcd({self.cd_omega:g},{self.cd_ref})" if self.loopcd else "")
        abl = [x for x in (("ple=off" if self.ple == "off" else ""), (f"qsa_budget={self.qsa_budget}" if self.qsa_budget else "")) if x]
        eng = [x for x in (("fp8" if self.base == "fp8" else ""), (f"kv={self.kv}" if self.kv != "auto" else "")) if x]
        return base + (f"[{','.join(abl)}]" if abl else "") + (f"@{','.join(eng)}" if eng else "")

    @property
    def loopcd_desc(self) -> str:
        return (f"on (omega {self.cd_omega:g}, ref {self.cd_ref}, thinking generation only)" if self.loopcd
                else "off (omega 0.0)")

    @property
    def ablation_desc(self) -> str:
        if not self.ablated:
            return "none (stock PLE and QSA budget)"
        parts = []
        if self.ple == "off":
            parts.append("PLE n-gram contribution knocked out")
        if self.qsa_budget:
            parts.append(f"QSA indexer budget {self.qsa_budget}")
        return "; ".join(parts)


ARM_OPTION_KEYS = ("cd_omega", "cd_ref", "ple", "qsa_budget", "base", "kv")


def parse_arm_options(field: str, spec: str = "") -> Dict[str, Any]:
    """Parse the fifth arm field, `key=value[,key=value...]` over ARM_OPTION_KEYS (no key twice):
      cd_omega=<w>,cd_ref=<first|prev>   both or neither; omega a finite number > 0 (omit both for LoopCD off)
      ple=off                            the only accepted value (omit the key for the stock PLE layer)
      qsa_budget=<N>|dense               N a positive multiple of the indexer compress ratio (4); the kernels take 2048 / 4096 / 8192
      base=fp8                           the only accepted value: serve the arm from the official FP8 checkpoint (omit for the BF16 snapshot)
      kv=fp8                             the only accepted value: FP8 KV cache (vLLM kv_cache_dtype fp8, the released model card's serving
                                         recipe; bench/author_protocol.py); omit for the KV cache in the model dtype
    bench/run_arm_sweep.sh and bench/automationbench.sh apply the same rules in bash."""
    kv: Dict[str, str] = {}
    for part in field.split(","):
        if "=" not in part:
            raise ValueError(f"arm options must be key=value pairs, got {part!r} in {spec or field!r}")
        k, v = (x.strip() for x in part.split("=", 1))
        if k not in ARM_OPTION_KEYS:
            raise ValueError(f"unknown arm option {k!r} (known: {', '.join(ARM_OPTION_KEYS)}) in {spec or field!r}")
        if k in kv:
            raise ValueError(f"arm options repeat {k}: {field!r} in {spec or field!r}")
        kv[k] = v
    out: Dict[str, Any] = {}
    if ("cd_omega" in kv) != ("cd_ref" in kv):
        raise ValueError(f"LoopCD needs both cd_omega and cd_ref (or neither): {field!r} in {spec or field!r}")
    if "cd_omega" in kv:
        omega = float(kv["cd_omega"])
        if not (math.isfinite(omega) and omega > 0.0):
            raise ValueError(f"cd_omega must be a finite number > 0 (omit the keys for LoopCD off): {spec or field!r}")
        if kv["cd_ref"] not in ("first", "prev"):
            raise ValueError(f"cd_ref must be first or prev: {spec or field!r}")
        out["cd_omega"], out["cd_ref"] = omega, kv["cd_ref"]
    if "ple" in kv:
        if kv["ple"] != "off":
            raise ValueError(f"ple accepts only 'off' (omit the key for the stock PLE layer): {spec or field!r}")
        out["ple"] = "off"
    if "qsa_budget" in kv:
        v = kv["qsa_budget"]
        if v != "dense":
            if not v.isdigit() or int(v) <= 0 or int(v) % 4 != 0:
                raise ValueError(f"qsa_budget must be 'dense' or a positive multiple of 4: {spec or field!r}")
            v = str(int(v))
        out["qsa_budget"] = v
    if "base" in kv:
        if kv["base"] != "fp8":
            raise ValueError(f"base accepts only 'fp8' (omit the key for the BF16 snapshot): {spec or field!r}")
        out["base"] = "fp8"
    if "kv" in kv:
        if kv["kv"] != "fp8":
            raise ValueError(f"kv accepts only 'fp8' (omit the key for the KV cache in the model dtype): {spec or field!r}")
        out["kv"] = "fp8"
    return out


def parse_loopcd_field(field: str, spec: str = "") -> Tuple[float, str]:
    """Backward-compatible wrapper: a field that carries exactly LoopCD's two keys -> (omega, ref)."""
    opts = parse_arm_options(field, spec)
    if set(opts) != {"cd_omega", "cd_ref"}:
        raise ValueError(f"LoopCD field needs exactly cd_omega and cd_ref, got {sorted(opts)} in {spec!r}")
    return float(opts["cd_omega"]), str(opts["cd_ref"])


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
    """Where the PLE n-gram table lives: host memory (vLLM engram_config cpu_offload), for every base. The FP8 checkpoint
    stores the table in FP8 (19 GiB against the BF16 snapshot's 38 GiB); vLLM's host-staged PLE embedding fetches rows as
    bytes and the PLE layer dequantizes them, so the FP8 serving pass keeps the BF16 arms' placement -- one setting for both
    bases, so the decode profile compares weight precision and nothing else. (Until 2026-12-05 this returned False for a
    checkpoint with a quantization_config, written before any quantized checkpoint was on the instance; no arm ran that path.)"""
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
    extra_llm_kw: Optional[Dict[str, Any]] = None,
):
    """Create the vLLM engine for the arms' (single) topology; returns (llm, tokenizer).  `extra_llm_kw` adds / overrides
    LLM keyword arguments (bench/decode_profile.py: profiler_config, speculative_config); the benchmarks pass none."""
    first = arms[0]
    if first.base != "bf16":
        # the FP8 serving pass: the arm names its base; the caller's --model (the BF16 default) is replaced, anything else is a mistake
        if Path(model_dir).resolve() not in (Path(DEFAULT_MODEL).resolve(), Path(first.model_dir).resolve()):
            raise ValueError(f"arm base={first.base} is served from {first.model_dir}, but the caller passed model {model_dir}")
        model_dir = first.model_dir
        print(f"[bench] base {first.base}: serving {model_dir} ({first.base_desc})", flush=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    for k in list(os.environ):
        if k.startswith("VLLM_LOOPED_") or k.startswith("VLLM_QWEN4_"):
            del os.environ[k]
    if any(a.ablated for a in arms) and not all(a.ablated == first.ablated and a.ple == first.ple and a.qsa_budget == first.qsa_budget for a in arms):
        raise ValueError("every arm of one engine must carry the same ablation switches (one engine = one topology)")
    qsa_budget = first.qsa_budget_for(max_model_len)
    if first.ple == "off":
        os.environ["VLLM_QWEN4_ABLATE_PLE"] = "1"   # read by the vendored plugin's qwen4_ablation module in every engine process
    if qsa_budget is not None:
        os.environ["VLLM_QWEN4_QSA_BUDGET"] = str(qsa_budget)   # the plugin verifies the budget the indexers are built with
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
    hf_overrides: Dict[str, Any] = {}
    if first.mode != "stock":
        from vllm import ModelRegistry
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        if LOOP_ARCH not in ModelRegistry.get_supported_archs():
            raise RuntimeError(f"{LOOP_ARCH} not registered -- is the vendored plugin installed in /opt/vllm?")
        hf_overrides["architectures"] = [LOOP_ARCH]
    # the plugin's worker extension carries the adapter hot-swap methods and the string-named read-back RPCs
    # (qwen4_ablation_state, qwen4_tensor_inventory, loop_cd_state); vLLM serialises RPC methods by name only (pickled
    # callables stay disabled), so it is attached to every engine, the stock one included (methods only, no computation changes)
    llm_kw["worker_extension_cls"] = "vllm_looped_qwen38.worker_ext.LoopedWorkerExtension"
    if qsa_budget is not None:
        # vLLM applies a dict-valued override to the nested text config (ModelConfig._apply_dict_overrides), so every
        # reader of indexer_budget (indexers, attention metadata builders, top-k buffers) sees the ablation's budget
        hf_overrides["text_config"] = {"indexer_budget": int(qsa_budget)}
    if hf_overrides:
        llm_kw["hf_overrides"] = hf_overrides
    if first.kv != "auto":
        llm_kw["kv_cache_dtype"] = first.kv   # the arm asks for an FP8 KV cache (kv=fp8); check_kv reads the engine's answer back
        print(f"[bench] kv cache: kv_cache_dtype={first.kv} requested", flush=True)
    if extra_llm_kw:
        llm_kw.update(extra_llm_kw)
    t0 = time.time()
    llm = LLM(**llm_kw)
    print(f"[bench] engine ready for topology {first.topology} in {time.time() - t0:.0f}s", flush=True)
    check_base(llm, first, model_dir)
    check_kv(llm, first)
    if first.ablated:
        check_ablation(llm, first, max_model_len=max_model_len, expected_budget=qsa_budget)
    return llm, tok


def check_base(llm, arm: ArmSpec, model_dir: str) -> None:
    """Read back which checkpoint and quantization the engine runs (printed: evidence in the step log) and refuse a mismatch:
    base=fp8 must resolve to quantization fp8 from the FP8 checkpoint's config, the BF16 snapshot to no quantization."""
    mc = getattr(llm.llm_engine, "model_config", None) or llm.llm_engine.vllm_config.model_config
    q = getattr(mc, "quantization", None)
    want = "fp8" if arm.base == "fp8" else None
    print(f"[bench] base {arm.base} verified: engine model {mc.model}; quantization={q}; dtype={getattr(mc, 'dtype', None)}", flush=True)
    if Path(str(mc.model)).resolve() != Path(model_dir).resolve():
        raise RuntimeError(f"engine model {mc.model} is not the arm's base {model_dir}")
    if (q or None) != want:
        raise RuntimeError(f"engine quantization {q!r} does not match the arm's base {arm.base} (expected {want!r})")


def check_kv(llm, arm: ArmSpec) -> None:
    """Read back the KV-cache dtype the engine runs (printed: evidence in the step log) and refuse a mismatch: kv=fp8 must
    resolve to an fp8 cache dtype, the default (kv=auto) to the model dtype (vLLM reports 'auto' or 'bfloat16')."""
    vc = getattr(llm.llm_engine, "vllm_config", None)
    cc = getattr(vc, "cache_config", None) if vc is not None else getattr(llm.llm_engine, "cache_config", None)
    got = str(getattr(cc, "cache_dtype", None))
    print(f"[bench] kv cache verified: cache_dtype={got} (arm kv={arm.kv})", flush=True)
    ok = got in ("fp8", "fp8_e4m3") if arm.kv == "fp8" else got in ("auto", "bfloat16", "torch.bfloat16")
    if not ok:
        raise RuntimeError(f"engine KV-cache dtype {got!r} does not match the arm's kv={arm.kv}")


def check_ablation(llm, arm: ArmSpec, *, max_model_len: int, expected_budget: Optional[int]) -> Dict[str, Any]:
    """Read the ablation state back from the engine (config + workers: the PLE patch mark on every Qwen4ExpPLELayer, the token
    budget of every QSAIndexer) and refuse to continue if it is not what the arm asked for.  Printed so it lands in the step
    log as evidence."""
    mc = getattr(llm.llm_engine, "model_config", None) or llm.llm_engine.vllm_config.model_config
    tc = mc.hf_text_config
    cfg_budget, ratio = int(tc.indexer_budget), int(tc.indexer_compress_ratio)
    states = llm.collective_rpc("qwen4_ablation_state")   # the plugin's worker extension; see build_engine
    st = states[0] if states and all(s == states[0] for s in states) else {"mixed": states}
    print(f"[bench] ablation requested: {arm.ablation_desc}; engine config indexer_budget={cfg_budget} (compress ratio {ratio}); "
          f"workers report {json.dumps(st)}", flush=True)
    if "mixed" in st:
        raise RuntimeError(f"workers disagree on the ablation state: {states}")
    want_ple = arm.ple == "off"
    if st["ple_layers"] == 0:
        raise RuntimeError("the model holds no Qwen4ExpPLELayer -- cannot verify the PLE switch")
    if any(p != want_ple for p in st["ple_patched"]):
        raise RuntimeError(f"PLE knock-out patch state {st['ple_patched']} does not match the arm (ple={arm.ple})")
    if expected_budget is not None:
        if cfg_budget != expected_budget or st["indexer_budgets"] != [expected_budget]:
            raise RuntimeError(f"QSA indexer budget in effect {cfg_budget} / workers {st['indexer_budgets']} != requested {expected_budget}")
        if expected_budget % ratio:
            raise RuntimeError(f"QSA budget {expected_budget} is not a multiple of the compress ratio {ratio}")
        covers = expected_budget >= max_model_len
        print(f"[bench] ablation: QSA indexer budget {expected_budget} tokens = {expected_budget // ratio} blocks; "
              f"{'covers' if covers else 'DOES NOT cover'} the engine's max_model_len {max_model_len}"
              + (" (every position attended: dense attention through the sparse kernel)" if covers else " (a larger sparse budget, not dense)"),
              flush=True)
        if arm.qsa_budget == "dense" and not covers:
            raise RuntimeError("qsa_budget=dense resolved to a budget below max_model_len")
    elif st["indexer_budgets"] != [cfg_budget]:
        raise RuntimeError(f"indexer budgets {st['indexer_budgets']} differ from the config's {cfg_budget}")
    return st


def loop_cd_state(llm) -> Any:
    """The plugin's effective LoopCD configuration as the workers report it (evidence for the logs / protocol)."""
    try:
        states = llm.collective_rpc("loop_cd_state")   # the plugin's worker extension (string-named, serialisable)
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
