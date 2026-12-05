#!/usr/bin/env python3
"""CPU checks of the FP8 serving pass (no model, no GPU):

    /opt/vllm/bin/python tests/test_fp8_cpu.py

Checks: the `base=fp8` arm option of bench/common.py (ArmSpec.parse / parse_arm_options: default base bf16, the FP8
base's model directory and topology suffix, the only accepted value, no repetition, the one-topology rule of parse_arms
rejecting a BF16 arm beside an FP8 arm); the in-process base check (check_base) on a stand-in engine; and the shell
grammar of bench/run_arm_sweep.sh (`--dry-run --steps hbgrade`) accepting base=fp8 and rejecting base=bf16. Run from
any directory; needs no checkpoint (a temporary file stands in for the adapter)."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from common import BASES, DEFAULT_MODEL, FP8_MODEL, ArmSpec, check_base, parse_arm_options, parse_arms  # noqa: E402

# 1. grammar
assert BASES == {"bf16": DEFAULT_MODEL, "fp8": FP8_MODEL} and FP8_MODEL != DEFAULT_MODEL and "FP8" in FP8_MODEL
a = ArmSpec.parse("stock|stock|1|none")
assert a.base == "bf16" and a.model_dir == DEFAULT_MODEL and a.topology == "stock"
b = ArmSpec.parse("stock_fp8|stock|1|none|base=fp8")
assert b.base == "fp8" and b.model_dir == FP8_MODEL and b.topology == "stock@fp8" and "FP8" in b.base_desc
assert parse_arm_options("base=fp8") == {"base": "fp8"}
c = ArmSpec.parse("abl_nople_fp8|stock|1|none|ple=off,base=fp8")
assert c.ple == "off" and c.base == "fp8" and c.topology == "stock[ple=off]@fp8"
d = ArmSpec.parse("abl_qsa8k_fp8|stock|1|none|base=fp8,qsa_budget=8192")
assert d.qsa_budget == "8192" and d.topology == "stock[qsa_budget=8192]@fp8"
with tempfile.NamedTemporaryFile(suffix=".safetensors") as ck:
    e = ArmSpec.parse(f"loop_t2_fp8|looped|2|{ck.name}|base=fp8")
    assert e.base == "fp8" and e.passes == 2 and e.topology == "T2@fp8" and e.model_dir == FP8_MODEL
    f = ArmSpec.parse(f"loopcd_t3_fp8|looped|3|{ck.name}|cd_omega=0.15,cd_ref=first,base=fp8")
    assert f.loopcd and f.cd_omega == 0.15 and f.topology == "T3+loopcd(0.15,first)@fp8"
    g = ArmSpec.parse(f"loop_t2|looped|2|{ck.name}")
    assert g.base == "bf16" and g.topology == "T2" and g.model_dir == DEFAULT_MODEL
for bad in ("base=bf16", "base=", "base=FP8", "base=int8", "base=fp8,base=fp8", "base", "ple=off,base=bf16"):
    try:
        parse_arm_options(bad)
        raise SystemExit(f"accepted {bad!r}")
    except ValueError:
        pass
# one engine serves one topology: an FP8 arm and a BF16 arm never share an engine
try:
    parse_arms(["stock|stock|1|none", "stock_fp8|stock|1|none|base=fp8"])
    raise SystemExit("a BF16 arm and an FP8 arm were accepted in one engine")
except ValueError:
    pass
assert [x.tag for x in parse_arms(["stock_fp8|stock|1|none|base=fp8"])] == ["stock_fp8"]

# 2. the in-process base check on a stand-in engine
def engine(model, quantization):
    return SimpleNamespace(llm_engine=SimpleNamespace(model_config=SimpleNamespace(model=model, quantization=quantization, dtype="bfloat16")))

check_base(engine(FP8_MODEL, "fp8"), b, FP8_MODEL)          # FP8 arm on the FP8 checkpoint, quantization resolved: passes
check_base(engine(DEFAULT_MODEL, None), a, DEFAULT_MODEL)   # BF16 arm on the BF16 snapshot, no quantization: passes
for llm, arm, model_dir, why in (
    (engine(FP8_MODEL, None), b, FP8_MODEL, "FP8 arm but no quantization resolved"),
    (engine(DEFAULT_MODEL, "fp8"), a, DEFAULT_MODEL, "BF16 arm but fp8 quantization"),
    (engine(DEFAULT_MODEL, None), b, FP8_MODEL, "FP8 arm but the engine serves the BF16 snapshot"),
    (engine(FP8_MODEL, "fp8"), b, DEFAULT_MODEL, "engine serves the FP8 checkpoint but the caller passed the BF16 snapshot"),
):
    try:
        check_base(llm, arm, model_dir)
        raise SystemExit(f"check_base accepted: {why}")
    except RuntimeError:
        pass

# 3. the shell grammar (bench/run_arm_sweep.sh --dry-run --steps hbgrade touches no GPU and no model)
with tempfile.TemporaryDirectory() as td:
    env = dict(os.environ, BENCH=os.path.join(td, "bench"), LOGS=os.path.join(td, "logs"))
    os.makedirs(env["BENCH"]); os.makedirs(env["LOGS"])
    def sweep(spec):
        return subprocess.run(["bash", str(ROOT / "bench/run_arm_sweep.sh"), "--dry-run", "--steps", "hbgrade", "--arm", spec, "--gpu", "0"],
                              cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)
    r = sweep("x|stock|1|none|base=fp8")
    assert r.returncode == 0, (r.returncode, r.stdout[-400:], r.stderr[-400:])
    r = sweep("x|stock|1|none|ple=off,qsa_budget=8192,base=fp8")
    assert r.returncode == 0, (r.returncode, r.stdout[-400:], r.stderr[-400:])
    for bad in ("x|stock|1|none|base=bf16", "x|stock|1|none|base=fp8,base=fp8", "x|stock|1|none|base=int8"):
        r = sweep(bad)
        assert r.returncode != 0 and "base" in (r.stdout + r.stderr), (bad, r.stdout[-300:], r.stderr[-300:])
print("ALL CPU CHECKS PASSED")
