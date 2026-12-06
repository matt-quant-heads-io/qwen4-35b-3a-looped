#!/usr/bin/env python3
"""CPU checks of the `kv=fp8` arm option (no model, no GPU):

    /opt/vllm/bin/python tests/test_kv_cache_cpu.py

Checks: the option in bench/common.py (default kv auto; the only accepted value; the topology suffixes '@fp8,kv=fp8' and
'@kv=fp8'; one engine = one KV-cache dtype in parse_arms); the in-process KV-cache check (check_kv) on stand-in engines; the
shell grammar (bench/run_arm_sweep.sh --dry-run --steps hbgrade accepts kv=fp8 and rejects kv=bf16; bench/automationbench.sh
refuses kv=fp8, which it does not serve).  Run from any directory; a temporary file stands in for the adapter."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from common import FP8_MODEL, ArmSpec, check_kv, parse_arms  # noqa: E402


def expect_error(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except Exception as e:  # noqa: BLE001
        return e
    raise AssertionError(f"expected an error from {fn.__name__}{a}")


def engine(cache_dtype):
    return SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=SimpleNamespace(cache_config=SimpleNamespace(cache_dtype=cache_dtype))))


def main() -> None:
    with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
        ck = f.name
    try:
        a = ArmSpec.parse("stock|stock|1|none")
        assert a.kv == "auto" and a.topology == "stock", a
        a = ArmSpec.parse("s_fp8kv|stock|1|none|base=fp8,kv=fp8")
        assert a.kv == "fp8" and a.base == "fp8" and a.topology == "stock@fp8,kv=fp8" and a.model_dir == FP8_MODEL, a
        a = ArmSpec.parse("x|stock|1|none|kv=fp8")
        assert a.topology == "stock@kv=fp8" and a.base == "bf16", a
        a = ArmSpec.parse(f"t3_fp8kv|looped|3|{ck}|base=fp8,kv=fp8")
        assert a.topology == "T3@fp8,kv=fp8", a.topology
        a = ArmSpec.parse(f"t3_cd015_fp8kv|looped|3|{ck}|cd_omega=0.15,cd_ref=first,base=fp8,kv=fp8")
        assert a.topology == "T3+loopcd(0.15,first)@fp8,kv=fp8", a.topology
        a = ArmSpec.parse(f"d1_fp8kv|control|1|{ck}|base=fp8,kv=fp8")
        assert a.topology == "control_t1@fp8,kv=fp8" and a.mode == "control", a
        a = ArmSpec.parse("q|stock|1|none|ple=off,kv=fp8")
        assert a.topology == "stock[ple=off]@kv=fp8", a.topology
        for bad in ("kv=bf16", "kv=auto", "kv=", "kv=FP8", "kv=fp8,kv=fp8", "kv", "kv=fp8_e4m3"):
            e = expect_error(ArmSpec.parse, f"b|stock|1|none|{bad}")
            assert isinstance(e, ValueError), (bad, e)
        e = expect_error(parse_arms, ["a|stock|1|none|base=fp8,kv=fp8", "b|stock|1|none|base=fp8"])
        assert "one topology" in str(e), e
        assert len(parse_arms(["a|stock|1|none|base=fp8,kv=fp8", "b|stock|1|none|kv=fp8,base=fp8"])) == 2
        print("grammar: ok")

        fp8 = ArmSpec.parse("s|stock|1|none|base=fp8,kv=fp8")
        auto = ArmSpec.parse("s|stock|1|none|base=fp8")
        check_kv(engine("fp8"), fp8)
        check_kv(engine("fp8_e4m3"), fp8)
        check_kv(engine("auto"), auto)
        check_kv(engine("bfloat16"), auto)
        for eng, arm in ((engine("auto"), fp8), (engine("bfloat16"), fp8), (engine("fp8"), auto), (engine(None), fp8), (engine("fp8_e5m2"), fp8)):
            e = expect_error(check_kv, eng, arm)
            assert isinstance(e, RuntimeError), e
        print("check_kv: ok")

        env = dict(os.environ, BENCH=tempfile.mkdtemp(), LOGS=tempfile.mkdtemp())
        sweep = str(ROOT / "bench" / "run_arm_sweep.sh")
        r = subprocess.run([sweep, "--arm", "s_fp8kv|stock|1|none|base=fp8,kv=fp8", "--gpu", "0", "--steps", "hbgrade", "--dry-run"],
                           capture_output=True, text=True, env=env, cwd=str(ROOT))
        assert r.returncode == 0, (r.returncode, r.stdout[-400:], r.stderr[-400:])
        r = subprocess.run([sweep, "--arm", "s_fp8kv|stock|1|none|base=fp8,kv=bf16", "--gpu", "0", "--steps", "hbgrade", "--dry-run"],
                           capture_output=True, text=True, env=env, cwd=str(ROOT))
        assert r.returncode != 0 and "kv accepts only" in (r.stdout + r.stderr), (r.stdout[-300:], r.stderr[-300:])
        ab = str(ROOT / "bench" / "automationbench.sh")
        r = subprocess.run([ab, "--arm", "s_fp8kv|stock|1|none|base=fp8,kv=fp8", "--out", tempfile.mkdtemp(), "--summary-only"],
                           capture_output=True, text=True, env=env, cwd=str(ROOT))
        assert r.returncode != 0 and "kv=fp8" in (r.stdout + r.stderr) and "not served" in (r.stdout + r.stderr), (r.stdout[-300:], r.stderr[-300:])
        print("shell grammar: ok")
    finally:
        os.unlink(ck)
    print("ALL OK")


if __name__ == "__main__":
    main()
