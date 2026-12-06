#!/usr/bin/env python3
"""CPU checks of the author-protocol reproduction (no model, no GPU):

    /opt/vllm/bin/python tests/test_author_protocol_cpu.py

Checks: the `kv=fp8` arm option of bench/common.py (default kv auto; the only accepted value; the topology suffixes
'@fp8,kv=fp8' and '@kv=fp8'; one engine = one KV-cache dtype in parse_arms); the in-process KV-cache check (check_kv) on
stand-in engines; the shell grammar (bench/run_arm_sweep.sh --dry-run --steps hbgrade accepts kv=fp8 and rejects kv=bf16;
bench/automationbench.sh refuses kv=fp8); the launcher's arm table (scripts/study/author_protocol.sh arms) parses with the
scorecard's six topologies plus the BF16-KV control; and, when the harness's datasets are cached, the imported suite
table carries the scorecard's sizes and sampling.  Run from any directory; a temporary file stands in for the adapter."""
from __future__ import annotations

import json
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
        a = ArmSpec.parse("ap_stock|stock|1|none|base=fp8,kv=fp8")
        assert a.kv == "fp8" and a.base == "fp8" and a.topology == "stock@fp8,kv=fp8" and a.model_dir == FP8_MODEL, a
        a = ArmSpec.parse("x|stock|1|none|kv=fp8")
        assert a.topology == "stock@kv=fp8" and a.base == "bf16", a
        a = ArmSpec.parse(f"ap_t3|looped|3|{ck}|base=fp8,kv=fp8")
        assert a.topology == "T3@fp8,kv=fp8", a.topology
        a = ArmSpec.parse(f"ap_t3_cd015|looped|3|{ck}|cd_omega=0.15,cd_ref=first,base=fp8,kv=fp8")
        assert a.topology == "T3+loopcd(0.15,first)@fp8,kv=fp8", a.topology
        a = ArmSpec.parse(f"ap_d1|control|1|{ck}|base=fp8,kv=fp8")
        assert a.topology == "control_t1@fp8,kv=fp8" and a.mode == "control", a
        a = ArmSpec.parse(f"q|stock|1|none|ple=off,kv=fp8")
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
        r = subprocess.run([sweep, "--arm", "ap_stock|stock|1|none|base=fp8,kv=fp8", "--gpu", "0", "--steps", "hbgrade", "--dry-run"],
                           capture_output=True, text=True, env=env, cwd=str(ROOT))
        assert r.returncode == 0, (r.returncode, r.stdout[-400:], r.stderr[-400:])
        r = subprocess.run([sweep, "--arm", "ap_stock|stock|1|none|base=fp8,kv=bf16", "--gpu", "0", "--steps", "hbgrade", "--dry-run"],
                           capture_output=True, text=True, env=env, cwd=str(ROOT))
        assert r.returncode != 0 and "kv accepts only" in (r.stdout + r.stderr), (r.stdout[-300:], r.stderr[-300:])
        ab = str(ROOT / "bench" / "automationbench.sh")
        r = subprocess.run([ab, "--arm", "ap_stock|stock|1|none|base=fp8,kv=fp8", "--out", tempfile.mkdtemp(), "--summary-only"],
                           capture_output=True, text=True, env=env, cwd=str(ROOT))
        assert r.returncode != 0 and "kv=fp8" in (r.stdout + r.stderr) and "not served" in (r.stdout + r.stderr), (r.stdout[-300:], r.stderr[-300:])
        print("shell grammar: ok")

        r = subprocess.run([str(ROOT / "scripts" / "study" / "author_protocol.sh"), "arms"], capture_output=True, text=True, env=env)
        specs = [l for l in r.stdout.splitlines() if "|" in l]
        assert len(specs) == 7, r.stdout + r.stderr
        topos = []
        for spec in specs:
            parts = spec.split("|")
            if parts[3] != "none":
                parts[3] = ck   # the released adapter need not exist where the test runs
            topos.append(ArmSpec.parse("|".join(parts)).topology)
        assert topos == ["stock@fp8,kv=fp8", "T3@fp8,kv=fp8", "stock@fp8", "T3+loopcd(0.15,first)@fp8,kv=fp8", "T2@fp8,kv=fp8",
                         "T2+loopcd(0.2,first)@fp8,kv=fp8", "control_t1@fp8,kv=fp8"], topos
        print("launcher arms: ok")

        cache = Path(os.environ.get("BENCH_AP", "/dev/shm/bench/adapter_study")) / "author_protocol" / "_cache"
        if cache.is_dir():
            sys.path.insert(0, str(ROOT / "bench"))
            import author_protocol as AP  # noqa: E402

            suites = AP.load_suites(cache)
            assert list(suites) == list(AP.SUITE_ORDER), list(suites)
            exp = {"humaneval_plus_direct": (False, None, 1536, 0.0), "bfcl_tool_calling": (True, "medium", 8192, 0.0),
                   "agentic_state_planner": (True, "xhigh", 20480, 0.6), "humanevalfix_think": (True, "xhigh", 20480, 0.6),
                   "livecodebench_v6": (True, "xhigh", 28672, 0.6), "aime_2024": (True, "xhigh", 28672, 0.6),
                   "aime_2025": (True, "xhigh", 28672, 0.6), "lcb_dsv41_all33": (True, "high", 32768, 0.0)}
            for k, (th, eff, cap, temp) in exp.items():
                s = suites[k]
                assert (bool(s["thinking"]), s["effort"], int(s["max_tokens"]), float(s["temp"])) == (th, eff, cap, temp), (k, s)
                assert len(s["items"]) == AP.EXPECTED_N[k], (k, len(s["items"]))
                if temp > 0:
                    assert (float(s["top_p"]), int(s["top_k"])) == (0.95, 20), (k, s)
            print("author suite table: ok (" + ", ".join(f"{k} {len(v['items'])}" for k, v in suites.items()) + ")")
        else:
            print(f"author suite table: skipped (no dataset cache at {cache})")
    finally:
        os.unlink(ck)
    print("ALL OK")


if __name__ == "__main__":
    main()
