import sys, json, traceback
from pathlib import Path
sys.path.insert(0, "/workspace/qwen4-35b-3a-looped/bench"); sys.path.insert(0, "/workspace/qwen4-35b-3a-looped/third_party/loopedqwen")
from scripts.vllm_eval_grid import build_prompt_for, grade_item_for
from scripts.vllm_eval_uncapped import load_suites_for_mode
suites = load_suites_for_mode("full-external", Path("/dev/shm/bench/stock/ref_suites/_cache"), cap_tokens=65536, aime_trials=1)
for sname in ("humaneval_plus_direct", "mbpp_plus_direct"):
    it = suites[sname]["items"][0]
    print(f"\n== {sname}: item keys {sorted(it.keys())}")
    for k in ("task_id", "entry_point"):
        if k in it: print("  ", k, "=", it[k])
    sol = it.get("canonical_solution") or it.get("code") or ""
    body = (it.get("prompt", "") + sol) if "humaneval" in sname else sol
    for label, raw in (("fenced full code", "```python\n" + body + "\n```"), ("bare code", body), ("fenced solution only", "```python\n" + sol + "\n```")):
        try:
            print(f"  grade[{label}] ->", grade_item_for(sname, it, raw, False))
        except Exception:
            print(f"  grade[{label}] raised:"); traceback.print_exc()
    print("  prompt head:", json.dumps(build_prompt_for(sname, it)[:300]))
