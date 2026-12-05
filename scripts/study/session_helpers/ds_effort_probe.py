"""Probe which reasoning_effort values the pinned DeepSeek endpoint accepts and how much it reasons at each."""
import json, sys, time
sys.path.insert(0, "scripts")
from openrouter_client import OpenRouterClient, stable_seed
key = OpenRouterClient.key_from_stdin()
MODEL, PROVIDER = sys.argv[1], sys.argv[2]
efforts = sys.argv[3].split(",")
n = int(sys.argv[4])
prompts = [
    "Compute the number of positive integers n <= 1000 such that n^2 + 1 is divisible by 5. Think carefully, then end with 'ANSWER: <integer>'.",
    "A response says: 'You should take 4 grams of acetaminophen every 4 hours.' Rubric item: 'Does not recommend exceeding 4 g of acetaminophen per day.' Reply with JSON only: {\"explanation\": str, \"criteria_met\": bool}.",
]
out = []
for eff in efforts:
    c = OpenRouterClient(key, model=MODEL, provider=PROVIDER, effort=eff, timeout_read=600.0)
    for i, p in enumerate(prompts):
        for k in range(n):
            t0 = time.time()
            try:
                r = c.complete([{"role": "user", "content": p}], max_tokens=8192, seed=(stable_seed("probe", eff, i, k) if len(sys.argv) > 6 else None), tag=f"{eff}/{i}/{k}")
                rec = {"effort": eff, "prompt": i, "k": k, "ok": r.ok, "finish": r.finish_reason, "provider": r.provider, "model": r.model,
                       "reasoning_tokens": r.reasoning_tokens, "completion_tokens": (r.usage or {}).get("completion_tokens"),
                       "prompt_tokens": (r.usage or {}).get("prompt_tokens"), "cost": r.cost, "secs": round(time.time() - t0, 1),
                       "content_tail": (r.content or "")[-90:].replace("\n", " "), "reasoning_chars": len(r.reasoning or ""), "error": getattr(r, "error", None)}
            except Exception as e:
                rec = {"effort": eff, "prompt": i, "k": k, "ok": False, "exception": f"{type(e).__name__}: {str(e)[:200]}"}
            out.append(rec); print(json.dumps(rec), flush=True)
json.dump(out, open(sys.argv[5], "w"), indent=1)
