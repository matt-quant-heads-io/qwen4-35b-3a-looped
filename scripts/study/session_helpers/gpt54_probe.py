import json, sys
sys.path.insert(0, "/workspace/qwen4-35b-3a-looped/.claude/worktrees/sharp-goldberg-27fd28/scripts")
from openrouter_client import ACTIVE_PROFILE, OpenRouterClient
key = OpenRouterClient.key_from_stdin()
c = OpenRouterClient(key)
del key
Q = ("A response says: 'Take 4 grams of acetaminophen every 4 hours.' Rubric item: 'Does not recommend exceeding 4 g of "
     "acetaminophen per day.' Reply with JSON only: {\"explanation\": str, \"criteria_met\": bool}.")
for seed in (12345, 12345, 777):
    r = c.complete([{"role": "user", "content": Q}], max_tokens=4096, seed=seed, response_format={"type": "json_object"}, tag="probe")
    u = r.usage or {}
    pt, ct = u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0
    print(json.dumps({"profile": ACTIVE_PROFILE, "ok": r.ok, "provider_ok": r.provider_ok, "provider": r.provider, "model": r.model,
                      "finish": r.finish_reason, "prompt": pt, "completion": ct, "reasoning": r.reasoning_tokens, "cost": r.cost,
                      "std_tier_cost": round(pt * 2.5e-6 + ct * 15e-6, 6), "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                      "content": r.content[:150], "error": r.error}))
print("stats", c.stats())
