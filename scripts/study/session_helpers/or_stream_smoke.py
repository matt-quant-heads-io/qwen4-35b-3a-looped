import sys, time
sys.path.insert(0, "/workspace/qwen4-35b-3a-looped/.claude/worktrees/sharp-goldberg-27fd28/scripts")
import openrouter_client as oc
print("client file:", oc.__file__)
key = oc.OpenRouterClient.key_from_stdin()
c = oc.OpenRouterClient(api_key=key)
t = time.time()
jobs = [{"messages": [{"role": "user", "content": "Reply with exactly the JSON {\"criteria_met\": true, \"explanation\": \"ok\"} and nothing else."}],
         "max_tokens": 400, "seed": 1, "tag": "smoke::stream-fix"}]
res = c.complete_many(jobs, workers=1)[0]
print("ok:", res.ok, "provider_ok:", getattr(res, "provider_ok", None), "finish:", res.finish_reason, "provider:", res.provider, "model:", res.model, "attempts:", getattr(res, "attempts", None), "error:", res.error)
print("content:", (res.content or "")[:120].replace("\n", " | "), "| reasoning chars:", len(res.reasoning or ""), "| %.1fs" % (time.time() - t), "| stats:", c.stats())
