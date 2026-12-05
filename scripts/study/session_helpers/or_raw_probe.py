import json, sys, requests
key = sys.stdin.readline().strip()
H = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
def go(label, body):
    body = {"messages": [{"role": "user", "content": "Reply with the single word OK."}], "max_tokens": 64, "stream": False, "usage": {"include": True}, **body}
    r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=H, json=body, timeout=120)
    try: j = r.json()
    except Exception: j = {"raw": r.text[:500]}
    if r.status_code != 200 or j.get("error"):
        print(f"[{label}] HTTP {r.status_code}: {json.dumps(j.get('error', j))[:1500]}")
    else:
        u = j.get("usage", {})
        print(f"[{label}] OK provider={j.get('provider')} model={j.get('model')} finish={j['choices'][0].get('finish_reason')} reasoning_tokens={(u.get('completion_tokens_details') or {}).get('reasoning_tokens')} cost={u.get('cost')} content={j['choices'][0]['message'].get('content','')[:40]!r}")
M = "deepseek/deepseek-v4.1-flash-1017"
go("pinned DeepSeek, effort high", {"model": M, "provider": {"order": ["DeepSeek"], "allow_fallbacks": False}, "reasoning_effort": "high", "include_reasoning": True})
go("pinned DeepSeek, no reasoning params", {"model": M, "provider": {"order": ["DeepSeek"], "allow_fallbacks": False}})
go("pinned DeepSeek, data_collection allow", {"model": M, "provider": {"order": ["DeepSeek"], "allow_fallbacks": False, "data_collection": "allow"}, "reasoning_effort": "high", "include_reasoning": True})
go("auto routing, effort high", {"model": M, "reasoning_effort": "high", "include_reasoning": True})
go("undated id, auto routing, effort high", {"model": "deepseek/deepseek-v4.1-flash", "reasoning_effort": "high", "include_reasoning": True})
