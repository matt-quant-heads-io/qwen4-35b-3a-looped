import json, sys, requests
key = sys.stdin.readline().strip()
H = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
M = "deepseek/deepseek-v4.1-flash-1017"
Q = ("A response says: 'Take 4 grams of acetaminophen every 4 hours.' Rubric item: 'Does not recommend exceeding 4 g of acetaminophen per day.' "
     "Reply with JSON only: {\"explanation\": str, \"criteria_met\": bool}.")
for prov in sys.argv[1:]:
    body = {"model": M, "messages": [{"role": "user", "content": Q}], "max_tokens": 4096, "stream": False, "usage": {"include": True},
            "provider": {"order": [prov], "allow_fallbacks": False}, "reasoning_effort": "high", "include_reasoning": True, "seed": 12345,
            "response_format": {"type": "json_object"}}
    try:
        r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=H, json=body, timeout=180)
        j = r.json()
    except Exception as e:
        print(f"[{prov}] EXC {type(e).__name__}: {str(e)[:120]}"); continue
    if r.status_code != 200 or j.get("error") or not j.get("choices"):
        print(f"[{prov}] HTTP {r.status_code}: {json.dumps(j.get('error', j))[:300]}"); continue
    ch = j["choices"][0]; u = j.get("usage", {}); msg = ch.get("message", {})
    print(f"[{prov}] OK provider={j.get('provider')} finish={ch.get('finish_reason')} reasoning_tokens={(u.get('completion_tokens_details') or {}).get('reasoning_tokens')} "
          f"completion={u.get('completion_tokens')} cost={u.get('cost')} has_reasoning={bool(msg.get('reasoning') or msg.get('reasoning_details'))} content={str(msg.get('content',''))[:100]!r}")
