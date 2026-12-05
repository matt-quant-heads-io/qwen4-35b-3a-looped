"""Cross-arm prompt-token probe for the AutomationBench servers: send one canned tool-use conversation
(system + user + assistant tool call + tool result + reasoning_content, tools, reasoning_effort xhigh) with
max_tokens=1 and return_token_ids=true to each server and compare the prompt_token_ids. Identical ids mean
every arm's server renders AutomationBench requests identically (same native Qwen4 renderer)."""
import json, sys, urllib.request

def ask(port, model):
    body = {
        "model": model, "max_tokens": 1, "temperature": 0, "return_token_ids": True,
        "reasoning_effort": "xhigh",
        "tools": [{"type": "function", "function": {"name": "get_invoice", "description": "Fetch an invoice by id.",
                   "parameters": {"type": "object", "properties": {"invoice_id": {"type": "string"}}, "required": ["invoice_id"]}}}],
        "messages": [
            {"role": "system", "content": "You are a finance assistant. Use tools when needed."},
            {"role": "user", "content": "What is the total of invoice INV-42? <think> is not a tag here."},
            {"role": "assistant", "content": "", "reasoning_content": "I should fetch the invoice first.",
             "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_invoice", "arguments": "{\"invoice_id\": \"INV-42\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"invoice_id\": \"INV-42\", \"total\": 1234.5, \"currency\": \"USD\"}"},
            {"role": "user", "content": "Thanks. Now summarise it in one sentence."},
        ],
    }
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    ids = d.get("prompt_token_ids") or d["choices"][0].get("prompt_token_ids")
    return ids, d.get("usage", {}).get("prompt_tokens")

res = {}
for spec in sys.argv[1:]:
    port, model = spec.split(":", 1)
    ids, n = ask(int(port), model)
    res[model] = ids
    print(f"{model} (port {port}): {len(ids) if ids else None} prompt token ids, usage.prompt_tokens={n}, sha={__import__('hashlib').sha256(json.dumps(ids).encode()).hexdigest()[:16]}")
vals = list(res.values())
print("IDENTICAL across arms" if all(v == vals[0] for v in vals) else "DIFFERENT prompt token ids across arms")
