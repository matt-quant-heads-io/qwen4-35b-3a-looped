# Scratchpad probe (not in git): one AutomationBench-like step against a running arm server, with the harness's sampling
# (temperature 1.0, reasoning_effort xhigh, max_tokens 4096). Prints finish reason, token counts, tool calls, and the
# first chars of reasoning/content. Read-only against the benchmark (a single request per sample).
import json, sys, time, urllib.request
port, tag, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
url = f"http://127.0.0.1:{port}/v1/chat/completions"
tools = [
 {"type": "function", "function": {"name": "search_contacts", "description": "Search the CRM for contacts by company or name.",
   "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
 {"type": "function", "function": {"name": "create_task", "description": "Create a follow-up task for a sales rep.",
   "parameters": {"type": "object", "properties": {"assignee": {"type": "string"}, "title": {"type": "string"}, "due_date": {"type": "string", "description": "YYYY-MM-DD"}}, "required": ["assignee", "title", "due_date"]}}},
 {"type": "function", "function": {"name": "send_email", "description": "Send an email.",
   "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}}},
]
msgs = [{"role": "system", "content": "You are an automation agent operating a company's business tools. Complete the user's workflow by calling tools. Call one tool at a time and wait for its result."},
        {"role": "user", "content": "A new lead from Acme Corp (contact: Dana Reyes) came in today, 2026-12-05. Look up the contact, create a follow-up task for the rep 'jordan' due in 2 days titled 'Call Dana Reyes (Acme Corp)', then email jordan@example.com a one-line heads-up."}]
for i in range(n):
    body = {"model": tag, "messages": msgs, "tools": tools, "reasoning_effort": "xhigh", "temperature": 1.0, "max_tokens": 4096}
    t0 = time.time()
    with urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900) as r:
        resp = json.load(r)
    ch = resp["choices"][0]; m = ch["message"]; calls = m.get("tool_calls") or []
    reasoning = m.get("reasoning") if m.get("reasoning") is not None else m.get("reasoning_content")
    print(f"[{tag} sample {i}] finish={ch.get('finish_reason')} completion_tokens={resp.get('usage', {}).get('completion_tokens')} "
          f"reasoning_chars={len(reasoning or '')} content_chars={len(m.get('content') or '')} tool_calls={[c['function']['name'] for c in calls]} "
          f"args={[c['function']['arguments'][:120] for c in calls]} {time.time() - t0:.0f}s", flush=True)
    print("   reasoning head:", repr((reasoning or "")[:300]), flush=True)
    print("   reasoning tail:", repr((reasoning or "")[-300:]), flush=True)
    print("   content head:", repr((m.get("content") or "")[:300]), flush=True)
