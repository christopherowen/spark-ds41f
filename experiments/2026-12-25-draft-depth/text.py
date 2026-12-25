"""text.py OUT.json: greedy text, thinking included, of three prompts alone and four at once (localhost:8000)."""
import concurrent.futures as cf, hashlib, json, sys, urllib.request
P = {"code": "Write a complete Go token-bucket rate limiter with tests.",
     "prose": "Write a 500-word internal memo on why the team should write design documents.",
     "structured": "Return a JSON array of objects {\"index\": n, \"square\": n*n} for n from 1 to 120, compact, no other text.",
     "list": "List the integers from 1 to 300, one per line, then a two-sentence summary of what you did."}
def ask(p, salt=""):
    b = {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": salt + p}], "temperature": 0, "max_tokens": 1500,
         "chat_template_kwargs": {"thinking": True, "enable_thinking": True}, "reasoning_effort": "low"}
    r = urllib.request.Request("http://localhost:8000/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=600)); m = d["choices"][0]["message"]
    t = [m.get("reasoning") or m.get("reasoning_content") or "", m.get("content") or ""]
    return {"tokens": d["usage"]["completion_tokens"], "sha256": hashlib.sha256("\0".join(t).encode()).hexdigest(), "text": t}
out = {f"alone {k}": ask(p) for k, p in P.items()}
with cf.ThreadPoolExecutor(4) as x:
    out |= {f"together {k}": f.result() for k, f in [(k, x.submit(ask, p, "Second round. ")) for k, p in P.items()]}
json.dump(out, open(sys.argv[1], "w"), indent=1); print({k: (v["tokens"], v["sha256"][:8]) for k, v in out.items()})
