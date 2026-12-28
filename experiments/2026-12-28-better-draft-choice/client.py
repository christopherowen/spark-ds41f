"""usage: client.py URL OUT.json    One request at a time, temperature 0. First the 52 prompts of prompts.json, 96 tokens
each, which fit what needs fitting. Then the last six prose and six code prompts of 2026-12-28-draft-price-by-experts, 256
tokens each, which test it. Records the first-token time, token rate, the drive's reads, and a hash of the answer. Runs on
the serving node."""
import hashlib, json, os, sys, time, urllib.request, uuid

URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
PROMPTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json")))
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]


def disk():
    return next(int(l.split()[5]) * 512 for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")


def ask(name, question, n=256):
    body = dict(model=MODEL, messages=[dict(role="user", content=question)], max_tokens=n, temperature=0, ignore_eos=True,
                stream=True, stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex,
                chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    d0, t0 = disk(), time.perf_counter(); first = last = None; usage = {}; text = ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or ""
                if s:
                    last = time.perf_counter(); first = first or last; text += s
    g = dict(name=name, question=question[:200], started=t0, ttft=round(first - t0, 3), tps=round((usage["completion_tokens"] - 1) / (last - first), 2),
             gb=round((disk() - d0) / 1e9, 2), prompt=usage["prompt_tokens"], out=usage["completion_tokens"],
             sha=hashlib.sha256(text.encode()).hexdigest()[:12])
    result["requests"].append(g); json.dump(result, open(OUT, "w"), indent=1)
    print(name, g["ttft"], g["tps"], g["gb"], g["prompt"], g["sha"], flush=True)


result = dict(started=time.strftime("%FT%TZ", time.gmtime()), requests=[])
for q in PROMPTS["fit"]:
    ask("fit", q, 96)
for p, c in zip(PROMPTS["prose"], PROMPTS["code"]):
    ask("prose", p)
    ask("code", c)
print("ok")
