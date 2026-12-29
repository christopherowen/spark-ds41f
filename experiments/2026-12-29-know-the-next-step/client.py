"""usage: client.py URL OUT.json UNTIL    One request at a time, temperature 0. First the 64 prompts of 2026-12-28-better-draft-choice in
its order (52 of 96 tokens, 12 of 256), then prose and code of more_prompts.json in turns, 128 tokens each, until UNTIL (seconds since
1970) or their end. Runs on the serving node."""
import hashlib, json, os, sys, time, urllib.request, uuid

URL, OUT, UNTIL = sys.argv[1].rstrip("/"), sys.argv[2], float(sys.argv[3])
HERE = os.path.dirname(os.path.abspath(__file__))
FIRST = json.load(open(f"{HERE}/../2026-12-28-better-draft-choice/prompts.json"))
MORE = json.load(open(f"{HERE}/more_prompts.json"))
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]


def ask(name, question, n):
    body = dict(model=MODEL, messages=[dict(role="user", content=question)], max_tokens=n, temperature=0, ignore_eos=True,
                stream=True, stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex,
                chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}; text = ""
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
             prompt=usage["prompt_tokens"], out=usage["completion_tokens"], sha=hashlib.sha256(text.encode()).hexdigest()[:12], text=text)
    result["requests"].append(g); json.dump(result, open(OUT, "w"), indent=1)
    print(name, g["ttft"], g["tps"], g["prompt"], g["sha"], flush=True)


result = dict(started=time.strftime("%FT%TZ", time.gmtime()), requests=[])
plan = [("fit", q, 96) for q in FIRST["fit"]]
plan += [x for p, c in zip(FIRST["prose"], FIRST["code"]) for x in (("prose", p, 256), ("code", c, 256))]
plan += [x for p, c in zip(MORE["prose"], MORE["code"]) for x in (("more prose", p, 128), ("more code", c, 128))]
for x in plan:
    if time.time() > UNTIL:
        break
    ask(*x)
print("ok", len(result["requests"]), "of", len(plan))
