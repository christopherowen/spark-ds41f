"""usage: client.py URL OUT.json OFF [SECONDS1 SECONDS2 SECONDS4]

Runs on the serving node, temperature 0. Three questions are asked twice, first while the file OFF is there (no dry runs) and then without it: the
answers must be the same. Then prose and code in turns, 256 tokens each: one request at a time for SECONDS1, two for SECONDS2, four for SECONDS4."""
import hashlib, itertools, json, os, sys, threading, time, urllib.request, uuid

URL, OUT, OFF = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
SECONDS = [float(s) for s in sys.argv[4:7]] or [180, 150, 150]
Q = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json")))
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]
result, lock = dict(started=time.strftime("%FT%TZ", time.gmtime()), requests=[], same={}), threading.Lock()


def ask(name, question, n, at_once=1):
    body = dict(model=MODEL, messages=[dict(role="user", content=question)], max_tokens=n, temperature=0, ignore_eos=True, stream=True,
                stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}; text = ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or ""
                if s: last = time.perf_counter(); first = first or last; text += s
    g = dict(name=name, at_once=at_once, question=question[:200], started=t0, ended=last, ttft=round(first - t0, 3), tps=round((usage["completion_tokens"] - 1) / (last - first), 2),
             prompt=usage["prompt_tokens"], out=usage["completion_tokens"], sha=hashlib.sha256(text.encode()).hexdigest()[:12])
    with lock:
        result["requests"].append(g); json.dump(result, open(OUT, "w"), indent=1)
        print(name, at_once, g["ttft"], g["tps"], g["prompt"], g["sha"], flush=True)
    return text


ask("warm-up", "Count from one to thirty.", 48)
twice = [("prose", Q["prose"][-1]), ("code", Q["code"][-1]), ("code", Q["code"][-2])]
without = [ask("without dry runs, " + k, q, 128) for k, q in twice]
os.remove(OFF)
for (k, q), text in zip(twice, without):
    same = ask("with dry runs, " + k, q, 128) == text
    result["same"][q[:60]] = same; print("same answer:", same, flush=True)
turns, turn = itertools.cycle([x for p, c in zip(Q["prose"][:-2], Q["code"][:-2]) for x in (("prose", p), ("code", c))]), threading.Lock()
for at_once, seconds in zip((1, 2, 4), SECONDS):
    until = time.time() + seconds

    def work():
        while time.time() < until:
            with turn: k, q = next(turns)
            ask(k, q, 256, at_once)

    threads = [threading.Thread(target=work) for _ in range(at_once)]
    for t in threads: t.start()
    for t in threads: t.join()
json.dump(result, open(OUT, "w"), indent=1)
print("ok", len(result["requests"]), "requests; same answers:", list(result["same"].values()), flush=True)
