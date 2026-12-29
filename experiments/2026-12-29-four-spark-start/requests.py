"""usage: requests.py URL SOURCE_DIR OUT.json SECONDS   A few requests for a first start, at temperature 0 but for `sampled`; begins no new group after SECONDS.

alone: two prose and two code questions, one at a time. four: the same four at once. again: alone once more.
sampled: the same four with a temperature and a fixed seed, one at a time, twice, and once all four at once.
8000: a prompt of about 8,000 tokens of source text, twice with a cache salt of its own, then once more from the saved prompt, then a next turn in the
same conversation, with the saved conversation and without.
scores: requests with prompt_logprobs, of about 200, 1,000 and 3,000 tokens, each twice.
settings: penalties, a bias, forbidden words and a budget for thinking, each twice, while a plain question runs beside them.
40000: one longer prompt, twice, if there is time.
Answers are kept as hashes only."""
import hashlib, json, math, os, sys, threading, time, urllib.request, uuid

URL, SOURCE, OUT, END = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], time.time() + float(sys.argv[4])
QUESTIONS = ["Explain how tides form and why some coasts have two high tides a day while others have one.",
             "Describe the causes and consequences of the fall of Constantinople in 1453.",
             "Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests.",
             "Write a Go HTTP middleware that rate-limits requests per client IP with a token bucket, with comments."]
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]
files = sorted(os.path.join(d, f) for d, _, fs in os.walk(SOURCE) for f in fs if f.endswith((".py", ".md", ".c")))
TEXT = "".join(open(f, encoding="utf-8", errors="replace").read() for f in files)
result, wrong = dict(started=time.strftime("%FT%TZ", time.gmtime()), groups=[]), []


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def post(path, body):
    request = urllib.request.Request(URL + path, json.dumps({"model": MODEL, "temperature": 0, **body}).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=300)


def chat(messages, n=128, salt=None, thinking=False, **more):
    if isinstance(messages, str):
        messages = [dict(role="user", content=messages)]
    body = dict(messages=messages, max_tokens=n, stream=True, stream_options={"include_usage": True}, cache_salt=salt or uuid.uuid4().hex, ignore_eos=True,
                chat_template_kwargs=dict(thinking=thinking, enable_thinking=thinking), **more)
    start = time.time(); first = last = None; answer = ""; usage = {}
    with post("/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            if event.get("error"):
                raise RuntimeError(str(event["error"])[:300])
            for c in event.get("choices") or []:
                d = c.get("delta") or {}; s = (d.get("reasoning") or d.get("reasoning_content") or "") + (d.get("content") or "")
                if s:
                    last = time.time(); first = first or last; answer += s
    if first is None:
        raise RuntimeError("an empty answer")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return dict(sha=sha(answer), text=answer, prompt=usage["prompt_tokens"], cached=cached, out=usage["completion_tokens"],
                first=round(first - start, 3), seconds=round(last - first, 3))


def scores(text):
    start = time.time()
    with post("/v1/completions", dict(prompt=text, max_tokens=1, prompt_logprobs=2, cache_salt=uuid.uuid4().hex)) as r:
        answer = json.loads(r.read())
    rows = answer["choices"][0]["prompt_logprobs"]; tokens = answer["usage"]["prompt_tokens"]
    values = [v["logprob"] for row in rows[1:] for v in row.values()]
    if len(rows) != tokens or not all(math.isfinite(v) and v <= 0 for v in values):
        raise RuntimeError(f"{len(rows)} scores for {tokens} tokens, or one that is no logarithm of a probability")
    return dict(sha=sha(json.dumps(rows, sort_keys=True)), prompt=tokens, out=1, first=round(time.time() - start, 3), seconds=0, mean=round(sum(values) / len(values), 4))


def group(name, calls):
    if time.time() > END:
        print(name, "left out: no time", flush=True); return None
    got = [None] * len(calls)

    def run(i):
        try:
            got[i] = calls[i]()
        except Exception as error:  # noqa: BLE001  the reason is the result
            body = error.read().decode("utf-8", "replace")[:300] if hasattr(error, "read") else ""
            got[i] = dict(error=f"{type(error).__name__}: {error} {body}")

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(calls))]
    [t.start() for t in threads]; [t.join() for t in threads]
    result["groups"].append(dict(name=name, at=time.strftime("%T", time.gmtime()), requests=[{k: v for k, v in g.items() if k != "text"} for g in got]))
    json.dump(result, open(OUT, "w"), indent=1)
    for g in got:
        if "error" in g:
            wrong.append(f"{name}: {g['error']}"); print(name, g["error"], flush=True)
        else:
            rate = f", then {(g['out'] - 1) / g['seconds']:.1f} tok/s" if g["seconds"] else ""
            print(f"{name}: {g['prompt']} tokens ({g.get('cached') or 0} saved), first after {g['first']} s{rate}, {g['sha']}", flush=True)
    return got


def same(what, *answers):
    if None in answers or any("error" in a for a in answers):
        return
    ok = len({a["sha"] for a in answers}) == 1
    print(f"  {what}: {'the same' if ok else 'DIFFERENT'}", flush=True)
    if not ok:
        wrong.append(f"{what}: different")


def source(at, size):
    return f"Say in a few sentences what this text is about.\n\n{TEXT[at:at + int(size * 3.6)]}"


alone = [group("alone", [lambda q=q: chat(q)]) for q in QUESTIONS]
four = group("four", [lambda q=q: chat(q) for q in QUESTIONS])
if four:
    for i, one in enumerate(alone):
        same(f"question {i + 1} alone and beside three", one and one[0], four[i])
SAMPLED = [dict(temperature=0.7, seed=11), dict(temperature=1.0, top_p=0.9, seed=12), dict(temperature=1.0, top_k=20, seed=13), dict(temperature=1.0, min_p=0.05, seed=14)]
sampled = [[group("sampled", [lambda s=s, q=q: chat(q, **s)]) for s, q in zip(SAMPLED, QUESTIONS)] for _ in range(2)]
for i, (first, second) in enumerate(zip(*sampled)):
    same(f"sampled answer {i + 1} with its seed, twice", first and first[0], second and second[0])
group("four sampled", [lambda s=s, q=q: chat(q, **s) for s, q in zip(SAMPLED, QUESTIONS)])
salt = uuid.uuid4().hex
long = [group("8000", [lambda s=s: chat(source(1000000, 8000), 64, s)]) for s in (None, salt, salt)]
if all(long):
    same("prompt of 8,000 tokens, twice and from the saved prompt", *[g[0] for g in long])
    turn = [dict(role="user", content=source(1000000, 8000)), dict(role="assistant", content=long[1][0].get("text", "")),
            dict(role="user", content="Which part of it is the most important, and why?")]
    turns = [group("next turn", [lambda s=s: chat(turn, 64, s)]) for s in (salt, None)]
    if all(turns):
        same("next turn, with the saved conversation and without", *[g[0] for g in turns])
for size in (200, 1000, 3000):
    twice = [group("scores", [lambda: scores(TEXT[500000:500000 + int(size * 3.6)])]) for _ in range(2)]
    if all(twice):
        same(f"scores of about {size} tokens, twice", *[g[0] for g in twice])
SETTINGS = [dict(frequency_penalty=0.6, presence_penalty=0.3, repetition_penalty=1.05), dict(logit_bias={"13": -5, "14": 2}),
            dict(bad_words=[" the", " and"]), dict(thinking=True, thinking_token_budget=48)]
both = [group("settings", [lambda s=s, q=q: chat(q, 96, **s) for s, q in zip(SETTINGS, QUESTIONS)] + [lambda: chat(QUESTIONS[0])]) for _ in range(2)]
if all(both):
    for i, name in enumerate(("penalties", "bias", "forbidden words", "budget for thinking")):
        same(name + ", twice", both[0][i], both[1][i])
    same("the plain question beside them", alone[0] and alone[0][0], both[0][4], both[1][4])
again = [group("again", [lambda q=q: chat(q)]) for q in QUESTIONS]
for i, one in enumerate(again):
    same(f"question {i + 1} at the start and at the end", alone[i] and alone[i][0], one and one[0])
large = [group("40000", [lambda: chat(source(2000000, 40000), 32)]) for _ in range(2)]
if all(large):
    same("prompt of 40,000 tokens, twice", *[g[0] for g in large])
print("not right:", "; ".join(wrong) if wrong else "nothing")
print("failed" if wrong else "ok")
