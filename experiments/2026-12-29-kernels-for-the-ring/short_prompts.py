"""Time to the first token of short prompts of exact lengths, one at a time, on a running engine.

short_prompts.py URL SOURCE_DIR OUT.json [SECONDS] [LENGTH ...]
short_prompts.py compare BASE.json NEW.json [MORE_BASE.json,MORE_NEW.json ...]

Every length gets the same 12 texts in each of three rounds, in a drawn order that is the same in every run, so two engines answer the same requests. A prompt is never cached: each has a salt of its own.
One token is asked for, with the scores of five; their digest tells whether two engines computed the same. `compare` pairs request by request and gives the median of the differences in ms
with the range of 95 of 100 redraws of the texts. SECONDS (240): begins no request after it.
"""
import hashlib, json, os, random, statistics, sys, time, urllib.request, uuid

LENGTHS = (64, 128, 192, 224, 256, 258, 288, 320, 352, 384, 408, 409, 448, 511, 512, 640, 768, 1024)
TEXTS, ROUNDS = 12, 3


def post(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=120)


def run(url, source, out, seconds, lengths):
    url, end = url.rstrip("/"), time.time() + seconds
    model = json.loads(urllib.request.urlopen(url + "/v1/models", timeout=30).read())["data"][0]["id"]
    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(source) for f in fs if f.endswith((".py", ".md", ".c")))
    text = "".join(open(f, encoding="utf-8", errors="replace").read() for f in files)
    step = len(text) // (TEXTS + 1)
    prompts = []
    for n in range(TEXTS):
        tokens = json.loads(post(url + "/tokenize", dict(model=model, prompt=text[n * step:n * step + 8 * max(lengths)])).read())["tokens"]
        assert len(tokens) >= max(lengths), "the source text is too short"
        prompts.append(tokens)
    order = [(r, length, n) for r in range(ROUNDS) for length, n in random.Random(29 + r).sample([(a, b) for a in lengths for b in range(TEXTS)], len(lengths) * TEXTS)]
    rows = []
    for warm in range(4):  # the first requests after a pause are not kept
        ask(url, model, prompts[warm][:300])
    for r, length, n in order:
        if time.time() > end:
            print("no time left, stopped after", len(rows), "requests"); break
        rows.append(dict(round=r, length=length, text=n, **ask(url, model, prompts[n][:length])))
    json.dump(dict(url_model=model, at=time.strftime("%FT%TZ", time.gmtime()), source=hashlib.sha256(text.encode()).hexdigest()[:12], rows=rows), open(out, "w"))
    for length in lengths:
        got = [r["ms"] for r in rows if r["length"] == length]
        if got:
            print(f"{length:5d} tokens: {statistics.median(got):7.1f} ms, {min(got):.1f} to {max(got):.1f}, {len(got)} requests")


def ask(url, model, tokens):
    body = dict(model=model, prompt=tokens, max_tokens=1, temperature=0, logprobs=5, stream=True, stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex)
    start, first, scores, usage = time.perf_counter(), None, None, {}
    with post(url + "/v1/completions", body) as answer:
        for raw in answer:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            if event.get("error"):
                raise RuntimeError(str(event["error"])[:300])
            if event.get("choices") and first is None:
                first, scores = time.perf_counter(), event["choices"][0].get("logprobs")
    if first is None or usage["prompt_tokens"] != len(tokens):
        raise RuntimeError(f"no token, or {usage.get('prompt_tokens')} tokens instead of {len(tokens)}")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return dict(ms=round((first - start) * 1000, 3), cached=cached, sha=hashlib.sha256(json.dumps(scores, sort_keys=True).encode()).hexdigest()[:12])


def compare(pairs):
    gains, texts_differ, sums = {}, {}, {}
    for base, new in pairs:
        a, b = (json.load(open(p)) for p in (base, new))
        assert a["source"] == b["source"], "not the same texts"
        b = {(r["round"], r["length"], r["text"]): r for r in b["rows"]}
        for r in a["rows"]:
            other = b.get((r["round"], r["length"], r["text"]))
            if other:
                gains.setdefault(r["length"], {}).setdefault(r["text"], []).append(r["ms"] - other["ms"])
                sums.setdefault(r["length"], []).append(r["ms"])
                texts_differ[r["length"]] = texts_differ.get(r["length"], 0) + (r["sha"] != other["sha"])
    draw = random.Random(7)
    print("tokens  base ms   faster by, ms          per cent  other scores")
    for length, texts in sorted(gains.items()):
        middle = statistics.median(v for t in texts.values() for v in t)
        redrawn = sorted(statistics.median(v for t in draw.choices(list(texts.values()), k=len(texts)) for v in t) for _ in range(1000))
        base = statistics.median(sums[length])
        print(f"{length:6d}  {base:7.1f}  {middle:+6.2f} [{redrawn[25]:+.2f}, {redrawn[974]:+.2f}]  {100 * middle / base:+7.2f}  {texts_differ[length]} of {len(sums[length])}")


if sys.argv[1] == "compare":
    compare([(sys.argv[2], sys.argv[3])] + [tuple(p.split(",")) for p in sys.argv[4:]])
else:
    run(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 240.0, tuple(int(n) for n in sys.argv[5:]) or LENGTHS)
