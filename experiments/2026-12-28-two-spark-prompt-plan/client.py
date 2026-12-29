"""usage: client.py URL SOURCE_DIR OUT.json GROUPS   (GROUPS: comma-separated of decode, prompts, beside)

Temperature 0, every request with a cache salt of its own, so none finds a saved prompt.
decode: prose and code, one request at a time and four at once, 256 tokens, before and after the prompts.
prompts: source text of about 8K, 30K, 60K, 120K and 260K tokens, one at a time, twice with other text, and
a short chat before each, so that the slots hold what a chat leaves. SIZES=8,30 picks sizes.
beside: a 60K prompt that arrives while a chat runs.
Times are the clock's, so that the samples of both nodes (sample.py) can be laid beside them."""
import hashlib, json, os, sys, threading, time, urllib.request, uuid

URL, SOURCE, OUT, GROUPS = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], sys.argv[4].split(",")
SIZES = [int(s) for s in os.environ.get("SIZES", "8,30,60,120,260").split(",")]
PROSE = ["Explain how tides form and why some coasts have two high tides a day while others have one.",
         "Describe the causes and consequences of the fall of Constantinople in 1453.",
         "Explain how vaccines train the immune system, from injection to long-term memory.",
         "Write an essay on how railways changed the economy of nineteenth-century Europe."]
CODE = ["Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests.",
        "Write a Go HTTP middleware that rate-limits requests per client IP with a token bucket, with comments.",
        "Write a Rust function that parses a CSV line with quoted fields, and unit tests for the edge cases.",
        "Write a TypeScript React hook that fetches paginated data with caching and cancellation."]
WARM = ["Summarise the plot of Hamlet.", "Write a Python script that renames photos by date.",
        "Explain how a heat pump works.", "Write a C++ matrix class with operator overloading."]
CHATS = ["Why is the sky blue and the sunset red?", "Write a Bash script that rotates log files by size.",
         "How do central banks slow inflation?", "Write a SQL schema for a library that lends books.",
         "Tell a short story about a lighthouse keeper.", "Write a C function that parses an IPv4 address.",
         "How did the printing press change religion?", "Write a Python script that finds duplicate files.",
         "How does a sailing boat move against the wind?", "Write a JavaScript function that formats dates."]
CHARS_PER_TOKEN = 3.6

files = sorted(os.path.join(d, f) for d, _, fs in os.walk(SOURCE) for f in fs if f.endswith((".py", ".md", ".c")))
TEXT = "".join(open(f, encoding="utf-8", errors="replace").read() for f in files)
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]
result = dict(started=time.strftime("%FT%TZ", time.gmtime()), groups=[])


def chat(text, n):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=n, temperature=0, stream=True,
                ignore_eos=True, stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex,
                chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.time(); first = last = None; usage = {}; answer = ""; gap = 0.0
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or ""
                if s:
                    now = time.time(); gap = max(gap, now - (last or now)); last = now; first = first or now; answer += s
    return dict(start=start, first=first or time.time(), last=last or time.time(), longest_gap=round(gap, 3),
                prompt=usage.get("prompt_tokens"), out=usage.get("completion_tokens"),
                sha=hashlib.sha256(answer.encode()).hexdigest()[:12], answer=answer)


def group(name, texts, tokens=256, delay=0.0):
    got = [None] * len(texts)

    def one(i):
        time.sleep(i * delay)
        got[i] = chat(texts[i], tokens[i] if isinstance(tokens, list) else tokens)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(texts))]
    [t.start() for t in threads]; [t.join() for t in threads]
    result["groups"].append(dict(name=name, requests=got))
    json.dump(result, open(OUT, "w"), indent=1)
    rate = sum(g["out"] - 1 for g in got) / (max(g["last"] for g in got) - min(g["first"] for g in got))
    print(name, got[-1]["prompt"], "first token", round(got[-1]["first"] - got[-1]["start"], 3), "s, then", round(rate, 1), "tok/s", flush=True)


def decode(when):
    for kind, texts in (("prose", PROSE), ("code", CODE)):
        for text in texts:
            group(f"{when} {kind} x1", [text])
        group(f"{when} {kind} x4", texts)


def source(index, size):
    """The text of prompt ``index``: a part of the source that no other prompt has."""
    length = int(size * 1024 * CHARS_PER_TOKEN)
    at = index * (len(TEXT) - 260 * 1024 * 4) // 10
    return f"Part {index}. Say in a few sentences what this text is about.\n\n{TEXT[at:at + length]}"


for text in WARM:
    group("warm", [text])
if "decode" in GROUPS:
    decode("before")
if "prompts" in GROUPS:
    for turn in range(2):
        for i, size in enumerate(SIZES):
            group("chat", [CHATS[(turn * len(SIZES) + i) % len(CHATS)]], 128)
            time.sleep(0.5)
            group(f"{size}K", [source(turn * 5 + i, size)], 256 if size == 120 else 64)
if "beside" in GROUPS:
    group("beside", [PROSE[3], source(9, 60)], [500, 64], delay=2.0)
if "decode" in GROUPS:
    decode("after")
print("ok")
