"""usage: varied.py URL SOURCE_DIR OUT.json [chunks]. The client of 2026-12-29-two-spark-window, unchanged: texts so different that the number of expert slots shows.

Temperature 0, every request with a cache salt of its own, so that none finds a saved prompt. About ten minutes on two Sparks.
longest: a prompt of 120,000 tokens before all else, longer than any that is timed: the most memory that a prompt takes, before anything is measured.
one, four, eight: prose and code, 256 tokens a request (eight: 160). mix: two copies beside two answers.
short: four short code questions at once after a pause, 64 tokens; their first token waits for the experts of all four.
300 to 100000: prompts of about so many tokens of source text, one at a time, each with a text of its own, 32 tokens; a short chat before each, so
that the slots hold what a chat leaves.
again: the first questions of `one` once more at the end: the same answers, or the two nodes do not compute the same.
chunks: only the first questions of `one` and `four`, then prompts of 8,000, 20,000, 30,000 and 120,000 tokens with 128 tokens after each: about five minutes.
Times are the clock's, so that the samples of both nodes (sample.py) can be laid beside them; `times` has the arrival of every piece of an answer, one a step."""
import hashlib, json, os, random, re, sys, threading, time, urllib.request, uuid

URL, SOURCE, OUT = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
PROSE = ["Explain how tides form and why some coasts have two high tides a day while others have one.",
         "Describe the causes and consequences of the fall of Constantinople in 1453.",
         "Explain how vaccines train the immune system, from injection to long-term memory.",
         "Write an essay on how railways changed the economy of nineteenth-century Europe.",
         "Explain why the sky is blue and sunsets are red, for a curious twelve-year-old.",
         "Describe how the printing press changed religion and politics in early modern Europe.",
         "Explain how central banks use interest rates to slow inflation, and what can go wrong.",
         "Write a short story about a lighthouse keeper who finds a message in a bottle."]
CODE = ["Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests.",
        "Write a Go HTTP middleware that rate-limits requests per client IP with a token bucket, with comments.",
        "Write a Rust function that parses a CSV line with quoted fields, and unit tests for the edge cases.",
        "Write a TypeScript React hook that fetches paginated data with caching and cancellation.",
        "Write a Python script that finds duplicate files in a folder tree by size and then by hash.",
        "Write a SQL schema and queries for a library that lends books, with overdue notices.",
        "Write a C function that parses an IPv4 address without library calls, with tests.",
        "Write a Bash script that rotates log files by size and keeps the last five, with comments."]
SHORT = [["Reverse a linked list in C.", "Merge two dicts in Python.", "Sum a list in Haskell.", "Read a file in Go."],
         ["Sort strings by length in Java.", "Check a palindrome in Rust.", "Flatten a list in Python.", "Swap two ints in C."],
         ["Count words in Bash.", "Debounce a function in JavaScript.", "Parse JSON in Swift.", "Join two tables in SQL."],
         ["Binary search in C++.", "Memoize a function in Python.", "Trim a string in Kotlin.", "Open a socket in Ruby."]]
CHATS = ["Why do cats purr?", "Write a Bash loop over CSV files.", "How do central banks slow inflation?", "Write a SQL query for the top ten customers.",
         "Tell a short story about a clock.", "Write a C function that counts bits.", "How does a sailing boat move against the wind?",
         "Write a JavaScript function that formats dates."]
WARM = ["Summarise the plot of Hamlet.", "Write a Python script that renames photos by date.",
        "Explain how a heat pump works.", "Write a C++ matrix class with operator overloading."]
SIZES = [300, 1500, 4000, 16000] * 2 + [300, 1500, 4000, 40000, 100000] * 2  # in this order, so that every length sees early and late slots
CHUNKS = sys.argv[4:] == ["chunks"]
if CHUNKS:  # one, two, two and eight chunks of 16,384 tokens; one, one, one and four of 32,768
    SIZES = [8000, 30000, 120000, 20000, 8000, 30000, 120000, 20000, 8000, 30000]
CHARS_PER_TOKEN = 3.6
get = lambda p: urllib.request.urlopen(URL + p, timeout=30).read().decode()
MODEL = json.loads(get("/v1/models"))["data"][0]["id"]
files = sorted(os.path.join(d, f) for d, _, fs in os.walk(SOURCE) for f in fs if f.endswith((".py", ".md", ".c")))
TEXTS = [open(f, encoding="utf-8", errors="replace").read() for f in files]
TEXT = "".join(TEXTS)
result = dict(started=time.strftime("%FT%TZ", time.gmtime()), groups=[])


def counters():
    c = {}
    for line in get("/metrics").splitlines():
        m = re.match(r"([\w:]+)(?:\{[^}]*\})? ([\d.eE+-]+)$", line)
        if m and re.search(r"spec_|steps_total|accepted|draft", m[1]) and "bucket" not in m[1]:
            c[m[1]] = c.get(m[1], 0) + float(m[2])
    return c


def chat(text, n, eos):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=n, temperature=0, stream=True, ignore_eos=not eos,
                stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.time(); first = last = None; usage = {}; answer = ""; times = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or ""
                if s:
                    last = time.time(); first = first or last; answer += s; times.append(round(last, 3))
    if first is None or not usage.get("completion_tokens"):
        raise SystemExit(f"an empty answer to {text[:60]!r}")
    return dict(start=start, first=first, last=last, prompt=usage["prompt_tokens"], out=usage["completion_tokens"], sha=hashlib.sha256(answer.encode()).hexdigest()[:12], times=times)


def group(name, texts, tokens=256, pause=0.5, eos=False):
    time.sleep(pause)
    c0, got = counters(), [None] * len(texts)

    def one(i):
        got[i] = chat(texts[i], tokens if isinstance(tokens, int) else tokens[i], eos)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(texts))]
    [t.start() for t in threads]; [t.join() for t in threads]
    if None in got:
        raise SystemExit(f"a request of {name} failed")
    c1 = counters()
    result["groups"].append(dict(name=name, counters={k: v - c0.get(k, 0) for k, v in c1.items() if v != c0.get(k, 0)}, requests=got))
    json.dump(result, open(OUT, "w"), indent=1)
    rate = sum(g["out"] - 1 for g in got) / (max(g["last"] for g in got) - min(g["first"] for g in got))
    print(name, got[-1]["prompt"], "first token", round(max(g["first"] - g["start"] for g in got), 3), "s, then", round(rate, 1), "tok/s", flush=True)


def source(index, size):
    """The text of prompt ``index``: a part of the source that no other prompt has at its start; ``longest`` takes the last."""
    length = int(size * CHARS_PER_TOKEN)
    at = index * (len(TEXT) - 460000) // len(SIZES)
    return f"Part {index}. Say in a few sentences what this text is about.\n\n{TEXT[at:at + length]}"


def repeat(seed, size):
    text = random.Random(seed).choice([t for t in TEXTS if len(t) > 9000])[: size * 4]
    return f"Repeat the following text exactly, from its first character to its last, and write nothing else.\n\n{text}"


group("longest", [source(len(SIZES), 120000)], tokens=32)
for text in WARM:
    group("warm", [text])
for i in range(2 if CHUNKS else 4):
    group("one prose", [PROSE[i]])
    group("one code", [CODE[i]])
for i in (0,) if CHUNKS else (0, 4):
    group("four prose", PROSE[i:i + 4], pause=2)
    group("four code", CODE[i:i + 4], pause=2)
for i in () if CHUNKS else (0, 4):
    group("eight", PROSE[i:i + 4] + CODE[i:i + 4], tokens=160, pause=2)
for i in range(0 if CHUNKS else 2):
    group("mix", [repeat(41 + 2 * i, 900), PROSE[1 + i], repeat(42 + 2 * i, 900), CODE[1 + i]], tokens=[600, 160, 600, 160], pause=2)
for texts in () if CHUNKS else SHORT:
    group("short", texts, tokens=64, pause=2)
for i, size in enumerate(SIZES):
    group("chat", [CHATS[i % len(CHATS)]], tokens=96)
    group(str(size), [source(i, size)], tokens=128 if CHUNKS else 32)
for i in range(2):
    group("again prose", [PROSE[i]])
    group("again code", [CODE[i]])
print("ok")
