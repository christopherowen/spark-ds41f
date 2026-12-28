"""usage: client.py URL OUT.json GROUPS     Runs on the serving node, in a folder that holds docs/*.md.

Prompts by width, at temperature 0, 16 tokens of answer each. GROUPS, comma-separated:
  again  a new prompt, and the same text once more as a new conversation: most of its experts are still in memory (only the second is counted)
  turn   the second turn of a conversation: the first turn's rows are cached, the rows of the band are new
  new    a text that no request before had
  tail   a first chunk of 32,768 tokens and a last one as wide as the band
  one, four   decode: 256 tokens for one request, and for four at once
Each request records the time to its first token, the token rate after it, what the drive read before and after it, and the hash of its answer."""
import glob, hashlib, json, sys, threading, time, urllib.request, uuid

URL, OUT, GROUPS = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3].split(",")
WIDTHS = {"256-511": (290, 350, 420, 490), "512-767": (540, 610, 680, 750), "768-1023": (800, 870, 940, 1005), "1024-1535": (1080, 1200, 1340, 1490)}
CHUNK = 32768
PROSE = ["Explain how tides form and why some coasts have two high tides a day while others have one.",
         "Explain how vaccines train the immune system, from injection to long-term memory.",
         "Write an essay on how railways changed the economy of nineteenth-century Europe.",
         "Write a short story about a lighthouse keeper who finds a message in a bottle."]
CODE = ["Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests.",
        "Write a Go HTTP middleware that rate-limits requests per client IP with a token bucket, with comments.",
        "Write a Rust function that parses a CSV line with quoted fields, and unit tests for the edge cases.",
        "Write a C function that parses an IPv4 address without library calls, with tests."]


def post(path, body):
    return urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800)


MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]
SOURCE = "".join(open(p).read() for p in sorted(glob.glob("docs/*.md")))
samples, results = [], []


def watch():
    while True:
        disk = next(int(l.split()[5]) * 512 for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")
        free = next(int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        samples.append((time.perf_counter(), disk, free))
        time.sleep(0.02)


def read_by(t):
    return next((b for s, b, _ in reversed(samples) if s <= t), samples[0][1])


def tokens(text):
    with post("/tokenize", dict(model=MODEL, prompt=text)) as r:
        return json.loads(r.read())["count"]


place = 0


def text_of(count):
    """The next COUNT tokens of the documents, within one or two; no two calls share a line of them."""
    global place
    size = int(count * 3.8)
    for _ in range(12):
        got = tokens(SOURCE[place: place + size])
        if abs(got - count) <= 2:
            break
        size += round((count - got) * 3.5) or (1 if got < count else -1)
    part = SOURCE[place: place + size]
    place += size + 200
    return part


def ask(messages, n, salt=None):
    body = dict(model=MODEL, messages=messages, max_tokens=n, temperature=0, stream=True, ignore_eos=True, cache_salt=salt or uuid.uuid4().hex,
                stream_options={"include_usage": True}, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    t0 = time.perf_counter(); first = last = None; usage = {}; text = ""
    with post("/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or ""
                if s:
                    last = time.perf_counter(); first = first or last; text += s
    end = time.perf_counter()
    first, last = first or end, last or end
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return dict(t0=t0, first=first, last=last, prompt=usage.get("prompt_tokens"), cached=cached, out=usage.get("completion_tokens"),
                sha=hashlib.sha256(text.encode()).hexdigest()[:12]), text


def keep(group, band, got):
    time.sleep(0.05)
    t0, first, last = min(g["t0"] for g in got), max(g["first"] for g in got), max(g["last"] for g in got)
    row = dict(group=group, band=band, rows=got[0]["prompt"] - got[0]["cached"], ttft=round(first - t0, 4),
               tps=round(sum(g["out"] - 1 for g in got) / max(last - min(g["first"] for g in got), 1e-9), 3),
               gb_first=round((read_by(first) - read_by(t0)) / 1e9, 3), gb_after=round((read_by(last) - read_by(first)) / 1e9, 3),
               available_gib=round(min(m for s, _, m in samples if s >= t0), 2), requests=got)
    results.append(row)
    json.dump(dict(groups=results), open(OUT, "w"), indent=1)
    print({k: row[k] for k in ("group", "band", "rows", "ttft", "tps", "gb_first")}, flush=True)


user = lambda text: [dict(role="user", content=text)]
QUESTION = "Say in a few sentences what this text is about.\n\n"
threading.Thread(target=watch, daemon=True).start()
time.sleep(0.1)
for text in ("Summarise the plot of Hamlet.", "Write a Python script that renames photos by date.", QUESTION + text_of(900)):
    ask(user(text), 64)
for group in GROUPS:
    # Every group has its own part of the documents, so that a group reads the same text whichever groups ran before it.
    place = {"again": 0, "turn": 120_000, "new": 240_000, "tail": 0}.get(group, 0) + 6_000
    for band, widths in WIDTHS.items():
        if group == "again":
            for width in widths[1::2]:
                text = QUESTION + text_of(width - 25)
                ask(user(text), 16)
                keep(group, band, [ask(user(text), 16)[0]])
        elif group == "turn":
            for width in widths[::2]:
                salt = uuid.uuid4().hex
                talk = user(QUESTION + text_of(300))
                _, said = ask(talk, 32, salt)
                talk += [dict(role="assistant", content=said), dict(role="user", content="And this part?\n\n" + text_of(width - 20))]
                keep(group, band, [ask(talk, 16, salt)[0]])
        elif group == "new":
            for width in widths:
                keep(group, band, [ask(user(QUESTION + text_of(width - 25)), 16)[0]])
        elif group == "tail":
            keep(group, band, [ask(user(f"Part {band}. " + QUESTION + text_of(CHUNK + widths[2] - 35)), 16)[0]])
            place = 6_000  # the documents hold about five such texts; the band's name in front keeps them apart
    if group == "one":
        for prose, code in zip(PROSE, CODE):
            keep("one-prose", None, [ask(user(prose), 256)[0]])
            keep("one-code", None, [ask(user(code), 256)[0]])
    if group == "four":
        for name, texts in (("prose", PROSE), ("code", CODE)):
            time.sleep(3)
            got = [None] * 4

            def one(i):
                got[i] = ask(user(texts[i]), 256)[0]

            threads = [threading.Thread(target=one, args=(i,)) for i in range(4)]
            [t.start() for t in threads]; [t.join() for t in threads]
            keep("four-" + name, None, got)
print("lowest MemAvailable GiB", min(g["available_gib"] for g in results))
print("ok")
