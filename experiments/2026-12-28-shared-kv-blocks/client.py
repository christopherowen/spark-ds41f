"""usage: client.py URL OUT.json GROUPS [UNTIL]   (GROUPS: comma-separated of c1, c4, chats, short, long, huge, full, back, once, again, nocache)

Temperature 0. c1: prose and code, one request at a time. c4: four at once. chats: four chats of four turns that start
with about 6,000 tokens. short: two short questions, and two more that go on only in `once`. long and huge: a prompt of
about 30K (100K) tokens and a short request right after it. full: a prompt of nearly the full context, and its next turn.
back: every chat and the first two short questions go on. once: the other two go on for the first time. again: every next turn of a chat so far
and of `back` is sent once more, as it was, after a new prompt of about 100K tokens has taken memory's blocks; its answer must be the same. nocache: the
same next turn of seven conversations from memory and without any cache. No group begins after UNTIL (seconds since 1970).
Each group records its first-token time, token rate, what the drive read and wrote and the memory available, each request
its cached tokens and a hash of its answer. Runs on the serving node, in the checkout (its texts are old READMEs)."""
import glob, hashlib, json, sys, threading, time, urllib.request, uuid

URL, OUT, GROUPS = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3].split(",")
UNTIL = float(sys.argv[4]) if len(sys.argv) > 4 else float("inf")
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
WARM = ["Summarise the plot of Hamlet.", "Write a Python script that renames photos by date.",
        "Explain how a heat pump works.", "Write a C++ matrix class with operator overloading."]
ASK = "Say in a few sentences what this text is about.\n\n"
TURNS = ["Which numbers in it matter most, and why?", "What would you try next, given these results?",
         "Write that up as three short points for a colleague.", "Which of the three is the least certain?"]
TEXT = "".join(open(p, errors="replace").read() for p in sorted(glob.glob("experiments/2026-1[01]*/README.md")))
FULL_TOKENS = 1_047_000  # of the 1,048,576; the next turn needs some
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]


def disk():
    """Bytes read and written so far."""
    fields = next(l.split() for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")
    return int(fields[5]) * 512, int(fields[9]) * 512


def available():
    return next(int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))


def ask(messages, n, salt):
    body = dict(model=MODEL, messages=messages, max_tokens=n, temperature=0, ignore_eos=True, stream=True,
                stream_options={"include_usage": True}, cache_salt=salt,
                chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}; text = ""
    with urllib.request.urlopen(req, timeout=1800) as r:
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
    return dict(t0=t0, first=first or end, last=last or end, prompt=usage.get("prompt_tokens"),
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                out=usage.get("completion_tokens"), text=text, sha=hashlib.sha256(text.encode()).hexdigest()[:12])


def tokens_of(text):
    body = dict(model=MODEL, prompt=text, add_special_tokens=False)
    req = urllib.request.Request(URL + "/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())["count"]


def full_text():
    text = (TEXT * 3)[:3_400_000]
    for _ in range(4):
        count = tokens_of(ASK + text)
        if FULL_TOKENS - 300 <= count <= FULL_TOKENS:
            break
        text = (TEXT * 3)[:int(len(text) * (FULL_TOKENS - 100) / count)]
    return ASK + text


result = dict(started=time.strftime("%FT%TZ", time.gmtime()), skipped=[], groups=[])
low = [available()]


def watch():
    while True:
        low[0] = min(low[0], available())
        time.sleep(0.1)


def group(name, chats, tokens=256, salts=None):
    """``chats``: one list of messages, or one question, per request; all start at once."""
    chats = [[dict(role="user", content=c)] if isinstance(c, str) else c for c in chats]
    salts = salts or [uuid.uuid4().hex for _ in chats]
    got, d0 = [None] * len(chats), disk()
    low[0] = available()

    def one(i):
        got[i] = ask(chats[i], tokens, salts[i])

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(chats))]
    [t.start() for t in threads]; [t.join() for t in threads]
    t0, first, last = min(g["t0"] for g in got), max(g["first"] for g in got), max(g["last"] for g in got)
    answers, d1 = [g.pop("text") for g in got], disk()
    g = dict(name=name, at=round(t0 - START, 1), ttft=round(first - t0, 3),
             tps=round(sum(g["out"] - 1 for g in got) / (last - min(g["first"] for g in got)), 2),
             whole=round(last - t0, 3), gb=round((d1[0] - d0[0]) / 1e9, 2), written_gb=round((d1[1] - d0[1]) / 1e9, 3),
             low_gib=round(low[0], 2), requests=got)
    result["groups"].append(g)
    result["written_gb"] = round((d1[1] - WRITTEN) / 1e9, 2)
    json.dump(result, open(OUT, "w"), indent=1)
    print(name, {k: g[k] for k in ("at", "ttft", "tps", "whole", "gb", "low_gib")}, [r["cached"] for r in got], flush=True)
    return answers


START, WRITTEN = time.perf_counter(), disk()[1]
threading.Thread(target=watch, daemon=True).start()
talks = [[dict(role="user", content=ASK + TEXT[i * 40_000:][:24_000])] for i in range(4)]
talks += [[dict(role="user", content=q)] for q in (PROSE[6], CODE[6], PROSE[7], CODE[7])]
salts = [uuid.uuid4().hex for _ in talks]
sent = []  # next turns, as sent, for `again`


def turn(i, name, question=None):
    if question:
        talks[i].append(dict(role="user", content=question))
    answer, = group(name, [talks[i]], 64, [salts[i]])
    if question and not name.endswith("short"):
        sent.append((name, list(talks[i]), salts[i], answer, result["groups"][-1]["requests"][0]["cached"]))
    talks[i].append(dict(role="assistant", content=answer))


for text in WARM:
    group("warm", [text])
backs = 0
for name in GROUPS:
    if time.time() > UNTIL:
        result["skipped"].append(name)
        json.dump(result, open(OUT, "w"), indent=1)
        print("no time for", name, flush=True)
    elif name == "c1":
        for prose, code in zip(PROSE[:5], CODE[:5]):
            group("c1-prose", [prose])
            group("c1-code", [code])
    elif name == "c4":
        for kind, texts in (("prose", PROSE), ("code", CODE)):
            group(f"c4-{kind}", texts[:4])
            group(f"c4-{kind}", texts[4:])
    elif name == "chats":
        for i in range(4):
            turn(i, "chat-first")
        for question in TURNS[:3]:
            for i in range(4):
                turn(i, "chat-next", question)
    elif name == "short":
        for i in range(4, 8):
            turn(i, "short")
    elif name == "long":
        for i in range(2):
            group("long", [ASK + TEXT[200_000 + i * 130_000:][:120_000]], 64)
            group("after-long", [PROSE[5 + i]], 64)
    elif name == "huge":
        group("huge", [ASK + TEXT[500_000:][:400_000]], 64)
        group("after-huge", [PROSE[7]], 64)
    elif name == "full":
        salt, text = uuid.uuid4().hex, full_text()
        answer, = group("full", [text], 64, [salt])
        messages = [dict(role="user", content=text), dict(role="assistant", content=answer), dict(role="user", content=TURNS[0])]
        group("full-next", [messages], 64, [salt])
    elif name == "back":
        backs += 1
        for i in range(4):
            turn(i, f"back-{backs}", TURNS[3])
        for i in range(4, 6):
            turn(i, f"back-{backs}-short", TURNS[2])
    elif name == "once":
        for i in range(6, 8):
            turn(i, "once", TURNS[2])
    elif name == "again":
        group("evict", [ASK + TEXT[1_000_000:][:400_000]], 8)
        for first, messages, salt, answer, cached in sent:
            text, = group("again", [messages], 64, [salt])
            g = result["groups"][-1]
            result.setdefault("again", []).append(dict(first=first, cached=[cached, g["requests"][0]["cached"]], gb=g["gb"], same=text == answer))
            if text != answer:
                print("DIFFERENT the second time:", first, repr(answer[:300]), repr(text[:300]), flush=True)
        same = [a["same"] for a in result["again"]]
        print(f"sent again: {sum(same)} of {len(same)} answers the same", flush=True)
        json.dump(result, open(OUT, "w"), indent=1)
    elif name == "nocache":
        for i, n in enumerate((3_000, 5_000, 7_000, 9_000, 12_000, 15_000, 20_000)):
            talk, kept = [dict(role="user", content=ASK + TEXT[2_000_000 + i * 30_000:][:n])], uuid.uuid4().hex
            answer, = group("same-first", [talk], 48, [kept])
            talk = [*talk, dict(role="assistant", content=answer), dict(role="user", content=TURNS[i % 4])]
            memory, = group("same-memory", [talk], 96, [kept])
            fresh, = group("same-fresh", [talk], 96)
            print("the answer from memory and without a cache:", "the same" if memory == fresh else "different", flush=True)
    else:
        sys.exit(f"no group {name}")
print(f"{result.get('written_gb')} GB written to the drive")
print("ok")
