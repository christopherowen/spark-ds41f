"""Answers that end by themselves: when does the last word arrive, and when can the next turn start?

usage: answers.py URL OUT.json [REPEATS]   (run on the serving node; standard library only)

Every request is greedy, has its own cache salt and room for far more tokens than it needs, so the
model ends it. Groups: short, medium and long answers, tool calls and thinking one at a time;
conversations whose second turn is sent the moment the first ends; four at once.
"""
import hashlib, json, re, subprocess, sys, threading, time, urllib.request, uuid

URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
REPEATS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
SHORT = [
    "What is the capital of Australia? Answer in one sentence.",
    "How many legs does a spider have? Answer in one sentence.",
    "Translate to French: The train leaves at seven in the morning.",
    "Is 91 a prime number? Answer yes or no with a short reason.",
    "Name the three primary colours of light.",
    "What does HTTP status 404 mean? One sentence.",
    "Give a one-line shell command that counts the lines of every .py file in a directory.",
    "Fix the grammar and return only the sentence: She don't has no time for it.",
    "What year did the Berlin Wall fall? Answer with the year only.",
    "Convert 72 degrees Fahrenheit to Celsius. Give only the number, rounded to one decimal.",
    "Write a haiku about a lighthouse.",
    "Reply with the word ok.",
]
MEDIUM = [
    "Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation. Only the code.",
    "Return a JSON object with the keys name, population and country for Lisbon, Oslo and Vienna, as a list. Only the JSON.",
    "Explain in one paragraph why the sky is blue.",
    "List five uses for a paperclip, one line each.",
    "Write a polite three-sentence email that moves a meeting from Tuesday to Thursday.",
    "Write a SQL query that returns the ten customers with the highest total order value in 2025, with table and column names you choose. Only the SQL.",
    "Summarise the plot of Romeo and Juliet in four sentences.",
    "Write a Rust function that returns the median of a slice of f64, with a doc comment. Only the code.",
    "Compare TCP and UDP in a small Markdown table with four rows.",
    "Write a regular expression for an ISO date such as 2025-03-14 and explain each part briefly.",
]
LONG = [
    "Write a complete Python class for an LRU cache using only the standard library, with type hints and a few tests.",
    "Explain how a heat pump works, with its four main parts, for a homeowner. About 400 words.",
    "Write a short story of about 400 words about a clockmaker who receives a letter from the future.",
    "Write a Go HTTP middleware that limits requests per client IP with a token bucket, with comments.",
]
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a text file from the workspace.",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string", "description": "Path relative to the workspace root."},
        "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
        "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_shell", "description": "Run a shell command and return its output.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}, "timeout_s": {"type": "integer"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather of a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}}]
CALLS = [
    "Show me lines 10 to 40 of src/server/main.py.",
    "What is the weather in Reykjavik in celsius?",
    "Run the unit tests with pytest, quietly, and stop at the first failure.",
    "Open README.md and also list the files in the docs directory.",
    "Find every TODO comment in the src directory.",
    "Compare the weather in Madrid and Helsinki.",
]
THINK = [
    "A bat and a ball cost 1.10 together and the bat costs 1.00 more than the ball. What does the ball cost?",
    "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies?",
    "What is 17 times 23?",
]
TURNS = [
    ("What is a hash map? Two sentences.", "And what is its worst-case lookup time? One sentence."),
    ("Write a Python one-liner that reverses a string.", "Now one that reverses the words instead."),
    ("Name two moons of Jupiter.", "Which of them is larger? One sentence."),
    ("Give me a JSON object with the keys host and port for a local web server.", "Add a key named tls set to false. Only the JSON."),
    ("Translate to Spanish: Where is the library?", "Now to Italian."),
    ("Write a C function that adds two integers. Only the code.", "Now the same for doubles. Only the code."),
]
get = lambda p: urllib.request.urlopen(URL + p, timeout=30).read().decode()
MODEL = json.loads(get("/v1/models"))["data"][0]["id"]


def disk():
    line = next(l.split() for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")
    return int(line[5]) * 512


def counters():
    found = {}
    for line in get("/metrics").splitlines():
        m = re.match(r"(vllm:[\w:]+)(?:\{[^}]*\})? ([\d.eE+-]+)$", line)
        if m and re.search(r"spec_decode|generation_tokens_total|prefix_cache|preempt", m[1]) and "bucket" not in m[1]:
            found[m[1]] = found.get(m[1], 0) + float(m[2])
    return found


def ask(messages, salt, think=False, tools=None, limit=4096, **extra):
    body = dict(model=MODEL, messages=messages, max_tokens=limit, temperature=0, cache_salt=salt, stream=True,
                stream_options={"include_usage": True}, chat_template_kwargs=dict(thinking=think, enable_thinking=think), **extra)
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    sent = time.perf_counter()
    first = last = ended = None
    usage, text, calls, reason, stop = {}, "", "", None, None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            now, event = time.perf_counter(), json.loads(line[6:])
            usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                d = c.get("delta") or {}
                piece = (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "")
                called = json.dumps([t.get("function") for t in d["tool_calls"]]) if d.get("tool_calls") else ""
                if piece or called:
                    first, last = first or now, now
                    text += piece
                    calls += called
                if c.get("finish_reason"):
                    ended, reason, stop = now, c["finish_reason"], c.get("stop_reason")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return dict(sent=sent, first=first, last=last, ended=ended, prompt=usage.get("prompt_tokens"), cached=cached,
                out=usage.get("completion_tokens"), reason=reason, stop=stop, text=text, calls=calls,
                sha=hashlib.sha256((text + calls).encode()).hexdigest()[:12])


user = lambda text: [dict(role="user", content=text)]
salt = lambda: uuid.uuid4().hex
results = dict(started=time.strftime("%FT%TZ", time.gmtime()), groups=[])


def group(name, run, count):
    c0, d0, t0 = counters(), disk(), time.perf_counter()
    try:
        out = run()
    except Exception as x:
        out = [dict(error=repr(x)[:300])]
    wall = time.perf_counter() - t0
    time.sleep(0.5)
    c1 = counters()
    good = [o for o in out if "error" not in o]
    results["groups"].append(dict(name=name, requests=out, wall=wall, disk_gb=(disk() - d0) / 1e9,
                                  counters={k: v - c0.get(k, 0) for k, v in c1.items() if v != c0.get(k, 0)}))
    json.dump(results, open(OUT, "w"))
    print(time.strftime("%T"), name, "wall %.2f" % wall, "end", [round(o["ended"] - o["sent"], 3) for o in good],
          "first", [round(o["first"] - o["sent"], 3) for o in good], "out", [o["out"] for o in good],
          "cached", [o["cached"] for o in good], [o["reason"] for o in good], "errors", len(out) - len(good), flush=True)


def together(jobs):
    out = [None] * len(jobs)

    def go(i):
        try:
            out[i] = jobs[i]()
        except Exception as x:
            out[i] = dict(error=repr(x)[:300])
    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return out


def turns(pair):
    key = salt()
    one = ask(user(pair[0]), key)
    two = ask(user(pair[0]) + [dict(role="assistant", content=one["text"])] + user(pair[1]), key)
    return [one, two]


if __name__ == "__main__":
    for p in ["Summarise the plot of Hamlet.", "Write a Python script that renames photos by date."]:
        group("warm", lambda: [ask(user(p), salt(), limit=200)], 1)
    for r in range(REPEATS):
        for name, prompts in (("short", SHORT), ("medium", MEDIUM), ("long", LONG)):
            for p in prompts:
                group(name, lambda: [ask(user(p), salt())], 1)
        for p in CALLS:
            group("tools", lambda: [ask(user(p), salt(), tools=TOOLS)], 1)
        for p in THINK:
            group("think", lambda: [ask(user(p), salt(), think=True)], 1)
        for pair in TURNS:
            group("turns", lambda: turns(pair), 2)
        for name, prompts in (("c4-short", SHORT[:4]), ("c4-medium", MEDIUM[:4]), ("c4-mixed", SHORT[8:10] + LONG[:1] + MEDIUM[7:8])):
            group(name, lambda: together([lambda p=p: ask(user(p), salt()) for p in prompts]), 4)
    print("done", time.strftime("%T"))
