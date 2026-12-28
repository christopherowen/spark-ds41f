"""usage: client.py URL OUT.json    One request at a time, temperature 0. First the prompts that fit the predictor, 80
tokens each: prompts.json and the first six prose and six code prompts. Then the last six of each, 256 tokens each, which
test it. Records the first-token time, token rate, the drive's reads, and a hash of the answer. Runs on the serving node."""
import hashlib, json, os, sys, time, urllib.request, uuid

URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
PROSE = ["Explain how tides form and why some coasts have two high tides a day while others have one.",
         "Describe the causes and consequences of the fall of Constantinople in 1453.",
         "Explain how vaccines train the immune system, from injection to long-term memory.",
         "Write an essay on how railways changed the economy of nineteenth-century Europe.",
         "Explain why the sky is blue and sunsets are red, for a curious twelve-year-old.",
         "Describe how the printing press changed religion and politics in early modern Europe.",
         "Explain how central banks use interest rates to slow inflation, and what can go wrong.",
         "Write a short story about a lighthouse keeper who finds a message in a bottle.",
         "Explain how the human heart keeps its rhythm and what happens when it loses it.",
         "Describe a day in a medieval market town from the point of view of a baker.",
         "Explain what plate tectonics is and how scientists came to accept it.",
         "Compare the philosophies of Stoicism and Epicureanism for someone new to both."]
CODE = ["Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests.",
        "Write a Go HTTP middleware that rate-limits requests per client IP with a token bucket, with comments.",
        "Write a Rust function that parses a CSV line with quoted fields, and unit tests for the edge cases.",
        "Write a TypeScript React hook that fetches paginated data with caching and cancellation.",
        "Write a Python script that finds duplicate files in a folder tree by size and then by hash.",
        "Write a SQL schema and queries for a library that lends books, with overdue notices.",
        "Write a C function that parses an IPv4 address without library calls, with tests.",
        "Write a Bash script that rotates log files by size and keeps the last five, with comments.",
        "Write a Java class for a thread-safe bounded queue with blocking put and take, and tests.",
        "Write a JavaScript function that deep-clones objects, including maps, sets and cycles, with examples.",
        "Write a Python command-line tool that converts Markdown tables to CSV, with argparse and error handling.",
        "Write a C# method that merges overlapping date ranges, with XML comments and unit tests."]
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
for q in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json"))):
    ask("fit", q, 80)
for p, c in zip(PROSE[:6], CODE[:6]):
    ask("fit", p, 80)
    ask("fit", c, 80)
for p, c in zip(PROSE[6:], CODE[6:]):
    ask("prose", p)
    ask("code", c)
print("ok")
