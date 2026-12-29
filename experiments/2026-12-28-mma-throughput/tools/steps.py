"""usage: steps.py URL OUT.json GROUPS   (comma-separated of short, p6k, p33k, c4, c8)

Greedy requests that make the engine take its usual steps: one answer (short), a prompt of about 6K and one of about 33K
tokens, and four or eight answers at once. Prints a hash of every answer."""
import glob, hashlib, json, sys, threading, time, urllib.request, uuid

URL, OUT, GROUPS = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3].split(",")
TOKENS = 96
ASK = ["Explain how tides form and why some coasts have two high tides a day.", "Write a Python LRU cache with type hints and tests.",
       "Describe the fall of Constantinople in 1453.", "Write a Rust function that parses a CSV line with quoted fields.",
       "Explain how vaccines train the immune system.", "Write a Go middleware that rate-limits requests per client.",
       "Explain why the sky is blue and sunsets are red.", "Write a SQL schema for a library that lends books."]
TEXT = "".join(open(p, errors="replace").read() for p in sorted(glob.glob("experiments/2026-1[01]*/README.md")))
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]


def ask(text, into, i):
    body = {"model": MODEL, "temperature": 0, "max_tokens": TOKENS, "ignore_eos": True, "cache_salt": uuid.uuid4().hex,
            "messages": [{"role": "user", "content": text}]}
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        answer = json.loads(urllib.request.urlopen(request, timeout=3600).read())
    except OSError as error:
        into[i] = {"error": str(error)}
        return
    message = answer["choices"][0]["message"]
    words = (message.get("reasoning") or message.get("reasoning_content") or "") + (message.get("content") or "")
    into[i] = {"seconds": round(time.time() - t0, 2), "prompt": answer["usage"]["prompt_tokens"], "tokens": answer["usage"]["completion_tokens"],
               "sha256": hashlib.sha256(words.encode()).hexdigest()[:16]}


results = {}
for group in GROUPS:
    texts = {"short": ASK[:1], "p6k": ["Say in one sentence what this is about.\n" + TEXT[:22000]],
             "p33k": ["Say in one sentence what this is about.\n" + TEXT[30000:150000]], "c4": ASK[:4], "c8": ASK}[group]
    into = [None] * len(texts)
    threads = [threading.Thread(target=ask, args=(text, into, i)) for i, text in enumerate(texts)]
    [t.start() for t in threads]; [t.join() for t in threads]
    results[group] = into
    print(group, json.dumps(into), flush=True)
    json.dump(results, open(OUT, "w"), indent=1)
    if any("error" in row for row in into):
        sys.exit("a request failed: is the engine alive?")
