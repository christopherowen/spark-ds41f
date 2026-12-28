"""usage: capture_client.py URL LABEL_FILE

Requests whose output-head inputs capture/sitecustomize.py saves: prose, code and other languages, one and four at a
time, at temperature 0 and sampled. The label file names what runs; nothing is saved while it is empty."""
import json, sys, threading, time, urllib.request

URL, LABEL = sys.argv[1].rstrip("/"), sys.argv[2]
PROSE = ["Explain how tides form and why some coasts have two high tides a day while others have one.",
         "Write a short story about a lighthouse keeper who finds a message in a bottle.",
         "Describe how the printing press changed religion and politics in early modern Europe.",
         "Explain how central banks use interest rates to slow inflation, and what can go wrong."]
CODE = ["Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests.",
        "Write a Go HTTP middleware that rate-limits requests per client IP with a token bucket, with comments.",
        "Write a Rust function that parses a CSV line with quoted fields, and unit tests for the edge cases.",
        "Write a SQL schema and queries for a library that lends books, with overdue notices."]
OTHER = ["请用中文解释潮汐是如何形成的,以及为什么有些海岸一天有两次高潮。",
         "Erkläre auf Deutsch, wie Impfstoffe das Immunsystem trainieren.",
         "日本語で、印刷機が近代ヨーロッパに与えた影響を説明してください。",
         "Explique em português como as ferrovias mudaram a economia do século XIX."]
MODEL = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=30).read())["data"][0]["id"]


def ask(text, tokens, **more):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=tokens, ignore_eos=True, temperature=0)
    body.update(more)
    think = body.pop("think", False)
    body["chat_template_kwargs"] = dict(thinking=think, enable_thinking=think)
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(request, timeout=900).read())["usage"]["completion_tokens"]


def label(name):
    with open(LABEL, "w") as f:
        f.write(name)


def group(name, texts, tokens, **more):
    label(name)
    t0, got = time.time(), [0] * len(texts)

    def one(i):
        got[i] = ask(texts[i], tokens, **more)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(texts))]
    [t.start() for t in threads]; [t.join() for t in threads]
    label("")
    print(name, sum(got), "tokens", round(time.time() - t0, 1), "s", flush=True)


label("")
for text in ("Summarise the plot of Hamlet.", "Write a Python script that renames photos by date."):
    ask(text, 128)
for kind, texts in (("prose", PROSE), ("code", CODE), ("other", OTHER)):
    for i, text in enumerate(texts[:2]):
        group(f"{kind}/1/greedy/{i}", [text], 256)
        group(f"{kind}/1/sampled/{i}", [text], 192, temperature=1.0, seed=100 + i)
    group(f"{kind}/1/greedy/think", [texts[2]], 192, think=True)
    group(f"{kind}/4/greedy", texts, 192)
    group(f"{kind}/4/sampled", texts, 160, temperature=0.7, top_p=1.0, seed=7)
print("ok")
