#!/usr/bin/env python3
"""usage: ways.py URL OUT.json SECONDS CONTAINER [SSH_TARGET:CONTAINER ...]

One engine with ways.patch, which reads the way of each step from /tmp/host-gap in the container of every node:
  today   the host reads the routes, then launches the experts and behind them the shared expert
  shared  the shared expert starts before the host has the routes
  early   the first half of the experts in memory as well
A run is four prompts one after another and then the same four at once, 300 tokens each at temperature 0. The three ways take turns, each place in the order twice
in six rounds, after one run that warms up and is not counted. A run starts only if it fits into SECONDS. Every answer has to be the same in every run."""
import hashlib, json, statistics, subprocess, sys, threading, time, urllib.request, uuid

URL, OUT, SECONDS, NODES = sys.argv[1].rstrip("/"), sys.argv[2], float(sys.argv[3]), sys.argv[4:]
BEGAN, WAYS = time.time(), ("today", "shared", "early")
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=30))["data"][0]["id"]
PROMPTS = {"tides": "Explain how tides form and why some coasts have two high tides a day while others have one.",
           "railways": "Write an essay on how railways changed the economy of nineteenth-century Europe.",
           "cache": "Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests.",
           "csv": "Write a Rust function that parses a CSV line with quoted fields, and unit tests for the edge cases."}


def set_way(way):
    for node in NODES:
        host, _, container = node.rpartition(":")
        command = ["docker", "exec", "-u", "0", container, "sh", "-c", f"echo {way} > /tmp/host-gap"]
        subprocess.run(["ssh", host, " ".join(command[:-1]) + f" '{command[-1]}'"] if host else command, check=True, timeout=30)


def ask(text, answer):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=300, temperature=0, ignore_eos=True, stream=True,
                stream_options=dict(include_usage=True), chat_template_kwargs=dict(thinking=False, enable_thinking=False), cache_salt=uuid.uuid4().hex)
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    words, usage, first = "", {}, None
    with urllib.request.urlopen(request, timeout=300) as reply:
        for line in reply:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                if part := (choice.get("delta") or {}).get("content"):
                    last = time.perf_counter(); first = first or last; words += part
    answer.update(tokens=usage["completion_tokens"], first=first, last=last, seconds=last - first, sha=hashlib.sha256(words.encode()).hexdigest()[:12])


def run(way):
    set_way(way)
    one = {}
    for name, text in PROMPTS.items():
        ask(text, one.setdefault(name, {}))
    four = {name: {} for name in PROMPTS}
    threads = [threading.Thread(target=ask, args=(PROMPTS[name], four[name])) for name in PROMPTS]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    tokens = lambda got: sum(a["tokens"] - 1 for a in got.values())
    return dict(way=way, at=time.strftime("%T", time.gmtime()), one=one, four=four, one_rate=tokens(one) / sum(a["seconds"] for a in one.values()),
                four_rate=tokens(four) / (max(a["last"] for a in four.values()) - min(a["first"] for a in four.values())))


runs, longest = [], 0
orders = ("today shared early", "early shared today", "shared early today", "today early shared", "early today shared", "shared today early")
for n, way in enumerate(["early", *" ".join(orders).split()]):
    if time.time() - BEGAN + longest + 5 > SECONDS:
        print("no time for another run"); break
    start = time.time(); got = run(way); longest = max(longest, time.time() - start)
    got["warm_up"] = n == 0; runs.append(got); json.dump(runs, open(OUT, "w"), indent=1)
    print(f"{got['at']} {way:7}{' (warm-up)' if n == 0 else ''} one {got['one_rate']:.2f} tok/s, four {got['four_rate']:.2f} tok/s", flush=True)
set_way("early")
counted = [r for r in runs if not r["warm_up"]]
for key, title in (("one_rate", "one request"), ("four_rate", "four requests")):
    rates = {way: [r[key] for r in counted if r["way"] == way] for way in WAYS}
    if not all(rates.values()):
        continue
    today = statistics.mean(rates["today"])
    for way in WAYS:
        mean, runs_of = statistics.mean(rates[way]), rates[way]
        print(f"{title}, {way:7} {mean:7.2f} tok/s, {100 * (mean / today - 1):+.2f}% against today, {len(runs_of)} runs from {min(runs_of):.2f} to {max(runs_of):.2f}")
answers = {(group, name): {r[group][name]["sha"] for r in runs} for group in ("one", "four") for name in PROMPTS}
different = [key for key, shas in answers.items() if len(shas) > 1] + [name for name in PROMPTS if answers["one", name] != answers["four", name]]
print("answers:", "all the same" if not different else f"DIFFERENT for {different}")
sys.exit(1 if different else 0)
