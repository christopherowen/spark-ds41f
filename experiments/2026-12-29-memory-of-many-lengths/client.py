#!/usr/bin/env python3
"""Prompts of many lengths and the memory they leave: client.py URL OUT.json GROUPS

GROUPS "freed" first sends the prompts that leave the least memory of 2026-12-28-memory-for-experts/client.py (freed.json beside OUT.json); "lengths" does not.
In this order, all at temperature 0 and new to the engine: a warm-up, one stream (prose, code), four streams, a prompt of 30,000 tokens; then
rising lengths from 50 to 4,095 tokens, the same lengths in mixed order, and rising lengths with prompt_logprobs. After each answer it notes the available
memory (lowest of the next second), the pages on the CPUs' lists, SecPageTables and the free blocks of Linux's largest size. Stops sending new
requests after LIMIT_S seconds or below STOP_GIB, so that the guard is not what ends the boot. Runs on the serving node, from a folder with docs/.
"""
import hashlib, json, os, random, subprocess, sys, threading, time, urllib.request, uuid

URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
LIMIT_S, STOP_GIB = float(os.environ.get("LIMIT_S", 540)), float(os.environ.get("STOP_GIB", 2.25))
began = time.time()
get = lambda p: json.loads(urllib.request.urlopen(URL + p, timeout=30).read())
MODEL = get("/v1/models")["data"][0]["id"]
PAGE = os.sysconf("SC_PAGE_SIZE")


def post(path, body, stream=False):
    req = urllib.request.Request(URL + path, json.dumps(dict(body, model=MODEL)).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


def meminfo(name):
    return next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith(name + ":"))


def state():
    lists = sum(int(l.split()[1]) for l in open("/proc/zoneinfo") if l.strip().startswith("count:"))
    return dict(available_gib=round(meminfo("MemAvailable") / 2**20, 3), lists_gib=round(lists * PAGE / 2**30, 3), sec_page_tables_kib=meminfo("SecPageTables"),
                largest_free=[int(l.split()[-1]) for l in open("/proc/buddyinfo") if "Normal" in l][0])


def ask(tokens, out, **more):
    """One prompt given as token IDs, streamed."""
    t0 = time.perf_counter(); first = last = None; text = ""; events = 0; usage = {}
    body = dict(prompt=tokens, max_tokens=out, temperature=0, ignore_eos=True, stream=True, stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex, **more)
    with post("/v1/completions", body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            e = json.loads(line[6:]); usage = e.get("usage") or usage
            for c in e.get("choices") or []:
                if c.get("text"):
                    last = time.perf_counter(); first = first or last; text += c["text"]
    first, last = first or time.perf_counter(), last or time.perf_counter()
    n = usage.get("completion_tokens", out)
    return dict(prompt=usage.get("prompt_tokens"), out=n, first_s=round(first - t0, 3), tok_s=round((n - 1) / (last - first), 2) if last > first else None,
                sha=hashlib.sha256(text.encode()).hexdigest()[:12])


def scores(tokens):
    t0 = time.perf_counter()
    r = json.loads(post("/v1/completions", dict(prompt=tokens, max_tokens=1, temperature=0, prompt_logprobs=1, cache_salt=uuid.uuid4().hex)).read())
    got = r["choices"][0].get("prompt_logprobs")
    return dict(prompt=r["usage"]["prompt_tokens"], whole_s=round(time.perf_counter() - t0, 3), sha=hashlib.sha256(json.dumps(got, sort_keys=True).encode()).hexdigest()[:12], rows=len(got or []))


text = "\n".join(open(os.path.join(d, f), errors="replace").read() for d, _, fs in sorted(os.walk("docs")) for f in sorted(fs) if f.endswith(".md"))
ids = []
for at in range(0, min(len(text), 1_600_000), 100_000):
    ids += json.loads(post("/tokenize", dict(prompt=text[at : at + 100_000], add_special_tokens=False)).read())["tokens"]
cursor = 0


def take(n):
    """The next n tokens of the documents: no two prompts share a beginning."""
    global cursor
    part = ids[cursor : cursor + n]; cursor += n
    assert len(part) == n, "not enough text"
    return part


result = dict(started=time.strftime("%FT%TZ", time.gmtime()), before=state(), requests=[], stopped=None)


def note(group, answers):
    low = state()
    for _ in range(4):
        time.sleep(0.2)
        s = state(); low = s if s["available_gib"] < low["available_gib"] else low
    for a in answers:
        result["requests"].append(dict(group=group, at=round(time.time() - began, 1), **a, **low))
        print(group, a, low, flush=True)
    json.dump(result, open(OUT, "w"), indent=1)
    if low["available_gib"] < STOP_GIB:
        result["stopped"] = f"{low['available_gib']} GiB left after {answers[-1]['prompt']} tokens ({group})"
    elif time.time() - began > LIMIT_S:
        result["stopped"] = f"time limit in group {group}"
    return result["stopped"] is None


def together(prompts, out):
    got = [None] * len(prompts)
    threads = [threading.Thread(target=lambda i=i: got.__setitem__(i, ask(prompts[i], out))) for i in range(len(prompts))]
    [t.start() for t in threads]; [t.join() for t in threads]
    return got


def chat(text):
    return json.loads(post("/tokenize", dict(messages=[dict(role="user", content=text)], add_generation_prompt=True)).read())["tokens"]


PROSE = ["Explain how tides form and why some coasts have two high tides a day while others have one.", "Write a short story about a lighthouse keeper who finds a message in a bottle."]
CODE = ["Write a complete Python implementation of an LRU cache using only the standard library, with type hints and tests.",
        "Write a Rust function that parses a CSV line with quoted fields, and unit tests for the edge cases."]
rising = [50, 130, 250, 420, 620, 850, 1100, 1350, 1620, 1900, 2180, 2460, 2740, 3020, 3300, 3580, 3860, 4095]
mixed = random.Random(5).sample(rising, 10)


def main():
    if "freed" in sys.argv[3]:
        tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../2026-12-28-memory-for-experts/client.py")
        subprocess.run([sys.executable, tool, URL, os.path.join(os.path.dirname(OUT), "freed.json"), "warm,longer,edge"], check=True)
    for q in ("Summarise the plot of Hamlet.", "Write a C++ matrix class with operator overloading."):
        if not note("warm", [ask(chat(q), 128)]): return
    for a, b in zip(PROSE, CODE) if "short" not in sys.argv[3] else ():
        if not note("one-prose", [ask(chat(a), 256)]) or not note("one-code", [ask(chat(b), 256)]): return
    if "short" not in sys.argv[3] and not note("four", together([chat(q) for q in PROSE + CODE], 192)): return
    if not note("30K", [ask(take(30000), 128)]): return
    for group, lengths in (("rising", rising), ("mixed", mixed if "short" not in sys.argv[3] else [])):
        for n in lengths:
            if not note(group, [ask(take(n), 4)]): return
    for n in (330, 560, 800):
        if not note("scores", [scores(take(n))]): return


main()
result["after"] = state()
json.dump(result, open(OUT, "w"), indent=1)
print(result["stopped"] or "all sent")
print("ok" if result["stopped"] is None or "GiB left" in result["stopped"] or "time limit" in result["stopped"] else "failed")
