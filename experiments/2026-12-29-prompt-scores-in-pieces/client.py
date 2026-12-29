#!/usr/bin/env python3
"""What prompts with scores (prompt_logprobs) leave of the memory: client.py URL OUT.json GROUPS   (GROUPS is there for node.sh; not used)

In this order, all at temperature 0 and new to the engine: a warm-up; the prompt of 41,227 tokens that was slow in results/joined-1.json, as the first long
one ("41K-first"), then one of 138,000 tokens, the same 41,227 again ("41K-after") and another text of that length ("41K-other"); a prompt of 30,000 tokens,
18 rising lengths from 50 to 4,095 tokens, three prompts with scores (330, 560, 800 tokens), then 14 more of 100 to 789 tokens. The warm-up and
everything from the 30,000 to the three is the text of the boot `freed-1` in ../2026-12-29-memory-of-many-lengths, so answers and scores can be compared. After each answer it notes the
available memory (lowest of the next second), the pages on the CPUs' lists, SecPageTables and the free blocks of Linux's largest size. Stops sending new
requests after LIMIT_S seconds or below STOP_GIB, so that the guard is not what ends the boot. Runs on the serving node, from a folder with docs/.
"""
import glob, hashlib, json, os, random, sys, time, urllib.request, uuid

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


def chat(text, **template):
    body = dict(messages=[dict(role="user", content=text)], add_generation_prompt=True)
    if template: body["chat_template_kwargs"] = template
    return json.loads(post("/tokenize", body).read())["tokens"]


rising = [50, 130, 250, 420, 620, 850, 1100, 1350, 1620, 1900, 2180, 2460, 2740, 3020, 3300, 3580, 3860, 4095]
mixed = random.Random(5).sample(rising, 10)


def main():
    for q in ("Summarise the plot of Hamlet.", "Write a C++ matrix class with operator overloading."):
        if not note("warm", [ask(chat(q), 128)]): return
    source = "".join(open(p).read() for p in sorted(glob.glob("docs/*.md")))
    about = "Say in a few sentences what this text is about.\n\n"
    long = about + source[5000:][:120000]
    # The 138,000 tokens contain the 41,227; the other text is from a folder that they do not contain.
    for group, prompt in (("41K-first", long), ("138K", "Part 0. " + about + source[:480000]), ("41K-after", long), ("41K-other", about + text[-125000:][:120000])):
        if not note(group, [ask(chat(prompt, thinking=False, enable_thinking=False), 16)]): return
    if not note("30K", [ask(take(30000), 128)]): return
    for n in rising:
        if not note("rising", [ask(take(n), 4)]): return
    take(sum(mixed))  # freed-1 sent these here; not needed again
    for n in (330, 560, 800):
        if not note("scores", [scores(take(n))]): return
    for n in range(100, 800, 53):
        if not note("scores-rising", [scores(take(n))]): return


main()
result["after"] = state()
json.dump(result, open(OUT, "w"), indent=1)
print(result["stopped"] or "all sent")
print("ok" if result["stopped"] is None or "GiB left" in result["stopped"] or "time limit" in result["stopped"] else "failed")
