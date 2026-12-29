#!/usr/bin/env python3
"""client.py URL OUT.json GROUPS   (GROUPS is there for node.sh; not used)   One Spark, about 22 minutes, everything at temperature 0. In this order:

  recorded   the 36 recorded answers of ../2026-12-28-memory-for-experts/client.py (warm, straight, four)
  rising     ten prompts of 330 to 1,010 tokens, each longer than the one before, with the scores of their tokens (prompt_logprobs) and nothing between them:
             does the memory level off? The prompts of 330, 560 and 800 are those of `freed-1`
  41K-first  the prompt of 41,227 tokens as the first long one after the start
  full       a prompt of 1,046,941 tokens, the text of results/boot-2/full.json in ../2026-12-29-window-blocks-and-freed-memory
  scores     six of the ten once more, after the full context: the scores must be the same
  mid        the recorded prompts of 366 to 2,955 tokens, which left the least memory after the two above
  edge       two prompts of 3,020 and 4,050 tokens
  138K       a prompt of 138,000 tokens that contains the 41,227, then those again (41K-after)
  next turns ../2026-12-29-proven-for-candidate-91/next_turns.py first, if five minutes are left

With COUNT_FIRST in the environment, for ../2026-12-29-cache-back-when-low: the server counts the full text's tokens before the ten rising prompts, and after "mid" come 25 prompts of
40 to 1,000 tokens, each longer than the one before (short). Everything then waits longer for its place, and the next turns may find no time.

Notes for each request the lowest available memory while it runs, without and with the free pages on the CPUs' lists, and at its end; for each prompt above 4,096
tokens how long the expert slots lent to it stayed without memory. After each part it writes who holds the node's memory to memory-PART.txt beside OUT. Sends nothing more after LIMIT_S seconds or below STOP_GIB, so that the guard is not what ends
the boot. Runs on the serving node, in a folder with the docs/ whose text the recorded prompts take."""
import glob, hashlib, json, mmap, os, random, re, subprocess, sys, threading, time, urllib.request, uuid

URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
LIMIT_S, STOP_GIB = float(os.environ.get("LIMIT_S", 1400)), float(os.environ.get("STOP_GIB", 2.25))
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
SLOTS_BACK_GIB = 6.5  # with the lent slots' memory given back, about 3 to 4 GiB are available; without it about 10
# Where `freed-1` began its three prompts with scores: after 30,000 tokens, 18 rising lengths and ten of them once more.
RISING = [50, 130, 250, 420, 620, 850, 1100, 1350, 1620, 1900, 2180, 2460, 2740, 3020, 3300, 3580, 3860, 4095]
SCORES_AT = 30000 + sum(RISING) + sum(random.Random(5).sample(RISING, 10))
began = time.time()
get = lambda p: json.loads(urllib.request.urlopen(URL + p, timeout=60).read())
MODEL = get("/v1/models")["data"][0]["id"]
result = dict(started=time.strftime("%FT%TZ", time.gmtime()), groups=[], requests=[], stopped=None)
samples = []  # time, available, with the lists
curve = []  # the same with the anonymous memory of the API server, the engine and this client in MiB, whenever one has moved by 16 MiB


def post(path, body):
    return urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(dict(body, model=MODEL)).encode(), {"Content-Type": "application/json"}), timeout=1800)


def watch():
    while True:
        free = next(int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        lists = sum(int(n) for n in re.findall(r"cpu: \d+\s+count:\s+(\d+)", open("/proc/zoneinfo").read())) * mmap.PAGESIZE / 2**30
        samples.append((time.perf_counter(), free, free + lists))
        time.sleep(0.05)


def serving():
    """The process IDs of the API server, the engine and this client."""
    found = dict(client=os.getpid())
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try: line = open(p, "rb").read().replace(b"\0", b" ")
        except OSError: continue
        if b"EngineCore" in line: found["engine"] = int(p.split("/")[2])
        elif b"vllm serve" in line and b"python" in line.split()[0]: found["server"] = int(p.split("/")[2])
    return found


def follow():
    pids = serving()
    while True:
        now = {}
        for name, pid in pids.items():
            try: now[name] = next(int(l.split()[1]) // 1024 for l in open(f"/proc/{pid}/status") if l.startswith("RssAnon"))
            except (OSError, StopIteration): now[name] = 0
        now.update(available=round(samples[-1][1] * 1024), with_lists=round(samples[-1][2] * 1024))
        if not curve or any(abs(now[k] - curve[-1].get(k, 0)) >= 16 for k in now): curve.append(dict(at=round(time.time() - began, 2), **now))
        time.sleep(0.2)


def point(name):
    """The curve's values now, under a name."""
    time.sleep(0.5); result.setdefault("points", []).append(dict(curve[-1], name=name, at=round(time.time() - began, 2))); print(result["points"][-1], flush=True)


def ask(path, body):
    """One request, streamed."""
    body = dict(body, temperature=0, ignore_eos=True, stream=True, stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex)
    t0 = time.perf_counter(); first = last = None; text = ""; usage = {}
    with post(path, body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            e = json.loads(line[6:]); usage = e.get("usage") or usage
            for c in e.get("choices") or []:
                s = (c.get("delta") or {}).get("content") or c.get("text") or ""
                if s:
                    last = time.perf_counter(); first = first or last; text += s
    end = time.perf_counter(); first, last = first or end, last or end; out = usage.get("completion_tokens")
    return dict(t0=t0, first=first, last=last, prompt=usage.get("prompt_tokens"), out=out, first_s=round(first - t0, 3),
                tok_s=round((out - 1) / (last - first), 2) if last > first else None, sha=hashlib.sha256(text.encode()).hexdigest()[:12])


def chat(text, out):
    return ask("/v1/chat/completions", dict(messages=[dict(role="user", content=text)], max_tokens=out, chat_template_kwargs=dict(thinking=False, enable_thinking=False)))


def scores(tokens):
    t0 = time.perf_counter()
    r = json.loads(post("/v1/completions", dict(prompt=tokens, max_tokens=1, temperature=0, prompt_logprobs=1, cache_salt=uuid.uuid4().hex)).read())
    got, end = r["choices"][0].get("prompt_logprobs"), time.perf_counter()
    return dict(t0=t0, first=end, last=end, prompt=r["usage"]["prompt_tokens"], out=1, first_s=round(end - t0, 3), rows=len(got or []),
                sha=hashlib.sha256(json.dumps(got, sort_keys=True).encode()).hexdigest()[:12])


def note(group, r):
    """False if nothing more is to be sent."""
    time.sleep(0.8)
    t0, first, last = (r.pop(k) for k in ("t0", "first", "last"))
    during = [s for s in samples if s[0] >= t0]
    r = dict(group=group, at=round(time.time() - began, 1), **r, lowest_gib=round(min(s[1] for s in during), 2), lowest_with_lists_gib=round(min(s[2] for s in during), 2),
             end_gib=round(samples[-1][1], 2), end_with_lists_gib=round(samples[-1][2], 2))
    if r["prompt"] > 4096:
        back = next((s[0] for s in samples if s[0] > first and s[1] < SLOTS_BACK_GIB), None)
        r["slots_back_s"] = back and round(back - first, 2)  # after the first token; None: not when the request was over
        r["_first"] = first
    result["requests"].append(r); print({k: v for k, v in r.items() if k != "_first"}, flush=True)
    for q in result["requests"]:  # slots that came back only in a later request
        if q.get("_first") and q["slots_back_s"] is None:
            back = next((s[0] for s in samples if s[0] > q["_first"] and s[1] < SLOTS_BACK_GIB), None)
            if back: q["slots_back_s"] = round(back - q["_first"], 2); print(f"  the slots lent to {q['group']} had their memory back after {q['slots_back_s']} s", flush=True)
    save()
    if r["lowest_gib"] < STOP_GIB: result["stopped"] = f"{r['lowest_gib']} GiB left with {r['prompt']} tokens ({group})"
    elif time.time() - began > LIMIT_S: result["stopped"] = f"time limit in group {group}"
    return result["stopped"] is None


def holders(part):
    """Processes, CUDA and free blocks after a part, so that a loss of memory gets a name."""
    with open(os.path.join(os.path.dirname(OUT), f"memory-{part}.txt"), "w") as f:
        subprocess.run(["sudo", "-n", sys.executable, REPO + "/experiments/2026-12-28-memory-for-experts/breakdown.py"], stdout=f, stderr=subprocess.STDOUT, timeout=60)


def save():
    json.dump(dict(result, curve=curve, requests=[{k: v for k, v in r.items() if k != "_first"} for r in result["requests"]]), open(OUT, "w"), indent=1)


def tokens_of(text):
    return json.loads(post("/tokenize", dict(prompt=text, add_special_tokens=False)).read())


def full_text():
    """As in ../2026-12-28-shared-kv-blocks/client.py: nearly the full context. FULL_CHARS is the length that full_chars.py found, so that the server
    has not seen the text before the request; without it the server counts the tokens."""
    ask_ = "Say in a few sentences what this text is about.\n\n"
    source = "".join(open(p, errors="replace").read() for p in sorted(glob.glob(REPO + "/experiments/2026-1[01]*/README.md"))) * 3
    if os.environ.get("FULL_CHARS"): return ask_ + source[: int(os.environ["FULL_CHARS"])]
    text = source[:3_400_000]
    for _ in range(4):
        count = tokens_of(ask_ + text)["count"]
        if 1_046_700 <= count <= 1_047_000:
            break
        text = source[:int(len(text) * 1_046_900 / count)]
    return ask_ + text


def main():
    code = subprocess.run([sys.executable, REPO + "/experiments/2026-12-28-memory-for-experts/client.py", URL, OUT + ".recorded", "straight,four"]).returncode
    result["groups"] = json.load(open(OUT + ".recorded"))["groups"]; os.remove(OUT + ".recorded"); save()
    assert code == 0, "the recorded client failed"
    holders("recorded")
    threading.Thread(target=watch, daemon=True).start(); time.sleep(0.2)
    threading.Thread(target=follow, daemon=True).start(); time.sleep(0.3)
    docs = "\n".join(open(os.path.join(d, f), errors="replace").read() for d, _, fs in sorted(os.walk("docs")) for f in sorted(fs) if f.endswith(".md"))
    ids = []
    for at in range(0, min(len(docs), 1_600_000), 100_000):
        ids += tokens_of(docs[at : at + 100_000])["tokens"]
    parts, cursor = {}, SCORES_AT
    for n in (330, 560, 800, 400, 450, 500, 630, 700, 900, 1010, 3020, 4050):  # no two begin alike
        parts[n] = ids[cursor : cursor + n]; cursor += n
        assert len(parts[n]) == n, "not enough text"
    if os.environ.get("COUNT_FIRST"):
        full = full_text(); point("before the server counts the full text's tokens"); tokens_of(full); point("after")
    for n in (330, 400, 450, 500, 560, 630, 700, 800, 900, 1010):
        if not note("rising", scores(parts[n])): return
    holders("rising")
    source = "".join(open(p).read() for p in sorted(glob.glob("docs/*.md")))
    about = "Say in a few sentences what this text is about.\n\n"
    long = about + source[5000:][:120000]
    point("before 41K-first")
    if not note("41K-first", chat(long, 16)): return
    point("after 41K-first")
    holders("41K-first")
    full = full_text()
    if time.time() - began > LIMIT_S - 420: result["stopped"] = "no time for the full context"; return
    point("before the full context")
    if not note("full", chat(full, 64)): return
    point("after its answer"); holders("full")
    for n in (330, 560, 800, 450, 700, 1010):
        if not note("scores", scores(parts[n])): return
    holders("scores")
    text = "".join(open(f"docs/{name}.md").read() for name in ("methodology", "setup", "switchless-topology"))
    for i, size in enumerate((400, 800, 1200, 1800, 2600, 3500)):
        time.sleep(3.2)  # the recorded client waits four seconds before each
        r = chat(about + text[i * 14000:][: size * 4], 64)
        # As a group of the recorded client, so that same.py and speeds.py find it.
        result["groups"].append(dict(name="mid", ttft=r["first_s"], tps=r["tok_s"], requests=[dict(prompt=r["prompt"], out=r["out"], sha=r["sha"])]))
        if not note("mid", r): return
    holders("mid")
    if os.environ.get("COUNT_FIRST"):
        for n in range(40, 1001, 40):
            if not note("short", ask("/v1/completions", dict(prompt=ids[cursor : cursor + n], max_tokens=4))): return
            cursor += n
        holders("short")
    for n in (3020, 4050):
        if not note("edge", ask("/v1/completions", dict(prompt=parts[n], max_tokens=16))): return
    for group, prompt in (("138K", "Part 0. " + about + source[:480000]), ("41K-after", long)):
        if not note(group, chat(prompt, 16)): return
    holders("41K-after")
    if not os.environ.get("COUNT_FIRST"):
        point("before the server counts the full text's tokens"); tokens_of(full); point("after"); tokens_of(full); point("after once more")
    if time.time() - began > LIMIT_S - 300: print("no time for the next turns"); return
    turns = subprocess.run([sys.executable, REPO + "/experiments/2026-12-29-proven-for-candidate-91/next_turns.py", "first", URL, ".", OUT + ".saved"], capture_output=True, text=True, timeout=400)
    result["next_turns"] = (turns.stdout + turns.stderr[-2000:]).splitlines(); print(turns.stdout + turns.stderr[-2000:], "next turns: exit", turns.returncode, flush=True)


main(); save()  # node.sh writes memory-end.txt once this client has ended
print(result["stopped"] or "all sent")
print("ok" if result["stopped"] is None or "GiB left" in result["stopped"] or "time" in result["stopped"] else "failed")
