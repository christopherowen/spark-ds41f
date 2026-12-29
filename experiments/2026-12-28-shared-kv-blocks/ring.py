"""usage: ring.py URL OUT.json   Does a full context fit, and is every conversation's next turn found? For any engine of DeepSeek V4.1 Flash.

Five conversations (two short questions, texts of about 3,000, 6,000 and 20,000 tokens) are opened twice, under two cache salts,
with the same answer. Their next turn runs for one salt right away: from memory. Then a prompt of 1,047,000 tokens takes the pool,
with a short question beside it, and has its own next turn. Then the next turns of the other salt run: from the drives if the
pool is as small as in ring-four.json, else still from memory. At the end the same next turns once more without a cache.

Prints one line for each check and `ok` if all hold: every request answered, no request preempted, the full prompt's next turn
and all others continued from their end (at most 16 tokens before it), and the late next turns give the early ones' answers.
How many answers without a cache are the same is told, not judged. Temperature 0, one request at a time but for the one beside.
Runs on the head node in the checkout (its texts are old READMEs)."""
import glob, hashlib, json, re, sys, threading, time, urllib.request, uuid

URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
ASK = "Say in a few sentences what this text is about.\n\n"
TEXT = "".join(open(p, errors="replace").read() for p in sorted(glob.glob("experiments/2026-1[01]*/README.md")))
OPEN = ["Explain how central banks use interest rates to slow inflation, and what can go wrong.",
        "Write a C function that parses an IPv4 address without library calls, with tests.",
        *(ASK + TEXT[2_000_000 + i * 100_000:][:n] for i, n in enumerate((10_000, 21_000, 70_000)))]
NEXT = "Write that up as three short points for a colleague."
FULL_TOKENS, SLACK = 1_047_000, 16


def get(path):
    return urllib.request.urlopen(URL + path, timeout=60).read().decode()


def post(path, body, timeout=1200):
    return urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout)


MODEL = json.loads(get("/v1/models"))["data"][0]["id"]


def metric(name):
    return sum(float(m[1]) for m in re.finditer(rf"^{name}(?:\{{[^}}]*\}})? ([\d.eE+-]+)$", get("/metrics"), re.M))


def disk_mb():
    """What this node's drive has read so far."""
    return next(int(l.split()[5]) * 512 / 1e6 for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")


def ask(name, messages, n, salt=None):
    body = dict(model=MODEL, messages=messages, max_tokens=n, temperature=0, ignore_eos=True, stream=True, cache_salt=salt or uuid.uuid4().hex,
                stream_options={"include_usage": True}, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    t0, d0 = time.perf_counter(), disk_mb(); first = last = None; usage = {}; text = ""
    with post("/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:]); usage = event.get("usage") or usage
            for c in event.get("choices") or []:
                if s := (c.get("delta") or {}).get("content") or "":
                    last = time.perf_counter(); first = first or last; text += s
    row = dict(name=name, prompt=usage.get("prompt_tokens"), cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
               out=usage.get("completion_tokens"), first=round((first or t0) - t0, 3), whole=round((last or t0) - t0, 3),
               read_mb=round(disk_mb() - d0, 1), sha=hashlib.sha256(text.encode()).hexdigest()[:12])
    rows.append(row); print(row, flush=True)
    return text, row


def user(text): return dict(role="user", content=text)
def said(text): return dict(role="assistant", content=text)


def full_text():
    text = (TEXT * 3)[:3_400_000]
    for _ in range(4):
        with post("/tokenize", dict(model=MODEL, prompt=ASK + text, add_special_tokens=False)) as r:
            count = json.loads(r.read())["count"]
        if FULL_TOKENS - 300 <= count <= FULL_TOKENS:
            break
        text = (TEXT * 3)[:int(len(text) * (FULL_TOKENS - 100) / count)]
    return ASK + text


checks, rows, peak, began = [], [], [0.0], time.time()


def check(ok, text):
    checks.append((bool(ok), text)); print("RIGHT" if ok else "WRONG", text, flush=True)


def watch():
    while True:
        try:
            peak[0] = max(peak[0], metric("vllm:kv_cache_usage_perc"))
        except Exception:
            pass
        time.sleep(0.5)


preempted = metric("vllm:num_preemptions_total")
threading.Thread(target=watch, daemon=True).start()
early, late, turns, ends = uuid.uuid4().hex, uuid.uuid4().hex, [], []
for text in OPEN:
    answer, row = ask("open", [user(text)], 48, early)
    again, _ = ask("open", [user(text)], 48, late)
    check(answer == again, f"the same answer twice, {row['prompt']} tokens")
    turns.append([user(text), said(again), user(NEXT)]); ends.append(row["prompt"] + 48)
now = [ask("next-early", turn, 96, early) for turn in turns]

salt, text, beside = uuid.uuid4().hex, full_text(), []
short = threading.Thread(target=lambda: (time.sleep(8), beside.append(ask("beside", [user(OPEN[0])], 48))))
short.start()
answer, full = ask("full", [user(text)], 48, salt)
short.join()
_, after = ask("full-next", [user(text), said(answer), user(NEXT)], 48, salt)
then = [ask("next-late", turn, 96, late) for turn in turns]
fresh = [ask("next-fresh", turn, 96) for turn in turns]

check(full["out"] == 48 and full["prompt"] >= FULL_TOKENS - 300, f"a prompt of {full['prompt']} tokens is answered, first token after {full['first']} s")
check(beside and beside[0][1]["out"] == 48, f"and a short question beside it, first token after {beside[0][1]['first'] if beside else '-'} s")
check(after["cached"] >= full["prompt"] + 48 - SLACK, f"its next turn goes on from {after['cached']} tokens, first token after {after['first']} s")
check((count := metric("vllm:num_preemptions_total") - preempted) == 0, f"{count:.0f} requests preempted, at most {peak[0] * 100:.1f}% of the pool in use")
for name, got in (("right away", now), ("after the long prompt", then)):
    check(all(r["cached"] >= end - SLACK for (_, r), end in zip(got, ends)),
          f"next turns {name} go on from {[r['cached'] for _, r in got]} of {ends} tokens, first token after "
          f"{[r['first'] for _, r in got]} s, {[r['read_mb'] for _, r in got]} MB read from the head's drive")
check([t for t, _ in now] == [t for t, _ in then], f"{sum(a[0] == b[0] for a, b in zip(now, then))} of {len(now)} next turns have the same answer right away and after the long prompt")
print(f"told: {sum(a[0] == b[0] for a, b in zip(now, fresh))} of {len(now)} have it without a cache too, first token after {[r['first'] for _, r in fresh]} s")
json.dump(dict(seconds=round(time.time() - began), checks=checks, rows=rows), open(OUT, "w"), indent=1)
print(f"{time.time() - began:.0f} s")
print("ok" if all(ok for ok, _ in checks) else "NOT RIGHT")
