"""usage: client.py URL PROMPTS.json OUT.json all|short|one|parts|eight   One client for every build; it runs on the engine's node and sends each the same bytes.
Every time is taken here: the first token is the first piece of text that arrives, decode counts from there. The engine's own counters are only noted.
temperature 0, thinking off, one cache name per conversation, so nothing is reused between prompts.
Special tokens are asked for in the text, so a start or end token inside an answer can be counted.
Three seconds without a request before each group: the engine reads experts ahead in a pause of one second."""
import hashlib, json, os, re, subprocess, sys, threading, time, urllib.error, urllib.request, uuid
URL, OUT, MODE = sys.argv[1].rstrip("/"), sys.argv[3], sys.argv[4]
P = json.load(open(sys.argv[2])); RUN = uuid.uuid4().hex; PAUSE = float(os.environ.get("CLIENT_PAUSE", 3))
get = lambda p: urllib.request.urlopen(URL + p, timeout=30).read().decode()
MODEL = json.loads(get("/v1/models"))["data"][0]["id"]
samples = []


def watch():
    while True:
        disk = next(int(l.split()[5]) * 512 for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")
        free = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2**20
        samples.append((time.perf_counter(), disk, free)); time.sleep(0.1)


def read_by(t):
    return next((b for s, b, _ in reversed(samples) if s <= t), samples[0][1])


def counters():
    c = {}
    try:
        for line in get("/metrics").splitlines():
            m = re.match(r"([\w:]+)(?:\{[^}]*\})? ([\d.eE+-]+)$", line)
            at = re.match(r'([\w:]+_per_pos_total)\{[^}]*position="(\d+)"[^}]*\} ([\d.eE+-]+)$', line)
            if at:
                c[f"{at[1]}[{at[2]}]"] = float(at[3])
            if m and re.search(r"spec_|steps_total|accepted|draft|emitted|iteration_tokens_total_count", m[1]) and not re.search("bucket|avg|created", m[1]):
                c[m[1]] = c.get(m[1], 0) + float(m[2])
    except OSError as e:
        c["error"] = 0; print("no metrics:", e)
    return c


def ask(messages, tokens, salt, whole):
    """whole: go on to exactly ``tokens`` tokens; otherwise the answer ends where the model ends it."""
    body = dict(model=MODEL, messages=messages, max_tokens=tokens, temperature=0, ignore_eos=whole, stream=True, stream_options=dict(include_usage=True),
                cache_salt=salt, skip_special_tokens=False, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = dict(t0=time.perf_counter(), first=None, last=None, prompt=None, out=0, cached=None, finish=None, start="", text="", pause=0.0, pieces=0, error=None)
    try:
        with urllib.request.urlopen(req, timeout=900) as answer:
            for raw in answer:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                e = json.loads(line[6:]); u = e.get("usage") or {}
                if e.get("error"):
                    r["error"] = str(e["error"])[:500]
                if u:
                    r.update(prompt=u.get("prompt_tokens"), out=u.get("completion_tokens"), cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"))
                for c in e.get("choices") or []:
                    s = (c.get("delta") or {}).get("content") or ""
                    r["finish"] = c.get("finish_reason") or r["finish"]
                    if s:
                        now = time.perf_counter()
                        if r["first"] is None:
                            r.update(first=now, start=s)
                        else:
                            r["pause"] = max(r["pause"], now - r["last"])
                        r["last"] = now; r["text"] += s; r["pieces"] += 1
    except urllib.error.HTTPError as e:
        r["error"] = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}"
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {e}"
    r["sha"] = hashlib.sha256(r["text"].encode()).hexdigest()[:12]
    return r


def smi():
    q = "temperature.gpu,clocks.sm,clocks.max.sm,power.draw"
    return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()


res = dict(url=URL, pause_before_a_group=PAUSE, model=MODEL, started=time.strftime("%FT%TZ", time.gmtime()), prompts_sha=hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest(), groups=[])


def group(name, conversations, tokens, whole=True, salt=None, **notes):
    time.sleep(PAUSE); c0 = counters(); wall = time.time(); got = [None] * len(conversations)

    def one(i):
        got[i] = ask(conversations[i], tokens, salt or f"{RUN}-{len(res['groups'])}-{i}", whole)
    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(conversations))]
    [t.start() for t in threads]; threads[0].join(2.0); gpu = smi(); [t.join() for t in threads]
    time.sleep(0.25); c1 = counters(); fine = [g for g in got if g["first"]]
    g = dict(name=name, wall=wall, ended=time.time(), tokens=tokens, whole=whole, gpu=gpu, counters={k: v - c0.get(k, 0) for k, v in c1.items() if v != c0.get(k, 0)}, requests=got, **notes)
    if fine:
        t0, early, late, last = min(r["t0"] for r in fine), min(r["first"] for r in fine), max(r["first"] for r in fine), max(r["last"] for r in fine)
        g.update(gb_first=(read_by(late) - read_by(t0)) / 1e9, gb_decode=(read_by(last) - read_by(early)) / 1e9, free_gib=min(m for s, _, m in samples if s >= t0),
                 tps=sum(r["out"] - 1 for r in fine) / max(last - early, 1e-9))
        print(f"{time.strftime('%T', time.gmtime())} {name:12} tok/s {g['tps']:6.2f}  first {late - t0:6.2f} s  prompt {[r['prompt'] for r in fine]} out {[r['out'] for r in fine]} cached {[r['cached'] for r in fine]} "
              f"GB {g['gb_first']:.0f}+{g['gb_decode']:.0f}  free {g['free_gib']:.2f}  gpu {gpu}", flush=True)
    for r in got:
        if r["error"]:
            print("   ERROR", name, r["error"], flush=True)
    res["groups"].append(g); json.dump(res, open(OUT + ".part", "w"), indent=1); os.replace(OUT + ".part", OUT)
    return got


user = lambda text: [dict(role="user", content=text)]
threading.Thread(target=watch, daemon=True).start(); time.sleep(0.3)
if MODE == "eight":  # for evictions.sh, after the counted requests
    group("eight-code", [user(p) for p in P["eight_code"]], 256); group("eight-prose", [user(p) for p in P["eight_prose"]], 256)
    res["ended"] = time.strftime("%FT%TZ", time.gmtime()); json.dump(res, open(OUT, "w"), indent=1); print("ok"); sys.exit()
for p in P["warm"]:
    group("warm", [user(p)], 256)
if MODE == "parts":  # which change does it: few groups, the same history in every build
    for n in (0, 1):
        group("one-prose", [user(P["one_prose"][n])], 256); group("one-code", [user(P["one_code"][n])], 256)
    group("eight-prose", [user(p) for p in P["eight_prose"]], 256); group("eight-code", [user(p) for p in P["eight_code"]], 256)
    for w in P["rewrite"]:
        if w["name"].startswith("copy"): group(w["name"], [user(w["text"])], 1600, whole=False)
    res["ended"] = time.strftime("%FT%TZ", time.gmtime()); json.dump(res, open(OUT, "w"), indent=1); print("ok"); sys.exit()
if MODE != "short":
    for prose, code in zip(P["one_prose"], P["one_code"]):
        group("one-prose", [user(prose)], 256); group("one-code", [user(code)], 256)
    for prose, code in zip(P["four_prose"], P["four_code"]):
        group("four-prose", [user(p) for p in prose], 256); group("four-code", [user(p) for p in code], 256)
if MODE == "all":
    group("eight-prose", [user(p) for p in P["eight_prose"]], 256); group("eight-code", [user(p) for p in P["eight_code"]], 256)
for l in P["long"] if MODE != "one" else []:
    if MODE == "all" or l is P["long"][-1] or l["size"] == 8000:
        group(f"long-{l['size'] // 1000}k", [user(l["prompt"])], 128)
for n, turns in enumerate(P["chats"][:dict(all=3, short=1, one=0)[MODE]]):
    history, salt = [], f"{RUN}-chat-{n}"
    for i, text in enumerate(turns):
        history += user(text)
        r = group(f"chat{'AB C'.replace(' ', '')[n]}-{i + 1}", [history], 320, whole=False, salt=salt)[0]
        history += [dict(role="assistant", content=r["text"].removesuffix("<｜end▁of▁sentence｜>"))]
for w in P["rewrite"][:dict(all=4, short=1, one=0)[MODE]]:
    group(w["name"], [user(w["text"])], 1600, whole=False)
res["ended"] = time.strftime("%FT%TZ", time.gmtime()); json.dump(res, open(OUT, "w"), indent=1)
print("ok")
