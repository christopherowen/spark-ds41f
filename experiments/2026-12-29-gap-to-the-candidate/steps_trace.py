"""usage: steps_trace.py URL PROMPTS.json FOLDER KV   Two requests with a trace over the same steps in every build: copying code (pieces 14 to 34) and one prose request (40 to 80). One piece of the answer = one step.
Writes FOLDER/steps.json: when each piece came, the drive's bytes at that moment, the answer's hash. KV is the engine's folder in which steps_inside.py waits. It gives up below 2.5 GiB of free memory."""
import hashlib, json, os, sys, threading, time, urllib.request, uuid
URL, P, OUT, KV = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3], sys.argv[4]
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=60))["data"][0]["id"]
disk = lambda: next(int(l.split()[5]) * 512 for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")
free = lambda: next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2**20
touch = lambda name: open(f"{KV}/steps-{name}", "w").close()


def ask(text, tokens, at=lambda n: None):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=tokens, temperature=0, stream=True, cache_salt=uuid.uuid4().hex, skip_special_tokens=False, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    pieces, answer = [], ""
    for raw in urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300):
        line = raw.decode("utf-8", "replace").strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            s = "".join((c.get("delta") or {}).get("content") or "" for c in json.loads(line[6:]).get("choices") or [])
            if s: pieces.append((time.time(), disk())); answer += s; at(len(pieces))
    return pieces, hashlib.sha256(answer.encode()).hexdigest()[:12]


def wait(name, seconds):
    end = time.time() + seconds
    while time.time() < end and not os.path.exists(f"{KV}/steps-{name}"): time.sleep(0.1)
    return open(f"{KV}/steps-{name}").read().strip() if os.path.exists(f"{KV}/steps-{name}") else "nothing came"


ask("Say hello.", 4); print("profiler:", wait("ready", 60)[-300:], flush=True); res = {}
copy = next(w["text"] for w in P["rewrite"] if w["name"] == "copy-code")
for name, text, tokens, ahead, a, b in (("copy", copy, 1600, 8, 14, 34), ("prose", P["one_prose"][0], 256, 25, 40, 80)):
    ask("Say hello.", 4); time.sleep(3)
    if free() < 2.8: print(f"{name}: only {free():.2f} GiB free, no trace"); continue
    low = [free()]; stop = False
    def watch():
        while not stop:
            low[0] = min(low[0], free())
            if low[0] < 2.5: touch(name + ".stop")
            time.sleep(0.05)
    t = threading.Thread(target=watch, daemon=True); t.start()
    pieces, sha = ask(text, tokens, lambda n: touch(name + ".start") if n == ahead else touch(name + ".stop") if n == b + 1 else None)
    done = wait(name + ".done", 90); on = float(wait(name + ".on", 0).split()[0]) if os.path.exists(f"{KV}/steps-{name}.on") else None; stop = True
    res[name] = dict(pieces=pieces, sha=sha, window=(a, b), on=on, lowest=low[0]); (x, dx), (y, dy) = pieces[a - 1], pieces[b - 1]
    print(f"{name}: {len(pieces)} pieces, answer {sha}, trace {done}; started {'in time' if on and on < x else 'TOO LATE'}; pieces {a} to {b}: {1000 * (y - x) / (b - a):.1f} ms and {(dy - dx) / 1e6 / (b - a):.0f} MB a step; lowest free memory {low[0]:.2f} GiB", flush=True)
    json.dump(res, open(f"{OUT}/steps.json", "w"))
