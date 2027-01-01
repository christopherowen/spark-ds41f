"""usage: client.py URL MODEL TEXTS PID[,PID...]   What the processes of an API server hold after ever longer texts, as ../2026-12-29-api-memory-back/client.py asks,
but from outside, so that it can ask any server: the anonymous memory of each process after a request and its peak during it. TEXTS is a folder with .md files.
A second connection asks for /health all the time: the longest wait says what a long text costs others."""
import glob, http.client, json, re, sys, threading, time, urllib.parse, urllib.request

url, model, texts, pids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
waits = []


def held(key):
    return [int(re.search(key + r":\s+(\d+)", open(f"/proc/{p}/status").read()).group(1)) / 1024 for p in pids]


def reset():
    for p in pids:
        open(f"/proc/{p}/clear_refs", "w").write("5")  # the peak starts again from here


def node():
    return int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read()).group(1)) / 1024


def health():
    connection = http.client.HTTPConnection(urllib.parse.urlsplit(url).netloc, timeout=60)
    while True:
        start = time.monotonic()
        connection.request("GET", "/health")
        connection.getresponse().read()
        waits.append((start, time.monotonic() - start))
        time.sleep(0.002)


def post(path, body):
    request = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        return reply.read()


def say(what):
    row = " + ".join(f"{a:,.0f} (file {f:,.0f}, peak in all {h:,.0f})" for a, f, h in zip(held("RssAnon"), held("RssFile"), held("VmHWM")))
    print(f"{what}: {row} MiB; node: {node():,.0f} available", flush=True)
    reset()


def tokens(path, reply):
    reply = json.loads(reply)
    reply = reply[0] if isinstance(reply, list) else reply
    return reply["count"] if "count" in reply else len(reply["token_ids"] if "token_ids" in reply else reply["prompt_token_ids"])


text = ("".join(open(p).read() for p in sorted(glob.glob(texts + "/*.md"))) * 9)[:3_400_000]
say("after the start")
path = "/tokenize"
try:
    post(path, dict(model=model, prompt="warm"))
except urllib.error.HTTPError:
    path = "/v1/completions/render"
    post(path, dict(model=model, prompt="warm"))
threading.Thread(target=health, daemon=True).start()
time.sleep(1)
print(f"asked through {path}; longest wait for /health in a quiet second: {max(w for _, w in waits) * 1000:.0f} ms", flush=True)
for name, n, skip in (("20,000 characters", 20_000, 0), ("100,000", 100_000, 0), ("1,000,000", 1_000_000, 0), ("3,400,000", 3_400_000, 0), ("3,400,000, again", 3_400_000, 0), ("3,399,000, others", 3_400_000, 1000)):
    start = time.monotonic()
    reply = post(path, dict(model=model, prompt=text[skip:n]))
    took = time.monotonic() - start
    longest = max(w for at, w in waits if at + w > start) * 1000
    time.sleep(1)
    say(f"{name}, {tokens(path, reply):,} tokens in {took:.2f} s, longest wait {longest:.0f} ms")
for round_ in (1, 2, 3):
    eight = [threading.Thread(target=post, args=(path, dict(model=model, prompt=text[i * 300_000 + round_:][:900_000]))) for i in range(8)]
    start = time.monotonic()
    [t.start() for t in eight]; [t.join() for t in eight]
    took = time.monotonic() - start
    time.sleep(1)
    say(f"eight of 900,000 at once, round {round_}, in {took:.2f} s")
time.sleep(5)
say("five seconds later")
