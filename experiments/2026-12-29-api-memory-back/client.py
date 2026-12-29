"""usage: client.py MODEL TEXTS   Counts a text of about a million tokens again and again through the server's /tokenize, as a client does, and asks the server's
memory thread after each what is held; then the ways to give it back, one after the other. The available memory and what lies on the CPUs' lists are the node's.
A second connection asks for /health all the time: the longest wait in the second after an answer is what giving memory back costs others."""
import glob, http.client, json, os, re, socket, sys, threading, time, urllib.request


def ask(command):
    with socket.socket(socket.AF_UNIX) as s:
        s.connect("/tmp/memory")
        s.sendall(command.encode())
        parts = []
        while part := s.recv(65536):
            parts.append(part)
    return b"".join(parts).decode()


def node():
    available = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read()).group(1)) / 1024
    lists = {}
    for cpu, n in re.findall(r"cpu: (\d+)\s+count:\s+(\d+)", open("/proc/zoneinfo").read()):
        lists[cpu] = lists.get(cpu, 0) + int(n) * 65536 / (1 << 20)
    server = " + ".join(f"{lists[cpu]:,.0f}" for cpu in os.environ.get("SERVER_CPUS", "").split(",") if cpu)
    return f"node: {available:,.0f} MiB available, {sum(lists.values()):,.0f} on the CPUs' lists, {server} of them on the server's"


waits = []


def health():
    connection = http.client.HTTPConnection("127.0.0.1", 8100, timeout=60)
    while True:
        start = time.monotonic()
        connection.request("GET", "/health")
        connection.getresponse().read()
        waits.append((start, time.monotonic() - start))
        time.sleep(0.002)


def post(path, body):
    request = urllib.request.Request("http://127.0.0.1:8100" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        return reply.read()


def say(what):
    print(f"{what}: {ask('held').split(';')[0].split(', ')[1]}; {node()}", flush=True)


model, texts = sys.argv[1:3]
text = ("".join(open(p).read() for p in sorted(glob.glob(texts + "/*.md"))) * 9)[:3_400_000]
post("/tokenize", dict(model=model, prompt="warm"))
threading.Thread(target=health, daemon=True).start()
time.sleep(1)
print(f"longest wait for /health in a quiet second: {max(w for _, w in waits) * 1000:.0f} ms", flush=True)
say("before")
for name, body in (
    ("a short text", dict(model=model, prompt=text[:20_000])),
    ("100,000 characters", dict(model=model, prompt=text[:100_000])),
    ("1,000,000 characters", dict(model=model, prompt=text[:1_000_000])),
    ("3,400,000 characters", dict(model=model, prompt=text)),
    ("3,400,000 characters, again", dict(model=model, prompt=text)),
    ("3,399,000 characters, others", dict(model=model, prompt=text[1000:])),
    ("the same as a chat message", dict(model=model, messages=[dict(role="user", content=text)])),
):
    start = time.monotonic()
    count = re.search(rb'"count":\s*(\d+)', post("/tokenize", body))
    took, end = time.monotonic() - start, time.monotonic()
    time.sleep(1)
    longest = max((w for at, w in waits if at + w > end), default=0) * 1000
    say(f"{name}, {int(count.group(1)):,} tokens in {took:.2f} s, longest wait after it {longest:.0f} ms")
for round_ in (1, 2, 3):
    eight = [threading.Thread(target=post, args=("/tokenize", dict(model=model, prompt=text[i * 300_000 + round_:][:900_000]))) for i in range(8)]
    start = time.monotonic()
    [t.start() for t in eight]; [t.join() for t in eight]
    took = time.monotonic() - start
    time.sleep(1)
    say(f"eight texts of 900,000 characters at once, round {round_}, in {took:.2f} s")
time.sleep(5)
say("five seconds later")
print(ask("info")[:700], flush=True)
for command in ("collect", "trim", "mimalloc", "pieces", "trim"):
    print(ask(command), "|", node(), flush=True)
