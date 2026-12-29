"""usage: client.py MODEL TEXTS [WORDS...]   Counts a text of about a million tokens again and again through the server's /tokenize, as a client does, and asks the server's
memory thread after each what is held; then the ways to give it back, one after the other. The available memory and what lies on the CPUs' lists are the node's."""
import glob, json, re, socket, sys, time, urllib.request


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
    lists = sum(int(n) for n in re.findall(r"cpu: \d+\s+count:\s+(\d+)", open("/proc/zoneinfo").read())) * 65536 / (1 << 20)
    return f"node: {available:,.0f} MiB available, {lists:,.0f} on the CPUs' lists"


def post(path, body):
    request = urllib.request.Request("http://127.0.0.1:8100" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        return reply.read()


def say(what):
    print(f"{what}: {ask('held').split(';')[0].split(', ')[1]}; {node()}", flush=True)


model, texts = sys.argv[1:3]
text = ("".join(open(p).read() for p in sorted(glob.glob(texts + "/*.md"))) * 9)[:3_400_000]
post("/tokenize", dict(model=model, prompt="warm"))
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
    say(f"{name}, {int(count.group(1)):,} tokens in {time.monotonic() - start:.1f} s")
time.sleep(5)
say("five seconds later")
print(ask("info"), flush=True)
for command in ("collect", "trim", "mimalloc", "pieces", "trim", "words", "trim", "info"):
    print(ask(command), "|", node(), flush=True)
post("/tokenize", dict(model=model, prompt=text))
say("3,400,000 characters after all that")
print(ask("trim"), "|", node(), flush=True)
