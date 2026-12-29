"""usage: lengths.py URL TEXTS   New prompts of rising length, one after the other, and the lowest memory available while each runs.
PyTorch keeps memory for each new length, so the last ones find the least."""
import glob, json, sys, threading, time, urllib.request, uuid

URL, low = sys.argv[1], [1e9]
SOURCE = "".join(open(p).read() for p in sorted(glob.glob(sys.argv[2] + "/docs/*.md")))


def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))


def watch():
    while True:
        low[0] = min(low[0], next(int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable")))
        time.sleep(0.05)


threading.Thread(target=watch, daemon=True).start()
model = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=60))["data"][0]["id"]
all_low = []
for i, size in enumerate((300, 700, 1200, 1900, 2700, 3500, 4050, 4090)):
    tokens = post("/tokenize", dict(model=model, prompt=SOURCE[400_000 + i * 20_000:][:size * 6]))["tokens"][:size]
    low[0], began = 1e9, time.time()
    post("/v1/completions", dict(model=model, prompt=tokens, max_tokens=16, temperature=0, ignore_eos=True, cache_salt=uuid.uuid4().hex))
    all_low.append(low[0])
    print(f"{len(tokens):5} tokens: {time.time() - began:5.1f} s, lowest {low[0]:.2f} GiB", flush=True)
print(f"lowest of all {min(all_low):.2f} GiB")
