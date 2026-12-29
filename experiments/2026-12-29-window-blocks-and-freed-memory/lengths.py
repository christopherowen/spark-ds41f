"""usage: lengths.py URL TEXTS [LENGTHS]   New prompts of rising length, one after the other, then three (or LENGTHS, as 330,560) with the scores of their tokens, and the lowest
memory available while each runs, without and with the free memory on the lists of single CPUs. The scores leave the least: PyTorch keeps
their memory for each new length."""
import glob, json, mmap, re, sys, threading, time, urllib.request, uuid

URL, low = sys.argv[1], [1e9, 1e9]
SOURCE = "".join(open(p).read() for p in sorted(glob.glob(sys.argv[2] + "/docs/*.md")))


def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))


def watch():
    while True:
        free = next(int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        lists = sum(int(n) for n in re.findall(r"cpu: \d+\s+count:\s+(\d+)", open("/proc/zoneinfo").read())) * mmap.PAGESIZE / 2**30
        low[:] = min(low[0], free), min(low[1], free + lists)
        time.sleep(0.05)


threading.Thread(target=watch, daemon=True).start()
model = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=60))["data"][0]["id"]
all_low = []
for i, (size, scores) in enumerate([(n, 0) for n in (300, 700, 1200, 1900, 2700, 3500, 4050, 4090)] + [(int(n), 1) for n in (sys.argv[3] if len(sys.argv) > 3 else "330,560,800").split(",")]):
    tokens = post("/tokenize", dict(model=model, prompt=SOURCE[10_000 + i * 20_000:][:size * 6]))["tokens"][:size]
    low[:], began = (1e9, 1e9), time.time()
    post("/v1/completions", dict(model=model, prompt=tokens, max_tokens=16, temperature=0, ignore_eos=True, cache_salt=uuid.uuid4().hex, **({"prompt_logprobs": 1} if scores else {})))
    all_low.append(low[0])
    print(f"{len(tokens):5} tokens: {time.time() - began:5.1f} s, lowest {low[0]:.2f} GiB, {low[1]:.2f} with the lists{', with scores' if scores else ''}", flush=True)
print(f"lowest of all {min(all_low):.2f} GiB")
