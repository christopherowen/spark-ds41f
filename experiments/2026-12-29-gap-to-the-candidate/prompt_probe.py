"""usage: prompt_probe.py URL PROMPTS.json OUT.json [INDEX...]   What the drive and the GPU do during a long prompt: one of 32,000 and one of 120,000 tokens, 8 tokens of answer, not counted in any table; or the long texts of these places in the list.
Every 10 ms the bytes the drive has read and the time it was busy; every 100 ms nvidia-smi's share of time with a kernel running, its power and clock. Run it after the timed requests."""
import json, subprocess, sys, threading, time, urllib.request, uuid
URL, P, OUT = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=60))["data"][0]["id"]
disk, gpu, stop = [], [], False


def drive():
    while not stop:
        f = next(l.split() for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1"); disk.append((time.perf_counter(), int(f[5]) * 512, int(f[12]))); time.sleep(0.01)


smi = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,clocks.sm", "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
def busy():
    for line in smi.stdout:
        try: gpu.append((time.perf_counter(), *map(float, line.split(","))))
        except ValueError: pass


[threading.Thread(target=f, daemon=True).start() for f in (drive, busy)]
out = []
for i in map(int, sys.argv[4:] or (-3, -2)):  # the last text of 32,000 and the first of 120,000 tokens
    time.sleep(3); text = P["long"][i]["prompt"]
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], max_tokens=8, temperature=0, stream=True, cache_salt=uuid.uuid4().hex, chat_template_kwargs=dict(thinking=False, enable_thinking=False))
    t0 = time.perf_counter(); wall = time.time(); first = None
    for raw in urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900):
        if first is None and b'"content":"' in raw.replace(b'": "', b'":"') and b'"content":""' not in raw.replace(b'": "', b'":"'): first = time.perf_counter()
    d = [(t - t0, b, ms) for t, b, ms in disk if t0 <= t <= first]; g = [(t - t0, *v) for t, *v in gpu if t0 <= t <= first]; s = first - t0; read = d[-1][1] - d[0][1]
    mean = lambda k: sum(x[k] for x in g) / max(len(g), 1)
    out.append(dict(size=P["long"][i]["size"], wall=wall, seconds=s, read=read, disk=d, gpu=g))
    print(f"{P['long'][i]['size']:,} tokens: first token {s:.2f} s, read {read / 1e9:.1f} GB at {read / 1e9 / s:.2f} GB/s, drive without work {s - (d[-1][2] - d[0][2]) / 1000:.1f} s; GPU busy {mean(1):.0f}% of the time ({len(g)} samples), {mean(2):.0f} W, {mean(3):.0f} MHz", flush=True)
    line = [round((next(b for t, b, _ in d if t >= min(x + 1, d[-1][0])) - next(b for t, b, _ in d if t >= x)) / 1e9, 1) for x in range(int(s))]
    print("   GB read in each second:", line); print("   GPU busy in each second:", [round(sum(x[1] for x in g if k <= x[0] < k + 1) / max(sum(k <= x[0] < k + 1 for x in g), 1)) for k in range(int(s))], flush=True)
stop = True; smi.terminate(); json.dump(out, open(OUT, "w")); print("ok")
