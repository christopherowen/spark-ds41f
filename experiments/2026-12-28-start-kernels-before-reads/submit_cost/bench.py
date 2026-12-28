"""What handing expert reads to the drive costs the engine's thread, and when the experts arrive.

usage (in the engine image, GPU idle): bench.py PACK_DIR OUT.json ROUNDS BUSY_US [WAY...]

"spread" is the mounted spark_ds41's own reader: the call starts only the first 8 MiB, the waits the rest.
BUSY_US: how long the thread stays busy after each call, as it does when it launches kernels.

Builds BASE_READER (the base commit's _reader.c) with variants.patch once per way to submit, and reads random experts of the real
expert files into GPU slots through each, in turn. Per case: the call that asks for the experts, the
part of it inside io_uring_submit, the time until the W13 halves and then the W2 halves are there, all
from the start of the call. "guess" adds two reads for the next layer while the first are under way,
as a decode step does; they are submitted at the end of the wait for W13. "ahead" submits guesses alone."""
import importlib.util, json, os, random, shutil, statistics as st, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from spark_ds41.expert_slots import _native, cache

PACKS, OUT, ROUNDS, BUSY = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) * 1000
# Fast cores are 5-9 and 15-19; the engine's thread sits on 19 and the API process on 18.
WAYS = {
    "today": "-DSUBMIT_BY=0",
    "poll-thread": "-DSUBMIT_BY=1 -DSUBMIT_CPU=16",
    "workers-1": "-DSUBMIT_BY=2 -DSUBMIT_WORKERS=1 -DSUBMIT_CPUS=0x18000u",
    "workers-2": "-DSUBMIT_BY=2 -DSUBMIT_WORKERS=2 -DSUBMIT_CPUS=0x18000u",
    "workers-4": "-DSUBMIT_BY=2 -DSUBMIT_WORKERS=4 -DSUBMIT_CPUS=0x183e0u",
    "workers-2-slow": "-DSUBMIT_BY=2 -DSUBMIT_WORKERS=2 -DSUBMIT_CPUS=0x1fu",
    "workers-1-any": "-DSUBMIT_BY=2 -DSUBMIT_WORKERS=1 -DSUBMIT_CPUS=0u",
    "workers-2-any": "-DSUBMIT_BY=2 -DSUBMIT_WORKERS=2 -DSUBMIT_CPUS=0u",
    "workers-2-fast": "-DSUBMIT_BY=2 -DSUBMIT_WORKERS=2 -DSUBMIT_CPUS=0x383e0u",
    "workers-2-near": "-DSUBMIT_BY=2 -DSUBMIT_WORKERS=2 -DSUBMIT_CPUS=0x38000u",
    "workers-2-far": "-DSUBMIT_BY=2 -DSUBMIT_WORKERS=2 -DSUBMIT_CPUS=0x3e0u",
}
for cpus, mask in (("near", "0x38000u"), ("other", "0x783ffu")):  # other: all but the thread's own
    for needed, guessed in ((0, 0), (2, 0), (4, 0), (4, 2), (8, 0), (10, 0)):
        WAYS[f"own-{needed}-{guessed}-{cpus}"] = (f"-DSUBMIT_BY=2 -DSUBMIT_WORKERS=2 -DSUBMIT_CPUS={mask} "
                                                 f"-DOWN_NEEDED={needed}u -DOWN_GUESSED={guessed}u")
WAYS["spread"] = ""
WAYS = {way: flags for way, flags in WAYS.items() if way in (sys.argv[5:] or WAYS)}
SLOTS, PIECES, METAS = 96, 512, 64
CASES = [(1, 0), (2, 0), (3, 0), (5, 0), (1, 2), (2, 2), (0, 1), (0, 2)]

build = Path(tempfile.mkdtemp())
changed = _native._SOURCE
shutil.copy(os.environ["BASE_READER"], build / "_reader.c")
subprocess.run(["patch", "-s", str(build / "_reader.c"), str(Path(__file__).with_name("variants.patch"))], check=True)
os.environ["XDG_CACHE_HOME"] = str(build / "cache")


def load(flags):
    _native._SOURCE = build / "_reader.c" if flags else changed
    os.environ["CC"] = "cc " + flags
    spec = importlib.util.spec_from_file_location(_native._NAME, _native._build(ignore_prebuilt=True))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


magic = lambda p: p.open("rb").read(8) == cache.PACK_MAGIC
files = sorted(p for p in PACKS.glob("*/tp1-rank0/*.bin") if p.stat().st_size > 2 << 30 and magic(p))[:12]
raw = files[0].open("rb").read(4096)
head = json.loads(raw[16 : 16 + int.from_bytes(raw[12:16], "little")])
size = lambda k: head[k + "_slot_bytes"]
device = torch.device("cuda:0")
gpu = lambda n: torch.zeros(SLOTS * n + (2 << 20), dtype=torch.uint8, device=device)
held, stream = {}, torch.cuda.Stream(device)
consumer = int(torch.cuda.current_stream(device).cuda_stream)
for role in ("w13", "w2"):
    for name in ("tiles", "codes", "tails", "base"):
        held[f"{role}_{name}"] = gpu(max(1, size(f"{role}_{name}")))
meta_stage, _ = cache.alloc_pinned_aligned((METAS * (head["w13_meta_aligned_bytes"] + head["w2_meta_aligned_bytes"]),), device=device)
tile_stage, _ = cache.alloc_pinned_aligned((PIECES << 20,), device=device)
up = lambda p: p + (-p % 4096)


def role(name):
    out = []
    for part in ("tiles", "codes", "tails", "base"):
        n = size(f"{name}_{part}")
        out += [up(held[f"{name}_{part}"].data_ptr()) if n else 0, n]
    return (*out, head[f"{name}_meta_aligned_bytes"])


built = {way: load(flags) for way, flags in WAYS.items()}
# A ring takes reads only from the thread that opened it, and its workers belong to that thread.
threads = {way: ThreadPoolExecutor(1) for way in WAYS}


def open_reader(way):
    os.sched_setaffinity(0, {19})
    torch.cuda.set_device(0)
    module = built[way]
    ready = np.ones(SLOTS, dtype=np.uint8)
    capsule = module.open_pool_reader(SLOTS, *role("w13"), *role("w2"), meta_stage.data_ptr(), ready.ctypes.data, METAS,
                                      tile_stage.data_ptr(), PIECES, int(stream.cuda_stream))
    layers = [module.register_pool_file(capsule, str(p), head["num_experts"]) for p in files]
    return module, capsule, layers, ready


readers = {}
for way in WAYS:
    try:
        readers[way] = threads[way].submit(open_reader, way).result()
    except Exception as error:
        print(way, "not available:", error, flush=True)

i32 = lambda v: np.asarray(v, dtype=np.int32).tobytes()
now = time.perf_counter_ns


def busy():
    end = now() + BUSY
    while now() < end:
        pass


random.seed(1)


def once(way, n, guesses):
    module, capsule, layers, ready = readers[way]
    slots = random.sample(range(SLOTS), n + guesses)
    first = (b"", 8 << 20) if way == "spread" else ()
    clock = getattr(module, "submit_clock", lambda: (0, 0))
    clock()
    row = {}
    t0 = now()
    if n:
        experts = random.sample(range(head["num_experts"]), n)
        module.submit_pool_reads(capsule, i32([random.choice(layers)] * n), i32(experts), i32(slots[:n]), False, *first)
        row["call"] = now() - t0
        row["submit"] = clock()[0]
        busy()
    if guesses:
        t1 = now()
        experts = random.sample(range(head["num_experts"]), guesses)
        module.enqueue_pool_bg_reads(capsule, i32([random.choice(layers)] * guesses), i32(experts), i32(slots[n:]),
                                     np.full(guesses, 1, dtype=np.int64).tobytes(), np.full(guesses, 0.8, dtype=np.float32).tobytes(), 0)
        row["guess call"] = now() - t1
        busy()
    if n:
        module.wait_role(capsule, module.ROLE_W13, consumer); row["w13"] = now() - t0
        row["w13 submit"] = clock()[0]
        module.wait_role(capsule, module.ROLE_W2, consumer); row["w2"] = now() - t0
        module.drain_ready_cqes(capsule, consumer)
    for s in slots[n:]:
        module.wait_slot_ready(capsule, s, consumer)
    if guesses:
        row["guesses there"] = now() - t0
    module.sync_copies(capsule)
    row["done"] = now() - t0
    return row


rows = []
for turn in range(ROUNDS + 2):
    for n, guesses in CASES:
        ways = list(readers); random.shuffle(ways)
        for way in ways:
            time.sleep(0.001)  # the drive and a layer's other work in between
            row = threads[way].submit(once, way, n, guesses).result()
            if turn >= 2:
                rows.append(dict(way=way, n=n, guesses=guesses, **row))
json.dump(dict(file_bytes=head["expert_stride"], pagesize=os.sysconf("SC_PAGESIZE"), rows=rows), open(OUT, "w"))
keys = ["call", "submit", "guess call", "w13", "w13 submit", "w2", "guesses there", "done"]
print(f"{len(files)} files, {head['expert_stride'] / 2**20:.1f} MiB an expert, medians of {ROUNDS} in us")
print(f"{'':22s}" + "".join(f"{k:>14s}" for k in keys))
for n, guesses in CASES:
    for way in readers:
        got = [r for r in rows if (r["way"], r["n"], r["guesses"]) == (way, n, guesses)]
        print(f"{n}+{guesses} {way:18s}" + "".join(
            f"{st.median(r[k] for r in got) / 1e3:14.0f}" if k in got[0] else f"{'':14s}" for k in keys))
names = [Path(f"/proc/self/task/{t}/comm").read_text().strip() for t in os.listdir("/proc/self/task")]
print("kernel threads:", sorted(t for t in names if t.startswith("iou")))
for way, (module, capsule, *_) in readers.items():
    threads[way].submit(module.close_reader, capsule).result()
