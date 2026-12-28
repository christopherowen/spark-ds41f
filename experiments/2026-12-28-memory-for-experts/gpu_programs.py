"""What one torch operation costs in memory the first time: torch loads the whole GPU program an operation's kernel
is in. Prints, for each, the process's anonymous memory, its GPU memory and what the node has left.
Then exchanges the host's copies of the programs for mappings of a file and checks that kernels still start."""
import ctypes, os, re, struct, sys, tempfile, time
import torch

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long)


def now():
    status = open("/proc/self/status").read()
    left = int(re.search(r"MemAvailable: +(\d+)", open("/proc/meminfo").read())[1])
    return int(re.search(r"RssAnon:\s+(\d+)", status)[1]) / 1024, left / 1024


last = now()


def step(name, act):
    global last
    act(); torch.cuda.synchronize(); torch.cuda.empty_cache(); time.sleep(0.3)
    new = now()
    print(f"{name:34s} anonymous {new[0] - last[0]:+8.1f} MiB, node has {new[1] - last[1]:+8.1f} MiB left", flush=True)
    last = new


step("CUDA context", lambda: torch.cuda.init() or torch.zeros(1, device="cuda"))
x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
i = torch.randint(0, 64, (32,), device="cuda")
y = torch.zeros_like(x)
ops = {
    "x[i]": lambda: x[i],
    "index_select": lambda: torch.index_select(x, 0, i),
    "index_add_": lambda: y.index_add_(0, i, x[:32]),
    "index_copy_": lambda: y.index_copy_(0, i, x[:32]),
    "gather": lambda: torch.gather(x, 0, i[:, None].expand(-1, 256)),
    "scatter_": lambda: y.scatter_(0, i[:, None].expand(-1, 256), x[:32]),
    "sum": lambda: x.sum(-1), "mean": lambda: x.mean(), "max": lambda: x.max(), "any": lambda: (x > 0).any(),
    "argmax": lambda: x.argmax(-1), "cumsum": lambda: i.cumsum(0), "sort": lambda: i.sort(), "topk": lambda: x.float().topk(4),
    "add": lambda: x + y, "mul": lambda: x * y, "eq": lambda: i == 3, "lt": lambda: i < 3, "where": lambda: torch.where(x > 0, x, y),
    "clamp": lambda: x.clamp(0, 1), "to float": lambda: x.float(), "to int": lambda: i.int(), "masked_fill": lambda: x.masked_fill(x > 0, 0),
    "nonzero": lambda: (i > 3).nonzero(), "arange": lambda: torch.arange(9, device="cuda"), "softmax": lambda: x.softmax(-1),
    "exp": lambda: x.exp(), "logical_not": lambda: (x > 0).logical_not(), "matmul": lambda: x @ x.T, "bmm": lambda: x[None] @ x.T[None],
    "matmul float": lambda: x.float() @ x.T.float(), "cat": lambda: torch.cat([x, y]), "flip": lambda: x.flip(0),
    "random": lambda: torch.rand(9, device="cuda"), "multinomial": lambda: torch.rand(4, 9, device="cuda").multinomial(1), "bitwise": lambda: i & 3, "floor divide": lambda: i // 3,
    "remainder": lambda: i % 3, "isnan": lambda: x.isnan().any(), "unique": lambda: i.unique(),
}
for name, act in ops.items():
    step(name, act)
if len(sys.argv) > 1:
    raise SystemExit


def programs():
    """(start, end) of every compiled GPU program in this process's writable anonymous memory."""
    found = []
    for line in open("/proc/self/maps").readlines():
        m = re.match(r"([0-9a-f]+)-([0-9a-f]+) rw-p \S+ 00:00 0\s*(\[heap\])?$", line)
        if not m:
            continue
        s, e = int(m[1], 16), int(m[2], 16)
        try:
            view = (ctypes.c_char * (e - s)).from_address(s)
            data = os.pread(mem, e - s, s)
        except OSError:
            continue
        at = data.find(b"\x7fELF\x02\x01\x01")
        while at >= 0:
            machine, = struct.unpack_from("<H", data, at + 18)
            shoff, = struct.unpack_from("<Q", data, at + 40)
            entry, count = struct.unpack_from("<HH", data, at + 58)
            size = shoff + entry * count
            if machine == 190 and entry == 64 and at + size <= len(data):
                found.append((s + at, s + at + size))
                at = data.find(b"\x7fELF\x02\x01\x01", at + size)
            else:
                at = data.find(b"\x7fELF\x02\x01\x01", at + 4)
    return found


def exchange(spans, directory):
    fd = os.open(directory, os.O_TMPFILE | os.O_RDWR, 0o600)
    offset = 0
    whole = []
    for s, e in spans:
        a, b = -(-s // 4096) * 4096, e // 4096 * 4096
        if b > a:
            os.pwrite(fd, ctypes.string_at(a, b - a), offset); whole.append((a, b, offset)); offset += b - a
    os.fsync(fd)
    for a, b, at in whole:
        got = libc.mmap(a, b - a, 3, 2 | 0x10, fd, at)  # PROT_READ|WRITE, MAP_PRIVATE|MAP_FIXED
        assert got == a, ctypes.get_errno()
        assert os.pread(fd, b - a, at) == ctypes.string_at(a, b - a)
    os.close(fd)
    return offset


mem = os.open("/proc/self/mem", os.O_RDONLY)


def others(spans):
    """malloc's own mappings that are not programs: size, header, and whether their content also lies in a program."""
    text = [(s, e, ctypes.string_at(s, e - s)) for s, e in spans]
    total = 0
    for line in open("/proc/self/maps").readlines():
        m = re.match(r"([0-9a-f]+)-([0-9a-f]+) rw-p \S+ 00:00 0\s*$", line)
        if not m:
            continue
        at, e = int(m[1], 16), int(m[2], 16)
        while at + 4096 <= e:
            try:
                prev, size = struct.unpack("<QQ", os.pread(mem, 16, at))
            except OSError:
                break
            n = size & ~7
            if prev or size & 7 != 2 or n % 4096 or n < 1 << 17 or at + n > e:
                at += 4096
                continue
            data = os.pread(mem, n, at)
            if data[16:20] != b"\x7fELF":
                resident = n - 4096 * sum(data.count(bytes(4096), k, k + 4096) for k in range(0, n, 4096))
                if resident > 1 << 20:
                    total += resident
                    found = []
                    for share in (0.1, 0.3, 0.5, 0.7, 0.9):
                        k = int(n * share) // 16 * 16
                        piece = data[k: k + 48]
                        hit = [(s, blob.find(piece)) for s, _, blob in text if any(piece) and blob.find(piece) >= 0]
                        found.append(f"{hit[0][1] - k:+d} of a {len([1 for h in hit])}-fold program" if hit else "no")
                    print(f"  {n / 2**20:7.2f} MiB, not zero {resident / 2**20:7.2f}, words {struct.unpack('<8Q', data[16:80])}, in programs: {found}", flush=True)
            at += n
    print(f"  together {total / 2**20:.0f} MiB", flush=True)
t = time.perf_counter(); spans = programs(); t1 = time.perf_counter()
print(f"{len(spans)} programs, {sum(e - s for s, e in spans) / 2**20:.0f} MiB, found in {t1 - t:.2f} s", flush=True)
print("before the exchange:", {k: int(v) // 1024 for k, v in re.findall(r"^(MemFree|MemAvailable|Cached|AnonPages|Mapped): +(\d+)", open("/proc/meminfo").read(), re.M)}, flush=True)
step("exchange", lambda: print(f"{exchange(spans, '/cache') / 2**20:.0f} MiB exchanged"))
print(f"in {time.perf_counter() - t1:.2f} s", flush=True)
print("other large pieces:", flush=True)
others(spans)
print("anonymous areas left, MiB:", sorted((int(n) // 1024 for n in re.findall(r"^Anonymous: +(\d+)", open("/proc/self/smaps").read(), re.M)), reverse=True)[:30], flush=True)


def meminfo():
    return {k: int(v) / 1024 for k, v in re.findall(r"^(MemFree|MemAvailable|Cached|AnonPages|Mapped|Dirty|Writeback|Unevictable|Active\(file\)|Inactive\(file\)|Slab): +(\d+)", open("/proc/meminfo").read(), re.M)}


before = meminfo()
print("after the exchange:", {k: round(v) for k, v in before.items()}, flush=True)
for s, e in spans:
    a, b = -(-s // 4096) * 4096, e // 4096 * 4096
    if b > a:
        libc.madvise(ctypes.c_void_p(a), ctypes.c_size_t(b - a), 21)  # MADV_PAGEOUT
time.sleep(0.5)
after = meminfo()
print("after paging the mappings out, change in MiB:", {k: round(after[k] - before[k]) for k in after}, flush=True)
last = now()
again = {
    "index_select of floats": lambda: torch.index_select(x.float(), 0, i), "x[i] of ints": lambda: i[i % 32],
    "matmul, other shape": lambda: x[:7, :33] @ x[:9, :33].T, "sort of floats": lambda: x.float().sort(-1), "sum of ints": lambda: i.sum(),
    "tan, not loaded before": lambda: x.float().tan(), "fft, not loaded before": lambda: torch.fft.rfft(x.float()),
}
for name, act in again.items():
    step(name, act)
for name, (act, cpu) in {
    "index_select": (lambda: torch.index_select(x.double(), 0, i), lambda: torch.index_select(x.cpu().double(), 0, i.cpu())),
    "sort": (lambda: x.sort(-1)[0], lambda: x.cpu().sort(-1)[0]),
    "gather": (lambda: torch.gather(x.half(), 0, i[:, None].expand(-1, 256)), lambda: torch.gather(x.cpu().half(), 0, i.cpu()[:, None].expand(-1, 256))),
    "less": (lambda: x < y, lambda: x.cpu() < y.cpu()),
}.items():
    print(name, "right:", torch.equal(act().cpu(), cpu()), flush=True)
