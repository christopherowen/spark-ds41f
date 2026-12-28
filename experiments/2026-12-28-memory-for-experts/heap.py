"""What a process keeps in its malloc heaps and large anonymous areas. Run as root on the node:
heap.py PID [MIN_MIB]

Walks glibc's chunks in the main heap and in every other arena, groups them by size and by what their first word
points to (a C++ object's vtable names its class), and prints samples of text. Reads /proc/PID only.
It holds a copy of the heap while it reads it, so give the engine fewer expert slots (heap.json)."""
import bisect, collections, os, re, struct, subprocess, sys

pid = sys.argv[1]
floor = float(sys.argv[2]) if len(sys.argv) > 2 else 24
maps = []
for line in open(f"/proc/{pid}/maps"):
    a, perm, off, _, _, *name = line.split(None, 5)
    s, e = (int(x, 16) for x in a.split("-"))
    maps.append((s, e, perm, int(off, 16), name[0].strip() if name else ""))
starts = [m[0] for m in maps]
mem = open(f"/proc/{pid}/mem", "rb", 0)


def area(p):
    i = bisect.bisect_right(starts, p) - 1
    return maps[i] if i >= 0 and p < maps[i][1] else None


pages = open(f"/proc/{pid}/pagemap", "rb", 0)


def read(s, e):
    """The bytes from s to e, zeros where nothing is resident."""
    out = bytearray(e - s)
    view = memoryview(out)
    for a in range(s, e, 1 << 20):
        n = min(e - a, 1 << 20)
        pages.seek(a // 4096 * 8)
        if any(pages.read(n // 4096 * 8)[7::8]):
            mem.seek(a); got = 0
            while got < n:
                try:
                    k = mem.readinto(view[a - s + got: a - s + n])
                except OSError:
                    break
                if not k:
                    break
                got += k
    return out


symbols = {}


def symbol(p):
    """The library and symbol a pointer into a library's data falls in."""
    m = area(p)
    if not m or not m[4].startswith("/"):
        return None
    path = m[4]
    if path not in symbols:
        table = []
        try:
            real = f"/proc/{pid}/root{path}"
            loads = [(int(o, 16), int(v, 16), int(f, 16)) for o, v, f in re.findall(
                r"LOAD\s+0x(\w+)\s+0x(\w+)\s+0x\w+\s+0x(\w+)", subprocess.run(["readelf", "-lW", real], capture_output=True, text=True).stdout)]
            for l in subprocess.run(["nm", "-DC", "--defined-only", real], capture_output=True, text=True).stdout.splitlines():
                v, _, n = l.split(" ", 2); table.append((int(v, 16), n))
            table.sort()
        except Exception:
            loads = []
        symbols[path] = (loads, table, [t[0] for t in table])
    loads, table, keys = symbols[path]
    off = p - m[0] + m[3]
    for o, v, f in loads:
        if o <= off < o + f:
            va = off - o + v
            i = bisect.bisect_right(keys, va) - 1
            return os.path.basename(path) + ": " + (table[i][1][:110] if i >= 0 else hex(va))
    return os.path.basename(path)


def text(b):
    return len(b) >= 16 and sum(32 <= c < 127 or c in (9, 10) for c in b[:64]) >= min(64, len(b)) * .95


def walk(name, base, data, at):
    kinds, count, sizes, samples = collections.Counter(), collections.Counter(), collections.Counter(), collections.defaultdict(list)
    used = free = 0
    n = len(data)
    while at + 16 <= n:
        size = struct.unpack_from("<Q", data, at + 8)[0] & ~7
        if size < 32 or size % 16 or at + size > n:
            break
        last = at + size + 16 > n
        in_use = not last and struct.unpack_from("<Q", data, at + size + 8)[0] & 1
        if not in_use:
            free += size
        else:
            used += size
            body = data[at + 16: at + 80]
            first = struct.unpack_from("<Q", body)[0] if len(body) >= 8 else 0
            if text(body[:size - 16]):
                k = "text"
            elif first == 0 and not any(body):
                k = "zeros"
            else:
                k = symbol(first) or ("pointer into malloc or mmap" if area(first) else "other")
                if k.startswith("pointer") or k == "other":
                    for o in (8, 16, 24):
                        if len(body) >= o + 8 and (s := symbol(struct.unpack_from("<Q", body, o)[0])):
                            k = f"+{o} {s}"; break
            if size >= 4096 and k == "other" and first < 1 << 20 and 3 <= body[8] <= 26 and body[8] <= body[9] <= body[8] + 3:
                k = "Python dict's table"
            elif size >= 4096:
                k += f" (4K+: <={1 << (size - 1).bit_length()})" if k in ("other", "zeros", "text") or k.startswith("pointer") else ""
            kinds[k] += size; count[k] += 1
            sizes[1 << (size - 1).bit_length()] += size
            if len(samples[k]) < 400 and k.startswith(("text", "other", "pointer")):
                samples[k].append((size, data[at + 16: at + 16 + min(size - 16, 160)]))
        at += size
    print(f"{name}: {n / 2**20:.0f} MiB mapped, used {used / 2**20:.0f}, free inside {free / 2**20:.0f}, walked to {at / 2**20:.0f}")
    for k, v in kinds.most_common(45):
        if v > 1 << 20:
            print(f"    {v / 2**20:7.1f} MiB {count[k]:8d}  {k}")
    print("    by size:", ", ".join(f"<={k}: {v / 2**20:.0f}" for k, v in sorted(sizes.items()) if v > 2 << 20))
    for k in samples:
        if kinds[k] > 8 << 20:
            for s, b in sorted(samples[k], key=lambda x: -x[0])[:6]:
                print("      e.g.", k, s, b[:150])


rss = {}
cur = None
for line in open(f"/proc/{pid}/smaps"):
    if m := re.match(r"^([0-9a-f]+)-", line):
        cur = int(m[1], 16)
    elif line.startswith("Rss:"):
        rss[cur] = int(line.split()[1]) * 1024
for s, e, perm, off, name in maps:
    if name == "[heap]":
        walk("main heap", s, read(s, e), 0)
total = 0
for s, e, perm, off, name in maps:
    if name or "w" not in perm or rss.get(s, 0) < 1 << 20:
        continue
    if s % (64 << 20) == 0 and e - s <= 64 << 20:
        head = read(s, s + 64)
        ar, prev, size, prot = struct.unpack_from("<QQQQ", head)
        if size <= 64 << 20 and size % 4096 == 0 and ar and area(ar):
            total += rss[s]
            if rss[s] > floor * 2**20:
                data = read(s, s + size)
                at = 48 if ar - s > 4096 else ar - s + 2200
                while at < min(len(data), 8192):  # the first chunk after the headers
                    z = struct.unpack_from("<Q", data, at + 8)[0]
                    if z & 1 and 32 <= (z & ~7) < size - at:
                        nx = at + (z & ~7)
                        if nx + 16 <= len(data) and struct.unpack_from("<Q", data, nx + 8)[0] & ~7 >= 32: break
                    at += 16
                walk(f"arena at {s:x} rss {rss[s] / 2**20:.0f}", s, data, at)
            continue
    if rss[s] > floor * 2**20:
        zero = resident = 0
        words, shown = collections.Counter(), []
        for a in range(s, e, 16 << 20):
            n = min(e - a, 16 << 20)
            pages.seek(a // 4096 * 8)
            flags = pages.read(n // 4096 * 8)[7::8]
            if not any(flags):
                continue
            data = read(a, a + n)
            for i, flag in enumerate(flags):
                if not flag & 0xC0:
                    continue
                resident += 1
                page = data[i * 4096: i * 4096 + 4096]
                if page.count(0) == 4096:
                    zero += 1
                    continue
                words[symbol(struct.unpack_from("<Q", page)[0]) or "other"] += 1
                if resident % 997 == 1 or len(shown) < 3:
                    shown.append((a + i * 4096 - s, bytes(page[:48])))
        print(f"area {s:x}-{e:x} {perm} {(e - s) / 2**20:.0f} MiB, rss {rss[s] / 2**20:.0f}, {zero / max(resident, 1):.0%} of its resident pages are zeros; first words of the others: {words.most_common(5)}", flush=True)
        for at, b in shown[:: max(1, len(shown) // 8)]:
            print("      at", hex(at), b.hex(" ", 8), bytes(c if 32 <= c < 127 else 46 for c in b).decode())
print(f"other arenas together: {total / 2**20:.0f} MiB rss")
