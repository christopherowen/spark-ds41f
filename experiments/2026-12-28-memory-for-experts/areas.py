"""Finer lists of one process's memory. Run as root on the node: areas.py PID
The mappings of CUDA's host memory by size, malloc's own mappings (one per large buffer), and every compiled GPU
program (an ELF file for CUDA) in anonymous memory, with how many copies there are of each."""
import collections, hashlib, re, struct, sys

pid = sys.argv[1]
mem = open(f"/proc/{pid}/mem", "rb", 0)
pages = open(f"/proc/{pid}/pagemap", "rb", 0)
areas, cur = [], None
for line in open(f"/proc/{pid}/smaps"):
    if m := re.match(r"^([0-9a-f]+)-([0-9a-f]+) (\S+) \S+ \S+ \S+ *(.*)", line):
        cur = [int(m[1], 16), int(m[2], 16), m[3], m[4].strip(), 0, 0]
        areas.append(cur)
    elif line.startswith("Rss:"):
        cur[4] = int(line.split()[1]) * 1024
    elif line.startswith("Pss:"):
        cur[5] = int(line.split()[1]) * 1024

for kind in ("/dev/zero (deleted)", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia0"):
    sizes = collections.Counter(a[1] - a[0] for a in areas if a[3] == kind)
    rss = sum(a[4] for a in areas if a[3] == kind)
    if sizes:
        print(kind, f"rss {rss / 2**20:.0f} MiB:", ", ".join(
            f"{n} x {s / 2**20:.2f}" for s, n in sorted(sizes.items(), key=lambda x: -x[0] * x[1])[:14]), "MiB")


def resident(a, b):
    pages.seek(a // 4096 * 8)
    flags = pages.read((b - a) // 4096 * 8)[7::8]
    return sum(1 for f in flags if f & 0xC0) * 4096


def read(a, n):
    mem.seek(a)
    return mem.read(n)


big = []
for s, e, perm, name, rss, _ in areas:
    if name or "w" not in perm or rss < 1 << 20:
        continue
    at = s
    while at + 16 <= e:  # a mapping of malloc's: no previous size, then its own size with bit 1 set
        prev, size = struct.unpack("<QQ", read(at, 16))
        n = size & ~7
        if prev or size & 7 != 2 or n % 4096 or n < 1 << 17 or at + n > e:
            at += 4096
            continue
        big.append((n, resident(at, at + n), read(at + 16, 32)))
        at += n
print(f"malloc's own mappings: {len(big)}, {sum(b[0] for b in big) / 2**20:.0f} MiB, resident {sum(b[1] for b in big) / 2**20:.0f}")
groups = collections.defaultdict(list)
for n, r, head in big:
    groups[n].append((r, head))
for n, g in sorted(groups.items(), key=lambda x: -sum(r for r, _ in x[1]))[:40]:
    print(f"    {len(g):4d} x {n / 2**20:8.2f} MiB, resident {sum(r for r, _ in g) / 2**20:7.1f}   e.g. {g[0][1].hex(' ', 8)}")

seen, copies, total, place = {}, collections.Counter(), 0, collections.Counter()
for s, e, perm, name, rss, _ in areas:
    if name not in ("", "[heap]") or not rss:
        continue
    tail = b""
    for a in range(s, e, 1 << 24):
        n = min(e - a, 1 << 24)
        if not resident(a, a + n):
            tail = b""
            continue
        data = tail + read(a, n)
        base = a - len(tail)
        i = data.find(b"\x7fELF\x02\x01\x01")
        while i >= 0:
            try:
                head = read(base + i, 64)
                machine = struct.unpack_from("<H", head, 18)[0]
                shoff = struct.unpack_from("<Q", head, 40)[0]
                entry, count = struct.unpack_from("<HH", head, 58)
                size = shoff + entry * count
                phoff, phentry, phnum = struct.unpack_from("<Q", head, 32)[0], *struct.unpack_from("<HH", head, 54)
                size = max(size, phoff + phentry * phnum)
                if machine == 190 and size < 1 << 27:
                    blob = read(base + i, size)
                    key = hashlib.md5(blob[64:]).hexdigest()
                    names = re.findall(rb"\.text\.([\w$]+)", blob)
                    seen.setdefault(key, (size, names[0][:60].decode() if names else "?", len(names)))
                    copies[key] += 1
                    total += size
                    place["heap" if name else "mapped"] += size
            except (OSError, struct.error):
                pass
            i = data.find(b"\x7fELF\x02\x01\x01", i + 4)
        tail = data[-6:]
print(f"GPU programs in anonymous memory: {sum(copies.values())}, {total / 2**20:.0f} MiB ({', '.join(f'{k} {v / 2**20:.0f}' for k, v in place.items())}); "
      f"{len(seen)} different, {sum(v[0] for v in seen.values()) / 2**20:.0f} MiB; copies of one: {collections.Counter(copies.values()).most_common(6)}")
for key, (size, first, n) in sorted(seen.items(), key=lambda x: -x[1][0] * copies[x[0]])[:40]:
    print(f"    {copies[key]} x {size / 2**20:6.2f} MiB, {n // 2:4d} names, {first}")
