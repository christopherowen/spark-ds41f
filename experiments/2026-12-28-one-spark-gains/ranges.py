"""usage: ranges.py DIR   (what trace-node.sh or trace.sh left there)

The faults of the GPU by range of memory: who faulted (a kernel or a copy), pages read and written, and what the range is: a file, private
memory, locked or not, registered with CUDA or not. A kernel's fault on a range that is not locked is what must not happen."""
import collections, pathlib, re, sys

here = pathlib.Path(sys.argv[1])
faults, pinned, dropped = collections.defaultdict(collections.Counter), collections.defaultdict(dict), 0
for line in (here / "gpu-ranges.txt").open():
    if m := re.match(r"(\S+) (\d+) (\w+) (\w+) (\w+) prefetch=(\w+) read=(\w+) write=(\w+) (\w+) file=(\d)", line):
        c = faults[int(m[2]), int(m[3], 16), int(m[4], 16)]
        c[m[9]] += 1
        for way, mask in zip(("prefetch", "read", "write"), m.group(6, 7, 8)):
            c[f"{m[9]} {way}"] += int(mask, 16).bit_count()
        c["file"] = int(m[10])
    elif m := re.match(r"\S+ pinned (\d+) (\w+) (\d+)", line):
        pinned[int(m[1])][int(m[2], 16)] = int(m[3]) * 65536
    elif m := re.search(r"\.\.\. (\d+) in this second", line):
        dropped += int(m[1]) - 300


def memory(pid):
    """(start, end, flags, name) of each mapping of the process."""
    found, path = [], here / f"{pid}.smaps"
    for line in path.open(errors="replace") if path.exists() else ():
        if m := re.match(r"([0-9a-f]+)-([0-9a-f]+) \S+ \S+ \S+ \d+\s*(.*)", line):
            found.append([int(m[1], 16), int(m[2], 16), "", m[3]])
        elif line.startswith("VmFlags:"):
            found[-1][2] = line.split()[1:]
    return found


name = {p.stem: p.open().readline()[5:].strip() for p in here.glob("*.smaps")}
bad = 0
for (pid, start, end), c in sorted(faults.items(), key=lambda kv: -sum(kv[1][w] for w in ("kernel", "copy"))):
    maps = [m for m in memory(pid) if m[0] < end and m[1] > start]
    size = sum(min(m[1], end) - max(m[0], start) for m in maps) or 1
    locked = sum(min(m[1], end) - max(m[0], start) for m in maps if "lo" in m[2]) / size
    taken = sum(min(a + n, end) - max(a, start) for a, n in pinned[pid].items() if a < end and a + n > start)
    bad += c["kernel"] if locked < 1 else 0
    what = "file" if c["file"] else "private memory"
    print(f"{name.get(str(pid), str(pid))[:40]} {start:x}-{end:x} {(end - start) / 2**20:.0f} MiB, {what} {next((m[3] for m in maps if m[3]), '')}: "
          f"{'not seen in smaps' if not maps else f'{locked:.0%} locked'}, {taken / 2**20:.0f} MiB registered; "
          + ", ".join(f"{n} {k}" for k, n in sorted(c.items()) if k != "file" and n))
print(f"{sum(c['kernel'] + c['copy'] for c in faults.values())} fault lines, {dropped} more not listed; kernels' on memory that is not locked: {bad}")
looks = collections.defaultdict(collections.Counter)
if (here / "locked.txt").exists():
    for line in (here / "locked.txt").open():
        _, pid, place, resident, locked = line.split()
        looks[int(pid)][place, "locked" if int(locked) >= int(resident) else "not locked"] += 1
for pid, ranges in pinned.items():
    maps = memory(pid)
    for a, n in sorted(ranges.items()):
        if n >= 16 << 20 and a >= 1 << 40:
            m = next((m for m in maps if m[0] <= a < m[1]), None)
            seen = collections.Counter()
            for (place, how), times in looks[pid].items():
                start, end = (int(x, 16) for x in place.split("-"))
                if start < a + n and end > a:
                    seen[how] += times
            now = "gone at the end" if m is None else "locked" if "lo" in m[2] else "not locked at the end"
            print(f"registered at some time, {name.get(str(pid), str(pid))[:40]}: {a:x}, {n / 2**20:.0f} MiB, {now} {m[3] if m else ''}; with memory in it: "
                  f"{seen['locked']} looks locked, {seen['not locked']} NOT LOCKED")
