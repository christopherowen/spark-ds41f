"""start_memory.py LOG [ENGINE_LOG]   What one start took from which free blocks, and when Linux compacted in between.
start_memory.py BOOT                  The same for the four nodes of an ARM-log boot of ring.sh: BOOT/memory/dgxN.jsonl.gz and BOOT/dgxN.log.
start_memory.py OUT                   All boots of ring.sh by their two single readings, OUT/BOOT/blocks.txt: what was free before the start and what the start took, by size of block.
FROM=HH:MM:SS TO=HH:MM:SS (UTC, the day of the last reading) cut a long log to one start.

LOG is a file of free_blocks_logger.py (exp/2026-12-29-contiguous-memory), four readings a second. Every fall of the free memory by 2 GiB and more
is one line, as GiB taken by the size of the free blocks. The driver takes single pages of 64 KiB, so this says how large the blocks were that they
came from, not what the driver knows of them; a size can grow while a larger one is split. ENGINE_LOG: `docker logs --timestamps`, for the engine's last line before each fall."""
import datetime, glob, gzip, json, os, re, sys

UTC = datetime.timezone.utc
SIZES = (("512 MiB", 13, 14), ("32-256", 9, 13), ("2-16", 5, 9), ("< 2 MiB", 0, 5))


def clock(t):
    return datetime.datetime.fromtimestamp(t, UTC).strftime("%H:%M:%S.%f")[:10]


def read(path):
    rows = []
    for line in (gzip.open if path.endswith(".gz") else open)(path, "rt"):
        try:
            r = json.loads(line)
        except ValueError:
            continue  # the last line, cut off when the logger was stopped
        free = [sum(c[o] for c in r["free"].values() if o < len(c)) << o for o in range(14)]
        rows.append({"t": r["t"], "gib": [sum(free[a:b]) / 16384 for _, a, b in SIZES], "free": sum(free) / 16384,
                     "ms": 10 * r.get("ticks", {}).get("kcompactd0", 0), "moved": r.get("vm", {}).get("pgmigrate_success", 0) / 16})
    day = datetime.datetime.fromtimestamp(rows[-1]["t"], UTC).date()
    at = lambda name, other: datetime.datetime.combine(day, datetime.time.fromisoformat(os.environ[name]), UTC).timestamp() if name in os.environ else other
    low, high = at("FROM", 0), at("TO", 1e12)
    return [r for r in rows if low <= r["t"] <= high]


def stretches(rows, active, gap):
    """[first row, last row] of the readings for which active(before, after) holds, joined over pauses up to `gap` seconds"""
    found = []
    for i in range(1, len(rows)):
        if active(rows[i - 1], rows[i]):
            if found and rows[i - 1]["t"] - rows[found[-1][1]]["t"] <= gap:
                found[-1][1] = i
            else:
                found.append([i - 1, i])
    return [(rows[a], rows[b]) for a, b in found]


def engine_lines(path):
    lines = []
    if path and os.path.exists(path):
        for line in open(path, errors="replace"):
            at = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{1,6})\d*Z .*?\] (.*)", line)
            if at:
                lines.append((datetime.datetime.fromisoformat(at[1]).replace(tzinfo=UTC).timestamp(), at[2].strip()))
    return lines


def report(name, path, engine):
    rows, lines = read(path), engine_lines(engine)
    most = max(r["free"] for r in rows)
    # the start's tidying takes nearly all free memory as huge pages and gives it back: the last such return
    tidy = next((i for i in range(len(rows) - 1, 0, -1) if rows[i]["free"] > 0.8 * most and any(r["free"] < 0.5 * most for r in rows[max(0, i - 12):i])
                 and all(r["free"] < rows[i]["free"] + 1 for r in rows[i:])), 0)
    while tidy + 1 < len(rows) and rows[tidy + 1]["free"] > rows[tidy]["free"] + 0.5:
        tidy += 1
    print(f"\n{name}: {clock(rows[0]['t'])} to {clock(rows[-1]['t'])} UTC, {len(rows)} readings")
    print(f"  {'tidied' if tidy else 'NO TIDYING SEEN, from'} at {clock(rows[tidy]['t'])}: {rows[tidy]['free']:.1f} GiB free, " + ", ".join(f"{g:.1f} in {n}" for g, (n, _, _) in zip(rows[tidy]["gib"], SIZES)))
    after = rows[tidy:]
    runs = stretches(after, lambda a, b: b["ms"] - a["ms"] >= 20 or b["moved"] - a["moved"] >= 64, 1.0)
    for a, b in runs:
        print(f"  Linux compacts {clock(a['t'])} to {clock(b['t'])}, {a['t'] - rows[tidy]['t']:5.1f} s after it: {b['ms'] - a['ms']:5d} ms, {b['moved'] - a['moved']:6.0f} MiB moved, "
              f"pieces below 2 MiB {a['gib'][3]:.2f} -> {b['gib'][3]:.2f} GiB")
    if not any(r["ms"] for r in rows):
        print("  (this log has no counters: compactions are not seen)")
    falls = [(a, b) for a, b in stretches(after, lambda a, b: a["free"] - b["free"] >= 0.25, 1.0) if a["free"] - b["free"] >= 2]
    print(f"  {'taken':26} {'GiB':>6} " + " ".join(f"{n:>8}" for n, _, _ in SIZES) + "   share below 2 MiB, compactions before it")
    for a, b in falls:
        took, by = a["free"] - b["free"], [x - y for x, y in zip(a["gib"], b["gib"])]
        before = sum(end["t"] <= a["t"] + 0.3 for _, end in runs)
        said = next((text for t, text in reversed(lines) if t <= a["t"]), "")
        print(f"  {clock(a['t'])} to {clock(b['t'])} {took:6.1f} " + " ".join(f"{g:8.1f}" for g in by) + f"   {100 * max(by[3], 0) / took:5.1f}%  {before}" + (f"   after: {said[:90]}" if said else ""))
    took, by = after[0]["free"] - after[-1]["free"], [x - y for x, y in zip(after[0]["gib"], after[-1]["gib"])]
    print(f"  {'all of the start':26} {took:6.1f} " + " ".join(f"{g:8.1f}" for g in by) + "   left: " + " ".join(f"{g:.1f}" for g in after[-1]["gib"]))


def two_readings(out):
    print(f"{'GiB':12} {'node':5} {'up since':20} | free before: " + " ".join(f"{n:>8}" for n, _, _ in SIZES) + " | taken: " + " ".join(f"{n:>8}" for n, _, _ in SIZES))
    for path in sorted(glob.glob(os.path.join(out, "*", "blocks.txt")), key=os.path.getmtime):
        boot, seen = os.path.basename(os.path.dirname(path)), {}
        for line in open(path):
            node, what, since, counts = re.match(r"(\S+): (before|\S+ serves).*?up since (\S+ \S+), .*?: ([\d ]+)", line).groups()
            n = [int(c) << o for o, c in enumerate(counts.split())]
            seen.setdefault(node, {})["before" if what == "before" else "serves"] = since, [sum(n[a:b]) / 16384 for _, a, b in SIZES]
        for node, of in sorted(seen.items()):
            if len(of) == 2:
                (since, a), (_, b) = of["before"], of["serves"]
                print(f"{boot:12} {node:5} {since:20} |              " + " ".join(f"{x:8.1f}" for x in a) + " |        " + " ".join(f"{x - y:8.1f}" for x, y in zip(a, b)))


if __name__ == "__main__":
    if glob.glob(os.path.join(sys.argv[1], "*", "blocks.txt")):
        two_readings(sys.argv[1])
    elif os.path.isdir(sys.argv[1]):
        for path in sorted(glob.glob(os.path.join(sys.argv[1], "memory", "dgx*.jsonl*"))):
            node = os.path.basename(path).split(".")[0]
            report(node, path, os.path.join(sys.argv[1], node + ".log"))
    else:
        report(os.path.basename(sys.argv[1]), sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
