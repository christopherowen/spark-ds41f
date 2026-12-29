"""what_moved.py FREE-BLOCKS.jsonl[.gz] FROM TO [ALL]: between two moments (HH:MM:SS UTC) of a log with counters, per reading:

free GiB in blocks below 2 MiB / 2 to 16 / from 32 MiB, for programs' memory (Movable) and for the kernel and the driver (Unmovable);
programs' memory and page cache in GiB; and, as changes since the reading before, in MiB where they are pages: pages moved
(pgmigrate_success), looked at by compaction, taken back by reclaim, and the processor time of kcompactd and kswapd in ms.
With ALL, every counter that changed over the whole time at the end.
"""
import datetime
import gzip
import json
import sys

path, begin, end = sys.argv[1:4]
rows = [json.loads(line) for line in (gzip.open if path.endswith(".gz") else open)(path, "rt") if line.strip()]
day = datetime.datetime.fromtimestamp(rows[-1]["t"], datetime.timezone.utc).date()
low, high = (datetime.datetime.combine(day, datetime.time.fromisoformat(at), datetime.timezone.utc).timestamp() for at in (begin, end))
rows = [row for row in rows if low <= row["t"] <= high and "vm" in row]
MIB = 1 / 16


def sizes(row, kind):
    counts = [0] * 14
    for name, found in row["free"].items():
        if name.endswith("/" + kind):
            counts = [a + b for a, b in zip(counts, found)]
    gib = [(n << order) / 16384 for order, n in enumerate(counts)]
    return f"{sum(gib[:5]):6.2f}{sum(gib[5:9]):7.2f}{sum(gib[9:]):7.2f}"


def total(row, *starts):
    return sum(value for name, value in row["vm"].items() if name.startswith(starts))


print(f"{'UTC':>11s} |{'programs: <2':>13s}{'2-16':>6s}{'>=32':>7s}|{'driver: <2':>9s}{'2-16':>6s}{'>=32':>7s}| {'anon':>5s}{'cache':>6s}{'free':>7s}|"
      f"{'moved':>7s}{'scanned':>9s}{'reclaim':>8s}{'freed':>8s}{'taken':>8s}|{'kcomp':>6s}{'kswap':>6s}{'stall':>6s}{'wake':>5s}")
for old, row in zip(rows, rows[1:]):
    change = lambda *starts: total(row, *starts) - total(old, *starts)
    ticks = [10 * (row["ticks"].get(name, 0) - old["ticks"].get(name, 0)) for name in ("kcompactd0", "kswapd0")]
    at = datetime.datetime.fromtimestamp(row["t"], datetime.timezone.utc).strftime("%H:%M:%S.%f")[:11]
    print(f"{at:>11s} |{sizes(row, 'Movable')}|{sizes(row, 'Unmovable')}| {row['kib']['AnonPages'] / 2**20:5.2f}{row['kib']['Cached'] / 2**20:6.2f}"
          f"{row['kib']['MemFree'] / 2**20:7.2f}|{change('pgmigrate_success') * MIB:7.0f}{change('compact_migrate_scanned') * MIB:9.0f}"
          f"{change('pgsteal_kswapd', 'pgsteal_direct') * MIB:8.0f}{change('pgfree') * MIB:8.0f}{change('pgalloc_') * MIB:8.0f}|{ticks[0]:6d}{ticks[1]:6d}"
          f"{change('compact_stall'):6d}{change('compact_daemon_wake'):5d}")
if len(sys.argv) > 4:
    for name, value in rows[-1]["vm"].items():
        if value != rows[0]["vm"].get(name):
            print(f"  {name:36s}{value - rows[0]['vm'][name]:14d}")
