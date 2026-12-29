"""slots_got.py ENGINE_LOG FREE_BLOCKS.jsonl: the free memory by block size around the moment the expert slots had their memory.

The engine's log must be one of `docker logs --timestamps`. Every row is one reading of free_blocks_logger.py on 64 KiB pages.
"""

import datetime
import json
import sys

with open(sys.argv[1], errors="replace") as log:
    line = next((line for line in log if "while the loader held" in line), None)
if line is None:
    sys.exit("the log has no line that says what the slots got")
at = datetime.datetime.fromisoformat(line.split()[0][:26].rstrip("Z") + "+00:00").timestamp()
print(line.split("] ")[-1].strip())
print("seconds from that line, MemAvailable, free GiB in pieces below 2 MiB, 2 to 16 MiB, 32 to 256 MiB, 512 MiB")
last = None
with open(sys.argv[2]) as readings:
    for reading in map(json.loads, readings):
        if not -40 <= reading["t"] - at <= 10:
            continue
        orders = [sum(counts[order] for counts in reading["free"].values() if order < len(counts)) << order for order in range(14)]
        gib = [round(sum(orders[low:high]) / 16384, 1) for low, high in ((0, 5), (5, 9), (9, 13), (13, 14))]
        if gib != last:
            print(f"{reading['t'] - at:6.1f} {reading['kib']['MemAvailable'] / 2**20:6.1f}  ", *(f"{size:6.1f}" for size in gib))
        last = gib
