#!/usr/bin/env python3
"""How long copies take outside attention: when.py FILE.bin. A copy counts by what the prompt did when it was issued."""
import struct
import sys

ENTRY = struct.Struct("=QIId")
data = open(sys.argv[1], "rb").read()
base, = struct.unpack_from("=Q", data)
entries = [(ns, chr(k), a, v) for ns, k, a, v in ENTRY.iter_unpack(data[8:8 + (len(data) - 8) // ENTRY.size * ENTRY.size])]
issued, offset = [], None
inside, since = False, 0
for ns, kind, a, v in entries:
    if kind in "BE":
        inside, since = kind == "B", ns
    elif kind == "C":
        issued.append((ns, inside, (ns - since) / 1e6))
    elif kind == "M" and offset is None:
        offset = a - len(issued)
at, rows, shift = 0, {}, min((ns - (base + v * 1e6) for ns, k, a, v in entries if k == "F" and v >= 0), default=0)
for ns, kind, a, v in entries:
    if kind == "F" and offset is not None:
        while at < min(a - offset, len(issued)):
            start, was_inside, after = issued[at]
            key = ("attention" if was_inside else "after it", min(9, int(after // 20)) if not was_inside else 0)
            rows.setdefault(key, []).append((base + v * 1e6 + shift - start) / 1e6)
            at += 1
print(f"{sys.argv[1]}: copies, and the ms from issue to done")
for key, took in sorted(rows.items()):
    took.sort()
    label = key[0] if key[0] == "attention" else f"after it, {key[1] * 20} ms and more" if key[1] == 9 else f"after it, {key[1] * 20} to {key[1] * 20 + 20} ms"
    print(f"{label:32} {len(took):7}   " + "  ".join(f"{q}%: {took[min(len(took) - 1, len(took) * q // 100)]:6.1f}" for q in (10, 50, 90, 100)))
