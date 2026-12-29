#!/usr/bin/env python3
"""Where the pieces of experts read ahead during attention spend their time: pieces.py FILE.bin...

One line a layer, from the record that pieces.patch writes. Milliseconds. For the copies of the layer's attention:
issue to done on the GPU, done to seen by the CPU, and the longest calls that held the CPU."""
import struct
import sys

ENTRY = struct.Struct("=QIId")
TILE = 0  # STAGE_TILE in _reader.c


def load(path):
    data = open(path, "rb").read()
    base, = struct.unpack_from("=Q", data)
    return base, [(ns, chr(kind), a, v) for ns, kind, a, v in ENTRY.iter_unpack(data[8:8 + (len(data) - 8) // ENTRY.size * ENTRY.size])]


def spread(values):
    v = sorted(values)
    return f"{v[len(v) // 2]:6.1f} {v[-1]:6.1f}" if v else "     -      -"


for path in sys.argv[1:]:
    base, entries = load(path)
    # A mark's number counts all copies since the start: find how many came before this record.
    issued, small_copy, offset = [], [], None
    for ns, kind, a, v in entries:
        if kind == "C":
            issued.append(ns); small_copy.append(a >> 24 != TILE)
        elif kind == "M" and offset is None:
            offset = a - len(issued)
    done, seen, at = {}, {}, 0
    early = [ns - (base + v * 1e6) for ns, kind, a, v in entries if kind == "F" and v >= 0]
    shift = min(early, default=0)  # the two clocks drift; no copy is seen before it is done
    for ns, kind, a, v in entries:
        if kind == "F" and offset is not None:
            while at < min(a - offset, len(issued)):
                done[at], seen[at] = base + v * 1e6 + shift, ns
                at += 1
    print(f"\n{path}: {len(entries)} entries, {len(issued)} copies, clocks apart {shift / 1e6:.2f} ms")
    print("layer asked | attention polls | pieces sent, arrived, copied: at its start, at its end | issue to done, tiles: middle, longest | small copies | done to seen | "
          "longest calls: poll copy mark wait-order send, waits for the oldest mark | left")
    windows, now = [], None
    for i, (ns, kind, a, v) in enumerate(entries):
        if kind == "r":
            now = dict(layer=a, asked=v, r=ns, first=i)
        elif now and kind in "BE":
            now[kind], now["polls"] = ns, v
        elif now and kind == "X":
            now.update(left=a, waited=v, last=i); windows.append(now); now = None
    order = {i: n for n, i in enumerate(i for i, e in enumerate(entries) if e[1] == "C")}
    for w in windows:
        if "B" not in w or "E" not in w:
            continue
        part = [(i, *entries[i]) for i in range(w["first"], w["last"] + 1)]
        count = lambda kind, until: sum(k == kind and ns <= until for _, ns, k, a, v in part)
        mine = [order[i] for i, ns, k, a, v in part if k == "C" and ns <= w["E"]]
        small = [(done[n] - issued[n]) / 1e6 for n in mine if n in done and small_copy[n]]
        a = [(done[n] - issued[n]) / 1e6 for n in mine if n in done and not small_copy[n]]
        b = [(seen[n] - done[n]) / 1e6 for n in mine if n in done]
        longest = {k: max((v / 1e3 for _, ns, kind, _, v in part if kind == k and ns <= w["E"]), default=0) for k in "DCMWUY"}
        print(f"{w['layer']:4d} {w['asked']:5.0f} | {(w['E'] - w['B']) / 1e6:7.1f} {w['polls']:5.0f} | "
              + "  ".join(f"{count(k, w['B']):4d} {count(k, w['E']):4d}" for k in "SAC")
              + f" | {spread(a)} | {spread(small)} | {spread(b)} | " + " ".join(f"{longest[k]:6.2f}" for k in "DCMWUY") + f" | {w['left']:3d}")
