"""The GPU half of screen.sh: holds one Spark's tables in the display's reserve and compares every word when asked.

It answers the files /talk/ask.N (one word: free, take, check, drop, end) with /talk/answer.N.
"""

import json
import os
import sys
import time

import torch

import reserve
from spark_ds41.worker import display_carveout as code

CHUNK = 16 << 20
flush = None


def pattern(first, count, seed):
    words = torch.arange(first, first + count, dtype=torch.int64, device="cuda")
    return ((words * 2654435761 + seed * 40503) & 0xFFFFFFFF).sub_(1 << 31).to(torch.int32)


def words(table):
    return table.view(torch.uint8).reshape(-1).view(torch.int32)


def check(held):
    """Words that differ from the pattern, per table: read from memory, the GPU's cache is overwritten first."""
    flush.add_(1)
    torch.cuda.synchronize()
    out = {}
    for seed, (name, (table, _)) in enumerate(held.items()):
        data, wrong, first = words(table), 0, None
        for at in range(0, data.numel(), CHUNK):
            part = data[at : at + CHUNK]
            differs = part != pattern(at, part.numel(), seed)
            count = int(differs.sum())
            if count and first is None:
                first = (at + int(differs.nonzero()[0])) * 4
            wrong += count
        out[name] = {"words": data.numel(), "changed": wrong, "first at byte": first}
    return out


def main():
    global flush
    code._REQUIRED = True
    code._rm_alloc = reserve.recorded
    torch.cuda.init()
    flush = torch.zeros(256 << 20, dtype=torch.uint8, device="cuda")
    held, number = {}, 0
    print("ready", flush=True)
    while True:
        ask = f"/talk/ask.{number}"
        if not os.path.exists(ask):
            time.sleep(0.02)
            continue
        what, answer = open(ask).read().strip(), {}
        if what == "free":
            answer["free"] = reserve.show("free")
        elif what == "take":
            reserve.blocks.clear()
            held = reserve.tables(code)
            for seed, (table, _) in enumerate(held.values()):
                data = words(table)
                for at in range(0, data.numel(), CHUNK):
                    part = data[at : at + CHUNK]
                    part.copy_(pattern(at, part.numel(), seed))
            torch.cuda.synchronize()
            # All blocks asked for since the start, those given back included; "free" shows what is left.
            answer["asked for"] = list(reserve.blocks)
            answer["tables"] = {
                name: [[p.nbytes >> 20, p.reserve] for p in buffer.pieces] for name, (_, buffer) in held.items()
            }
        elif what == "check":
            answer = check(held)
        elif what in ("drop", "end"):
            held.clear()
            for carveout in list(code._carveouts):
                carveout.close()
            code._carveouts.clear()
        with open(f"/talk/answer.{number}.part", "w") as f:
            json.dump(answer, f)
        os.rename(f"/talk/answer.{number}.part", f"/talk/answer.{number}")
        if what == "end":
            return
        number += 1


if __name__ == "__main__":
    sys.exit(main())
