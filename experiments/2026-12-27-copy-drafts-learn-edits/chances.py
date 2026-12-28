#!/usr/bin/env python3
"""How often a learner's draft is right, by the bytes agreed in a row before it (learner.TRUST).

  chances.py TOKENIZER DATA
"""
import json
import sys
from collections import defaultdict
from multiprocessing import Pool

import replay


def one(args):
    line, tokenizer = args
    conv = json.loads(line)
    tok, table = replay.tokenizer(tokenizer)
    ids = conv["ids"]
    hist = replay.History(ids)
    offs, blob, seen = [0], bytearray(), []
    for i in ids:
        blob += table[i]
        offs.append(len(blob))
    for n, (a, b) in enumerate(conv["turns"]):
        if b - a > 1:
            d = replay.Drafter(hist, a, b, replay.MODEL, f"{conv['id']}/{n}/0", [replay.MODEL["level"]] * (b - a))
            out = defaultdict(lambda: defaultdict(float))
            replay.walk(hist, offs, blob, None, replay.encoder(tok), a, b, d, replay.Arm("a", "wnpf"), replay.Shape("ring"),
                        lambda p: "x", True, out, replay.MODEL["late"], None, seen)
    return seen


def main():
    tokenizer, data = sys.argv[1:3]
    count = defaultdict(lambda: [0, 0, 0, 0])
    with Pool(18) as pool:
        for seen in pool.imap_unordered(one, ((line, tokenizer) for line in open(data))):
            for solid, _, trial, diff, _, _, _, _, ok, right, _ in seen:
                c = count["in a difference" if diff else next(k for k in (48, 32, 24, 16, 8, 0) if solid >= k)]
                for k, x in enumerate((1, ok > 0, min(ok, 5), right)):
                    c[k] += x
    print("agreed bytes      drafts  first right  right of five  DSpark, right of five")
    for k, (n, first, five, dspark) in sorted(count.items(), key=str):
        print(f"{k!s:16} {n:7} {first / n:12.3f} {five / n:14.2f} {dspark / n:12.2f}")


if __name__ == "__main__":
    main()
