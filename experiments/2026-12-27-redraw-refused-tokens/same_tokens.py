#!/usr/bin/env python3
"""Token for token: the same prompts, seeds and constraints on two boots."""

import collections
import json
import sys


def replies(path):
    out = {}
    with open(path) as handle:
        for line in handle:
            r = json.loads(line)
            for stream, reply in enumerate(r["replies"]):
                key = (r["streams"], r["arm"], r["round"], stream)
                out[key] = reply.get("ids")
    return out


def main() -> None:
    one, two = replies(sys.argv[1]), replies(sys.argv[2])
    seen, same, tokens, first = (collections.Counter() for _ in range(4))
    for key in sorted(one.keys() & two.keys()):
        a, b = one[key], two[key]
        group = key[:2]
        seen[group] += 1
        same[group] += a == b
        tokens[group] += len(a or ())
        if a != b:
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f"x{key[0]} {key[1]} round {key[2]} stream {key[3]}: differ from token {at}")
    for group in sorted(seen):
        print(f"x{group[0]:<3}{group[1]:<22}{same[group]:>4} of {seen[group]:<4} replies equal"
              f" ({tokens[group]} tokens)")
    print(f"total: {sum(same.values())} of {sum(seen.values())}")


if __name__ == "__main__":
    main()
