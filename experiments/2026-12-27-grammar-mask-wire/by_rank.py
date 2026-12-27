#!/usr/bin/env python3
"""When each rank samples, by the rate of the engine's queue.

by_rank.py BOOT.jsonl HEAD.probe.jsonl RANK.probe.jsonl...  For the steps analyze.py counts (every
stream decodes, no prefill): the median of each rank's sampling time on its GPU, and how much later
than the head it launched it. Launch times are host clocks; the nodes' clocks agree to 1 to 3 ms.
"""

import bisect
import collections
import json
import statistics as st
import sys


def rows_of(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    rounds = rows_of(sys.argv[1])
    ranks = [sorted(rows_of(p), key=lambda r: r["t"]) for p in sys.argv[2:]]
    times = [[s["t"] for s in steps] for steps in ranks]
    sample, late = (collections.defaultdict(lambda: [[] for _ in ranks]) for _ in range(2))
    for rnd in rounds:
        key = (rnd["streams"], rnd["arm"], rnd["label"].rsplit("-", 1)[1])
        lo, hi = bisect.bisect(times[0], rnd["start"]), bisect.bisect(times[0], rnd["end"])
        for step in ranks[0][lo:hi]:
            if step["reqs"] != rnd["streams"] or step["prefill"] or not step["drafts"]:
                continue
            for i, steps in enumerate(ranks):
                at = bisect.bisect(times[i], step["t"] - 0.02)
                near = [s for s in steps[at : at + 3] if s["rows"] == step["rows"]]
                if near:
                    sample[key][i].append(near[0]["sample_ms"])
                    late[key][i].append(1000 * (near[0]["t"] - step["t"]))
    for key in sorted(sample):
        print(f"x{key[0]:<3}{key[1]:<22}{key[2]:<10} sampling p50"
              + "".join(f"{st.median(v):7.2f}" for v in sample[key])
              + "   launched after the head, ms" + "".join(f"{st.median(v):7.1f}" for v in late[key][1:]))


if __name__ == "__main__":
    main()
