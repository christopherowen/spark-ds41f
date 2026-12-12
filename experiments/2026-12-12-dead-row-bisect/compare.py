"""Compare complete rank traces for one diagnostic boot, rejecting partial data."""
from collections import Counter
from contextlib import ExitStack
from itertools import zip_longest
import json
import sys


def compare(streams):
    if len(streams) not in (3, 4):
        raise ValueError("Expected three triangle or four ring traces")
    ranks = list(range(len(streams)))
    totals = Counter()
    groups = Counter()
    arm = None
    for step, lines in enumerate(zip_longest(*streams), 1):
        if None in lines:
            raise ValueError(f"Incomplete trace at step {step}")
        rows = [json.loads(line) for line in lines]
        if [r.pop("rank") for r in rows] != ranks:
            raise ValueError(f"Expected ordered TP ranks {ranks} at step {step}")
        row = rows[0]
        if any(other != row for other in rows[1:]):
            raise ValueError(f"TP mismatch at step {step}")
        if len(row["admitted"]) != row["n"]:
            raise ValueError(f"Incorrect number of requests at step {step}")
        arm = arm or row["arm"]
        if row["step"] != step or row["arm"] != arm:
            raise ValueError(f"Unexpected step or arm at {step}")
        if row["cut"] and arm in ("host", "neither"):
            raise ValueError(f"Unexpected device cut at step {step}")
        groups[(row["path"], row["n"], row["prefill"], row["tau"])] += 1
        totals["steps"] += 1
        for a, v, c, k in zip(row["admitted"], row["verified"], row["copy_offered"],
                              row["committed"], strict=True):
            if not (0 <= v <= a and 0 <= k <= v + 1 and c >= 0):
                raise ValueError(f"Invalid count at step {step}")
            totals.update(admitted=a, verified=v, pruned=a-v, committed=k,
                          copy_requests=int(c > 0), copy_admitted=min(a, c),
                          copy_verified=min(v, c), copy_accepted=min(max(k-1, 0), c))
    if not totals["steps"]:
        raise ValueError("Empty trace")
    return arm, totals, groups


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit("compare.py RANK0 RANK1 RANK2 [RANK3]")
    with ExitStack() as stack:
        arm, totals, groups = compare([stack.enter_context(open(p)) for p in sys.argv[1:]])
    print(arm, dict(totals))
    for key, count in groups.items():
        print(key, count)
