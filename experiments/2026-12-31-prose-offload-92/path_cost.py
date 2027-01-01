"""Summarize measured request steps with the instrumented reader, excluding warmup."""
from collections import Counter
import json
from pathlib import Path
import sys


def report(d):
    rows = json.loads((d / "sample.json").read_text())["rows"]
    assert len(rows) == 22
    out = {}
    log = d / ("unframed" if (d / "unframed").exists() else "sample") / "engine.txt"
    for line in log.open():
        if "EXPERT_READ_TRACE {" not in line:
            continue
        r = json.loads(line.split("EXPERT_READ_TRACE ", 1)[1])
        i = r["req"]
        if i <= 6:
            continue
        group = rows[i - 1]["group"]
        assert group in ("one-prose", "one-code")
        stats = out.setdefault(group, Counter())
        stats["steps"] += 1
        stats["width_" + str(r["width"])] += 1
        stats["step_wall_ns"] += r["wall_ns"]
        assert len(r["routes"]) == len(r["readers"]) == 40
        for (layer, count, absent, new), (view, trace) in zip(r["routes"], r["readers"], strict=True):
            assert layer == view
            label = "new" if new else "pending" if absent else "resident"
            stats[label + "_layers"] += 1
            stats["new_reads"] += new
            stats["missing"] += absent
            stats["choices"] += count
            for k in ("wait13_ns", "wait2_ns", "enqueue_ns"):
                stats[k] += trace[k]
    for name, stats in out.items():
        stats["drafts"], stats["verified"], stats["accepted"] = map(sum, zip(
            *[row["draft"] for row in rows if row["group"] == name], strict=True
        ))
        stats["step_ms"] = stats["step_wall_ns"] / stats["steps"] / 1e6
        stats["wait_s"] = (stats["wait13_ns"] + stats["wait2_ns"]) / 1e9
    return out


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), allow_nan=False))
