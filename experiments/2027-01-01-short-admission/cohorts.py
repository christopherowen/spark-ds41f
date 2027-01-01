"""Short-repeat comparisons with one independent observation per boot."""

from bisect import bisect_left
import csv
import json
import math
from pathlib import Path
import statistics
import sys

home = Path(__file__).resolve().parent
sys.path.insert(0, str(home.parent / "2027-01-01-short-repeats"))
from compare_repeats import compare, paired, read


def board(path, start, end):
    """Bracket each endpoint using actual samples of the cumulative meter."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    times = [float(r["time"]) for r in rows]
    meter = [int(r["board_mj"]) / 1000 for r in rows]
    assert all(t < u for t, u in zip(times, times[1:]))
    assert all(x <= y for x, y in zip(meter, meter[1:]))

    def bracket(t):
        j = bisect_left(times, t)
        assert 0 < j < len(times)
        gap = times[j] - times[j - 1]
        assert gap < 0.6
        low, high = meter[j - 1 : j + 1]
        return low, low + (t - times[j - 1]) / gap * (high - low), high

    a, b = bracket(start), bracket(end)
    return b[0] - a[2], b[1] - a[1], b[2] - a[0]


def details(root, name, result):
    folder = root / "startup" / name
    samples = read(folder / "replay.json")["samples"]
    batches = [json.loads(line) for line in (folder / "replay.jsonl").read_text().splitlines()]
    loops = [s for s in batches if s["label"].startswith("loop-")]
    assert [s["label"] for s in loops] == [f"loop-{i}" for i in range(6)]
    assert all(not s["scored"] and s["width"] == s["count"] == 4 for s in loops)
    groups = [samples[s["label"]] for s in loops]
    rows = [r for s in loops for r in s["batch"]["requests"]]
    assert len(rows) == 576 and all(r["cached"] == 228 for r in rows)
    first, last = loops[0]["start"], loops[-1]["end"]
    boards = sorted((root / "power" / name).glob("*.csv"))
    assert len(boards) == 4
    energy = [sum(vals) for vals in zip(*(board(p, first, last) for p in boards))]
    result["loops"] = [
        dict(first_four_count=g["first_fours"], mean_ms=g["mean_ms"],
             finish_ms=g["finish_ms"], groups=g["arrivals"]["5"])
        for g in groups
    ]
    arrivals = {gap: 4 * sum(g["arrivals"][gap].get("4", 0) for g in groups)
                for gap in ("2", "5", "10")}
    result["in_fours_by_gap_ms"] = arrivals
    timing = result["timing"]["loop"]
    assert arrivals["5"] == timing["in_fours"]
    timing["complete_loops"] = sum(g["first_fours"] == 24 for g in groups)
    elapsed = sorted(1000 * r["elapsed_s"] for r in rows)
    timing["finish_p99_ms"] = elapsed[math.ceil(0.99 * len(elapsed)) - 1]
    timing["elapsed_s"] = last - first
    timing["board_j"] = energy[1]
    result["energy_bracket_j"] = energy[::2]
    single = next(s for s in batches if s["label"] == "single")
    ttft = [r["ttft_s"] * 1000 for r in single["batch"]["requests"]]
    assert len(ttft) == 96
    result["timing"]["single"].update(first_ms=ttft[0], rest_ms=statistics.mean(ttft[1:]))


def report(root):
    data = compare(root, "boots")
    assert not data["pending"]
    runs = data["runs"]
    for name, result in runs.items():
        details(root, name, result)
    arms = [[r["timing"] for r in runs.values() if r["arm"] == key]
            for key in ("base2048", "collect2048")]
    assert all(len(arm) == 2 for arm in arms)
    data["deltas"] = {
        group: {m: paired(*[[s[group][m] for s in arm] for arm in arms])
                for m in arms[0][0][group]}
        for group in arms[0][0]
    }
    return data


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
