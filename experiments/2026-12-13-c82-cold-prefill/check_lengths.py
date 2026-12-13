"""Audit exact cold prompts, rank-agreed route counts and paired TTFT changes."""
import argparse
import json
from pathlib import Path
from statistics import mean

from range_exact import SIZES

ROOT = Path(__file__).parent
LABELS = ["spanA1", "spanB1", "spanB2", "spanA2"]
REV1 = "8bb57eb1a1a4b39d5048769d0cfef05f0ae5ebb7"
REV2 = "3731c63712edb82dcc7a522a8a11fcbca60bbc05"
IMAGE = "sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a"


def read_boot(folder, label):
    """Extract the same anonymized evidence from the original client and rank logs."""
    lines = (folder / f"{label}.range").read_text().splitlines()
    result = json.loads(lines[0])
    assert result["boot"] == label, (label, result["boot"])
    result["requests"] = []
    for line in lines[1:]:
        data = json.loads(line)
        assert data["count"] == data["variants"] == 1, (label, data["prompt"])
        result["requests"].append(dict(
            kind=data["kind"], n=data["prompt"], score=data["score"],
            wall=data["elapsed"], ttft=data["mean_ms"]["time_to_first_token_seconds"],
            prefill=data["mean_ms"]["request_prefill_time_seconds"],
        ))
    result["memory_kib"] = {}
    for rank in range(1, 5):
        snapshot = (folder / f"{label}.dgx{rank}").read_text().splitlines()
        assert snapshot[0] == result["commit"], (label, rank, snapshot[0])
        assert snapshot[1] == f"{IMAGE} true", (label, rank, snapshot[1])
        result["memory_kib"][str(rank)] = {
            name[:-1]: int(kib) for name, kib, unit in map(str.split, snapshot[3:])
            if name in ("MemAvailable:", "SwapFree:") and unit == "kB"
        }
        lines = (folder / f"{label}-dgx{rank}.routes").read_text().splitlines()
        trace = [[int(v) for v in line.split()] for line in lines]
        if rank == 1:
            result["routes"] = trace
        assert result["routes"] == trace, (label, rank, "route mismatch")
    return result


def totals(rows):
    return (sum(r[3] for r in rows), sum(r[4] for r in rows),
            sum(r[2] * r[4] for r in rows))


def inspect(runs):
    ref = runs[0]
    inputs = ref["sizes"]
    assert inputs == sorted(set(inputs)) and (inputs[0], inputs[-1] + 1) == (1, 1 << 20)
    assert tuple(inputs) == SIZES and [r["boot"] for r in runs] == LABELS
    assert ref["seed_digest"] == "5d8fbca630b383e05008dd81cc451a75f1147527d7a551821bba62d2a963dab9"
    assert ref["seed_length"] == 4102
    assert [r["commit"] for r in runs] == [REV1, REV1, REV2, REV2]
    expected = [("warmup", 2560), ("warmup", 2048)] + [("range", n) for n in inputs]
    for run in runs:
        assert run["seed_digest"] == ref["seed_digest"]
        assert run["seed_length"] == ref["seed_length"] and run["sizes"] == inputs
        assert [(x["kind"], x["n"]) for x in run["requests"]] == expected
        assert set(run["memory_kib"]) == {"1", "2", "3", "4"}
        for entry in run["memory_kib"].values():
            assert entry["MemAvailable"] > 0 and entry["SwapFree"] >= 0
        scores = {}
        for x, y in zip(run["requests"], ref["requests"]):
            assert min(x["prefill"], x["ttft"], x["wall"]) > 0
            assert len(x["score"]) == 64 and x["score"] == y["score"], (
                run["boot"], x["kind"], x["n"], x["score"], y["score"]
            )
            previous = scores.setdefault(x["n"], x["score"])
            assert previous == x["score"], (run["boot"], x["n"], "warmup mismatch")
        trace = run["routes"]
        assert [x[0] for x in trace] == list(range(40))
        assert trace[:21] == ref["routes"][:21] and trace[36:] == ref["routes"][36:]
        assert totals(trace[:20]) == (307200, 6095, 390080)
        pruned = run["boot"] in ("spanB1", "spanB2")
        for old, row in zip(ref["routes"], trace):
            layer, rows, height, routes, tiles, experts = row
            assert old[:3] == row[:3] and old[3] == rows * 6
            omitted = 128 if pruned and 21 <= layer <= 35 else 0
            assert routes == (rows - omitted) * 6
            assert 0 < experts <= tiles <= old[4] and tiles * height >= routes
        work = totals(trace[20:])
        assert work == ((149760, 4536, 189184) if pruned else (161280, 4887, 201696))
        print(run["boot"], "decoder routes, tiles, padded rows", *work)
    assert runs[0]["routes"] == runs[3]["routes"]
    assert runs[1]["routes"] == runs[2]["routes"]
    print("input, control and pruned TTFT ms, paired change and 95% half-width ms")
    for i, n in enumerate(inputs, 2):
        a, b, c, d = [r["requests"][i]["ttft"] for r in runs]
        first, second = b - a, c - d
        # Student t(1), two-sided, n=2 paired differences. Descriptive only.
        half = 12.706204736 * abs(first - second) / 2
        print(n, round(mean([a, d]), 3), round(mean([b, c]), 3),
              round(mean([first, second]), 3), round(half, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Also compare the original four boot logs")
    args = parser.parse_args()
    saved = json.loads((ROOT / "lengths.json").read_text())
    inspect(saved)
    if args.raw:
        for record in saved:
            label = record["boot"]
            assert read_boot(args.raw, label) == record, (label, "raw evidence changed")
        print("Original request logs, rank traces and memory snapshots matched")
