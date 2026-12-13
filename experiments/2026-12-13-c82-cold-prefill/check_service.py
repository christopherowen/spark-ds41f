"""Verify score equivalence and reproduce reported rates from two separate boots."""
import json
from pathlib import Path
import math
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
REV = "9a760d2e4400957d80eeb67e1fec934645e0eb25"
LENGTHS = (2048, 32768, 65536, 131072)


def pair(values):
    assert len(values) == 2
    return round(mean(values), 3), round(12.7062 * stdev(values) / math.sqrt(2), 3)


def rates(row):
    return [row["points"][str(n)]["prefill_tps"]["mean"] for n in LENGTHS]


def check_bench(row, revision=REV, *, bands=None):
    assert row["commit"] == revision
    if revision == REV:
        assert row["fail"]
    assert row["quality"] == 5 and not row["disc"]
    assert row["thermal_ms"] == [0] * 4
    assert len(row["memory"]) == 4 and all(
        v["swap_growth_gib"] == 0 and v["min_available_gib"] > 0 for v in row["memory"])
    assert len(row["exact"]) == 18 and row["exact"][-1] == "advanced hits 18 errors 0"
    assert all(line.endswith("control True True True True") and "False" not in line
               for line in row["exact"][:-1])
    for n in map(str, LENGTHS):
        point = row["points"][n]
        assert point["failed_requests"] == 0
        assert point["prefill_tps"]["n"] == len(row["samples"][n]) == 3
        assert all(t > 0 for t in row["samples"][n])
    prefix = row["prefix"]
    assert prefix["warm_ttft_s"]["n"] == 6 and len(prefix["runs"]) == 3
    assert all(r["ok"] and r["warm_hit_rate"] > 0.99 for r in prefix["runs"])
    warms = [v for r in prefix["runs"] for v in r["warm_ttft_s"]]
    assert len(warms) == 6 and abs(mean(warms) - prefix["warm_ttft_s"]["mean"]) < 0.00055
    if bands is None:
        bands = Path(row["profile"]).stem in ("bands", "longbands", "stack")
    assert len(row["fired"]) == 4
    for hit in row["fired"]:
        if callable(bands):
            bands(hit)
        elif bands:
            assert len(hit) == 1 and hit[0].endswith(" columns=1280")
        else:
            assert not hit


def check_range(run, reference, revision=REV):
    assert run["commit"] == revision
    for name in ("sizes", "seed_digest", "seed_length"):
        assert run[name] == reference[name]
    assert len(run["requests"]) == 33 and len(run["memory_kib"]) == 4
    for a, b in zip(run["requests"], reference["requests"], strict=True):
        assert (a["kind"], a["n"], a["score"]) == (b["kind"], b["n"], b["score"])
        assert min(a["prefill"], a["ttft"], a["wall"]) > 0


def main():
    target_file = ROOT.parents[1] / "manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json"
    target = json.loads(target_file.read_text())
    assert target["workload"]["prefill_sizes"] == list(LENGTHS)
    assert target["identity"]["sonar"]["revision"] == "d430736ed3af6821bf131b711add441b155a8d68"
    reference = target["suites"]["prefill"]["points"]
    base = json.loads((ROOT / "lengths.json").read_text())
    before = [run for run in base if run["boot"].startswith("spanB")]
    assert len(before) == 2
    all_runs = json.loads((ROOT / "service_comparison.json").read_text())
    assert set(all_runs) == {"band", "long", "ahead", "stack"}
    assert len({b["started"] for g in all_runs.values() for b in g["nominal"]}) == 8
    for arm, runs in all_runs.items():
        bench = runs["nominal"]
        spans = runs["range"]
        assert len(set(b["started"] for b in bench)) == len(bench) == len(spans) == 2
        assert [x["boot"] for x in spans] == [arm + "1", arm + "2"]
        profile = {"band": "bands", "long": "longbands"}.get(arm, arm)
        assert all(Path(b["profile"]).stem == profile for b in bench)
        print(arm, "nominal", len(bench), "range", len(spans))
        for b in bench:
            check_bench(b)
        for span in spans:
            check_range(span, before[0])
        if len(bench) == 2:
            for n, values in zip(LENGTHS, zip(*(rates(b) for b in bench))):
                expected = reference[str(n)]["prefill_tps"]["mean"]
                gap = 100 * (mean(values)/expected - 1)
                print("prompt rate", n, pair(values), "1209", expected, "gap %", round(gap, 3))
            for kind in ("cold", "warm"):
                print(kind, "ms", pair([b["prefix"][kind + "_ttft_s"]["mean"] * 1000 for b in bench]))
        if len(spans) == 2:
            for i, n in enumerate(before[0]["sizes"], start=2):
                new = [s["requests"][i]["ttft"] for s in spans]
                old = [s["requests"][i]["ttft"] for s in before]
                print("exact", n, round(mean(new), 2), "difference ms",
                      pair([t - u for t, u in zip(new, old)]))


if __name__ == "__main__":
    main()
