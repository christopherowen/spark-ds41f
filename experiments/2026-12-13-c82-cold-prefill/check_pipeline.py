"""Audit isolated GPU runs without model inputs, credentials or per-host logs."""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def report(rows):
    for name in rows[0]["med"]:
        if name == "base":
            continue
        change = [100 * (r["med"][name] / r["med"]["base"] - 1) for r in rows]
        print(f"  {name} faster in {sum(c < 0 for c in change)}/{len(change)} "
              f"median {statistics.median(change):+.2f}%")
    if "before" in rows[0]:
        print("  work",
              round(statistics.median(100 * (r["after"]/r["before"] - 1) for r in rows), 2))


def check(case, expected, run):
    rows = run["data"]
    assert run["done"] and not run["errors"] and len(rows) == expected, case
    print(case, len(rows), "peak MiB", round(max(r["peak"] for r in rows)/2**20, 2))
    for r in rows:
        assert r["exact"] and r["peak"] > 0
        assert set(r["us"]) == set(r["med"]) and "base" in r["med"]
        for k, us in r["us"].items():
            assert len(us) == 10 and min(us) > 0
            assert abs(statistics.median(us) - r["med"][k]) < 0.00501
        if "before" in r:
            assert r["routes"] <= r["after"] <= r["before"]
            assert sum(int(k) * v for k, v in r["hist"].items()) == r["after"]
    report(rows)
    for label, group in [
        ("96 experts, 1536..3072", [r for r in rows if r.get("active") == 96
                                   and 1536 <= r["rows"] <= 3072]),
        ("8192+", [r for r in rows if r["rows"] >= 8192]),
        ("dense", [r for r in rows if r.get("publish") is False]),
        ("candidate source", [r for r in rows if r.get("publish") is True]),
    ]:
        if group:
            print(" ", label)
            report(group)


def run():
    trials = {}
    for path in ("experts", "exchanges", "lookahead", "shortlist"):
        trials.update(json.loads((ROOT / (path + ".json")).read_text()))
    for case, n in {"mx1":34, "mxg":34, "ov1":18, "bl1":42, "bn2":34, "ov2":19, "bl2":44, "ovi":27}.items():
        check(case, n, trials[case])
    failed = trials["bn1"]
    assert not failed["done"] and failed["errors"] and len(failed["data"]) == 1
    for r in trials["ovi"]["data"]:
        assert set(r["us"]) == {"base", "ahead"}
    print("All recorded kernel runs accounted for.")


if __name__ == "__main__":
    run()
