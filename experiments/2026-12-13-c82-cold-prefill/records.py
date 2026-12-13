"""Track prior bests separately at every TP4 point. Never average across lengths."""
import argparse
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP, getcontext
import json
from statistics import mean

from check_service import ROOT, LENGTHS, check_range
from standings import FILES, SOURCE, extract, results

CURRENT = "coverage"
KEYS = (*map(str, LENGTHS), "cold", "warm")
SONAR = "d430736ed3af6821bf131b711add441b155a8d68"


def load(path):
    return json.loads(path.read_text(), parse_float=Decimal)


def releases():
    for name, path in (("1126", SOURCE.with_name("2026-11-26-spark-ds41f-1126-tp4.json")),
                       ("1209", SOURCE)):
        run = load(path)
        assert run["identity"]["sonar"]["revision"] == SONAR
        assert len(run["identity"]["nodes"]) == 4
        w = run["workload"]
        assert (w["seed"], w["prefill_text"], w["prefill_repeats"]) == (0, "filler", 3)
        assert w["prefill_sizes"] == list(LENGTHS) and w["prefix_tokens"] == 32768
        suites = run["suites"]
        assert suites["quality"]["passed"] == 5
        points = suites["prefill"]["points"]
        assert all(p["prefill_tps"]["n"] == 3 and not p["failed_requests"]
                   for p in points.values())
        yield name, dict(zip(KEYS, extract(points, suites["prefix"]), strict=True))


def metrics(row):
    assert (row["sonar"], row["ranks"], row["seed"], row["kind"]) == (SONAR, 4, 0, "filler")
    assert row["prefix_tokens"] == 32768 and not row["discarded"]
    scores = {}
    if row["successes"]:
        assert row["successes"] == 3
        scores.update({key: row[key] * 1000 for key in ("cold", "warm")})
    if row["repeats"] == 3:
        for key, (rate, count, failed) in row["prefill"].items():
            assert key in KEYS and count == 3 and not failed and rate > 0
            scores[key] = rate
    return scores


def nominal(groups):
    history = load(ROOT / "history.json")
    by_start = {row["started"]: row for row in history}
    assert len(history) == len(by_start) == len({row["name"] for row in history})
    assert len(history) >= 76
    for name, group in groups.items():
        for b in group["nominal"]:
            row = by_start[b["started"]]
            assert (b["profile"], b["commit"]) == (row["profile"], row["revision"])
            assert row["quality"] == 5
            assert metrics(row) == dict(zip(KEYS, extract(b["points"], b["prefix"]), strict=True))
    current = [by_start[b["started"]] for b in groups[CURRENT]["nominal"]]
    cutoff = min(b["started"] for b in current)
    singles = dict(releases())
    repeated = defaultdict(list)
    for row in history:
        if row in current:
            continue
        assert row["started"] < cutoff, row["name"]
        scores = metrics(row)
        if not scores:
            continue
        singles[row["name"]] = scores
        # A diagnostic schedule can switch policies on each request. Never
        # group those screens by the shared profile printed by the server.
        if row["quality"] == 5:
            repeated[row["revision"], row["profile"]].append(row["name"])
    paired = {}
    for names in repeated.values():
        for key in KEYS:
            eligible = [name for name in names if key in singles[name]]
            if len(eligible) >= 2:
                paired.setdefault("/".join(eligible), {})[key] = mean(
                    singles[name][key] for name in eligible)
    return singles, paired, [metrics(row) for row in current]


def sweeps(groups):
    controls = defaultdict(list)
    for sweep in load(ROOT / "lengths.json"):
        controls[sweep["boot"][:-1]].append(sweep)
    for name, group in groups.items():
        controls[name] = group["range"]
    current = controls.pop(CURRENT)
    reference = current[0]

    def values(run):
        check_range(run, reference, run["commit"])
        samples = [r for r in run["requests"] if r["kind"] == "range"]
        assert [r["n"] for r in samples] == reference["sizes"]
        return {r["n"]: r["ttft"] for r in samples}

    singles, paired = {}, {}
    for name, runs in controls.items():
        assert len(runs) == 2
        for run in runs:
            assert run["boot"] not in singles
            singles[run["boot"]] = values(run)
        paired[name] = {n: mean(singles[r["boot"]][n] for r in runs)
                        for n in reference["sizes"]}
    return singles, paired, [values(r) for r in current]


def table(singles, paired, current):
    print("| Measure | Earlier boot or release | Best | Earlier pair | Best mean | "
          "Current mean | Δ vs best | Δ vs pair | Boots matching best |")
    print("|---|---|---:|---|---:|---:|---:|---:|---:|")
    a, b = current
    assert a.keys() == b.keys()
    hits = 0
    order = KEYS if "warm" in a else a.keys()
    for key in order:
        rate = key in KEYS[:-2]
        if rate:
            label = f"{int(key)//1024}K tok/s"
        elif key in ("cold", "warm"):
            label = key.capitalize() + " prefix ms"
        else:
            label = "1 token, ms" if key == 1 else f"{key:,} tokens, ms"

        def best(rows):
            values = {name: v[key] for name, v in rows.items() if key in v}
            score = (max if rate else min)(values.values())
            return ", ".join(name for name, x in values.items() if x == score), score

        first, record = best(singles)
        prior, typical = best(paired)
        avg = mean([a[key], b[key]])
        won = sum((x >= record if rate else x <= record) for x in (a[key], b[key]))
        hits += won == 2

        def delta(ref):
            return f"{100 * (avg / ref - 1):+.2f}%" if rate else f"{avg-ref:+,.3f}"

        print(f"| {label} | {first} | {record:,.3f} | {prior} | {typical:,.3f} | "
              f"{avg:,.3f} | {delta(record)} | {delta(typical)} | {won}/2 |")
    print(f"\nBoth boots matched or beat the earlier best on {hits} of {len(a)} measures.")
    return hits == len(a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-all", action="store_true", help="exit 1 for any missed best")
    args = parser.parse_args()
    getcontext().rounding = ROUND_HALF_UP
    # Checks score identity, matched prompt lengths and every prefill rate.
    validated = {name for name, _, _ in results()}
    groups = {}
    for filename in FILES:
        groups.update(load(ROOT / (filename + ".json")))
    assert groups.keys() == validated - {"1209"}
    ok = table(*nominal(groups))
    print()
    exact_ok = table(*sweeps(groups))
    if args.require_all and not (ok and exact_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
