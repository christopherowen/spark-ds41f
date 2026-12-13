"""Audit the two boots with both short columns and long expert tiles."""
from statistics import mean
import json
from pathlib import Path

from check_service import ROOT, LENGTHS, check_bench, check_range, rates, pair

REV = "e9a83bd0675254d19a19f76191e6585eb3abcfa9"


def main():
    source = ROOT.parents[1] / "manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json"
    target = json.loads(source.read_text())
    assert target["workload"]["prefill_sizes"] == list(LENGTHS)
    assert target["identity"]["sonar"]["revision"] == "d430736ed3af6821bf131b711add441b155a8d68"
    old = json.loads((ROOT / "service_comparison.json").read_text())["band"]
    runs = json.loads((ROOT / "reuse_service.json").read_text())["reuse"]
    boots, spans = runs["nominal"], runs["range"]
    assert len({b["started"] for b in boots}) == len(boots) == len(spans) == 2
    for i, (b, s) in enumerate(zip(boots, spans)):
        assert Path(b["profile"]).stem == "reuse" and s["boot"] == f"reuse{i+1}"
        check_bench(b, REV, bands=True)
        assert all(m.startswith("FAIL: regression: ") for m in b["fail"]), b["fail"]
        assert len(b["tall"]) == 4
        for hit in b["tall"]:
            line, = hit
            assert line.startswith("rows=") and int(line.split("=")[1]) >= 8192
        for ref in old["range"]:
            check_range(s, ref, REV)
        print(s["boot"], b["fail"], min(m["min_available_gib"] for m in b["memory"]))
    for n, values, short in zip(LENGTHS, zip(*(rates(b) for b in boots)),
                               zip(*(rates(b) for b in old["nominal"]))):
        expected = target["suites"]["prefill"]["points"][str(n)]["prefill_tps"]["mean"]
        print(n, "tok/s, 95% half-width", pair(values), "1209", expected, "gap %",
              round(100*(mean(values)/expected-1), 2), "vs short %",
              round(100*(mean(values)/mean(short)-1), 2))
    for k in ("cold", "warm"):
        key = k + "_ttft_s"
        print(k, "ms", pair([b["prefix"][key]["mean"]*1000 for b in boots]),
              "1209", 1000*target["suites"]["prefix"][key]["mean"])
    for idx, n in enumerate(spans[0]["sizes"], start=2):
        before = [s["requests"][idx]["ttft"] for s in old["range"]]
        after = [s["requests"][idx]["ttft"] for s in spans]
        print(n, "ms", pair(after), "vs short ms", round(mean(after)-mean(before), 2))


if __name__ == "__main__":
    main()
