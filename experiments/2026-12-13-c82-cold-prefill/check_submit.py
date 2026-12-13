"""Audit host submission time separately from device and graph replay."""
import json
from pathlib import Path
from statistics import median


def main():
    data = json.loads(Path(__file__).with_name("submission.json").read_text())
    assert data["revision"] == "b281374cbbf48d68a77f2d0a8a29a87ec1c174da"
    assert data["failures"]
    expected = {(n, a, s, False) for n in (2000, 2048, 1536, 2560, 3072)
                for a in (96, 384) for s in (False, True)}
    expected.update({(1999, 96, True, True), (2559, 96, True, True)})
    sizes = {}
    for run in data["runs"]:
        raw = data["runs"][run]
        assert raw["success"] and not raw["errors"]
        records = raw["records"]
        assert len(records) == len(expected)
        assert {(v["rows"], v["active"], v["skew"], v["mask"]) for v in records} == expected
        graph = records[0]["graph"]
        for v in records:
            assert v["graph"] == graph and v["exact"]
            assert v["peak"] >= v["scratch"] > 0
            assert v["scratch"] == sizes.setdefault(v["rows"], v["scratch"])
            assert bool(v["host_us"]) != graph
            for k, times in v["us"].items():
                assert abs(median(times) - v["med"][k]) < 0.011
        for field in (["us"] if graph else ["us", "host_us"]):
            for active in (96, 384):
                samples = []
                for v in records:
                    if v["active"] != active:
                        continue
                    values = v[field]
                    assert set(values) == {"native", "separate"}
                    assert all(len(times) == 10 and min(times) > 0 for times in values.values())
                    a, b = [median(values[k]) for k in ("separate", "native")]
                    delta = (b/a - 1)*100
                    samples.append(delta)
                    if v["rows"] == 2000:
                        print("2K", run, field, active, v["skew"], round(a, 2),
                              round(b, 2), round(delta, 2))
                print(run, field, active, "median change %", round(median(samples), 3),
                      "wins", sum(p < 0 for p in samples), "of", len(samples))
    print("checked every submission trial and sample")


if __name__ == "__main__":
    main()
