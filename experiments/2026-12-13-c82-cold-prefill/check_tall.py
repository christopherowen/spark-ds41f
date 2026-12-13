"""Audit the local weight-reuse timings in both execution modes."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
REV = "113b4e00501bcaf61ca95fce4cdf31eb6181a5d3"


def main():
    raw = json.loads((ROOT / "tall_runs.json").read_text())
    assert set(raw) == {"hi1", "hi2"}
    shapes = [(n, a, s, False) for n in (2048, 2560, 3072, 3987, 8192, 13810, 15607, 16192)
              for a in (72 if n >= 8192 else 96, 384) for s in (False, True)]
    shapes.extend([(2559, 96, True, True), (16191, 96, True, True)])
    for name in ("hi1", "hi2"):
        run = raw[name]
        assert run["done"] and not run["errors"] and run["revision"] == REV
        data = run["data"]
        assert [(d["rows"], d["active"], d["skew"], d["mask"]) for d in data] == shapes
        for d in data:
            assert d["exact"] and d["graph"] == (name == "hi2")
            assert set(d["med"]) == set(d["us"]) == {"base", "two", "m96", "m128", "wide"}
            tiles = d["weight_tiles"]
            assert 0 < tiles["wide"] == tiles["m128"] <= tiles["m96"] <= tiles["base"] == tiles["two"]
            for key, times in d["us"].items():
                assert len(times) == 10 and min(times) > 0
                assert abs(median(times) - d["med"][key]) < 0.011
        print(name, "peak bytes", max(d["peak"] for d in data),
              "max extra bytes", max(d["scratch"]["wide"] - d["scratch"]["base"] for d in data))
        for group, rows in (("short", [d for d in data if d["rows"] < 8192]),
                            ("long", [d for d in data if d["rows"] >= 8192]),
                            ("72 experts", [d for d in data if d["active"] == 72])):
            tile = [100 * (d["weight_tiles"]["wide"] / d["weight_tiles"]["base"] - 1) for d in rows]
            print(group, "cases", len(rows), "weight tile change %", round(median(tile), 2))
            for variant in ("two", "m96", "m128", "wide"):
                changes = [100 * (d["med"][variant] / d["med"]["base"] - 1) for d in rows]
                print(variant, "time change %", round(median(changes), 2), "faster", sum(x < 0 for x in changes))


if __name__ == "__main__":
    main()
