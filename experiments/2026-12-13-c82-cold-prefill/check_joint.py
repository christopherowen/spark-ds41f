"""Audit row-tile changes with short-column exchange, including unfavorable cases."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
REV = "cd892111540d4e77642fcb3f06a19997616447d8"


def main():
    raw = json.loads((ROOT / "joint_runs.json").read_text())
    assert set(raw) == {"jc1", "jc2"}
    shapes = [(n, a, s, False) for n in (1536, 2000, 2048, 2560, 3072)
              for a in (96, 384) for s in (False, True)]
    shapes.extend([(1999, 96, True, True), (2559, 96, True, True)])
    for name in ("jc1", "jc2"):
        run = raw[name]
        assert run["done"] and not run["errors"] and run["revision"] == REV
        data = run["data"]
        assert [(d["rows"], d["active"], d["skew"], d["mask"]) for d in data] == shapes
        for d in data:
            assert d["exact"] and d["graph"] == (name == "jc2")
            assert set(d["med"]) == set(d["us"]) == {"base", "gate", "both", "m96", "wide"}
            t = d["weight_tiles"]
            assert 0 < t["wide"] <= t["m96"] <= t["base"] == t["gate"] == t["both"]
            for key, times in d["us"].items():
                assert len(times) == 10 and min(times) > 0
                assert abs(median(times) - d["med"][key]) < 0.011
        print(name, "peak bytes", max(d["peak"] for d in data))
        for group, rows in (("all", data),
                            ("96 experts", [d for d in data if d["active"] == 96]),
                            ("384 experts", [d for d in data if d["active"] == 384]),
                            ("2000 rows", [d for d in data if d["rows"] == 2000])):
            print(group, "cases", len(rows))
            for variant in ("gate", "both", "m96", "wide"):
                changes = [100 * (d["med"][variant] / d["med"]["base"] - 1) for d in rows]
                print(variant, "time change %", round(median(changes), 2), "faster", sum(x < 0 for x in changes))


if __name__ == "__main__":
    main()
