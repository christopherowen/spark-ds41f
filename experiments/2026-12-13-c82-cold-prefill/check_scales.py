"""Audit the recorded offline compiler comparison or compare a new scale_work log."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
HEIGHTS = {16: (1152, 3), 32: (1152, 3), 64: (1536, 3), 128: (1152, 2)}
CASES = ("base", "redux", "pack", "both")


def index(rows):
    by_key = {(r["height"], r["case"]): r for r in rows}
    assert len(by_key) == len(rows) == len(HEIGHTS) * len(CASES)
    for h, geometry in HEIGHTS.items():
        for case in CASES:
            row = by_key[h, case]
            assert (row["width"], row["stage"]) == geometry
            assert row["stack"] == row["spill_read"] == row["spill_write"] == 0
    return by_key


def main():
    data = json.loads((HERE / "scales.json").read_text())
    rows = index(data["compile"])
    if len(sys.argv) > 1:
        log = Path(sys.argv[1]).read_text()
        assert "scale map passed 65536 patterns, monotonicity and 133120 warps" in log
        assert "aligned 16-byte source spans and 2/3/4-stage lifetimes passed" in log
        actual = index([json.loads(s[9:]) for s in log.splitlines() if s.startswith("compiled ")])
        assert rows == actual, [k for k in rows if rows[k] != actual[k]]
    notes = (HERE / "scales.md").read_text()
    for height in HEIGHTS:
        for old, new in (("base", "redux"), ("pack", "both")):
            a, b = rows[height, old], rows[height, new]
            assert a["REDUX"] == b["SHFL"] == 0
            assert a["SHFL"] == b["REDUX"] * 5 > 0
            assert a["smem"] == b["smem"] and a["QMMA"] == b["QMMA"] > 0
            assert a["instructions"] > b["instructions"] > 0
            if old == "base":
                assert a["registers"] == b["registers"] and a["LDGSTS"] == b["LDGSTS"]
                fields = [height, a["width"], a["instructions"], b["instructions"],
                          a["SHFL"], b["REDUX"], b["registers"], b["smem"]]
                assert "| " + " | ".join(map(str, fields)) + " |" in notes
    print("All 16 builds and the four fused scale comparisons agree")


if __name__ == "__main__":
    main()
