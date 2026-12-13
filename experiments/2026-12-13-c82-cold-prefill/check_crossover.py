"""Recheck the saved single-GPU crossover results without a GPU or PyTorch."""
import json
from math import isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
REV = "6c7609486c450a6d3ab252242d77008aadd99147"


def verify(rows, exchange):
    # Keep the expected matrix independent of the runner.
    expected = {
        (96, False): [25, 128, 512, 1023, 1024, 1535, 1536, 2000, 2048, 2049,
                      2560, 3072, 3073, 3456, 3840, 3987, 4096, 4097, 6144, 8192, 16192, 16384],
        (384, False): [1536, 2000, 2560, 3072, 3073, 3456, 3840, 3987, 4096, 6144, 16192],
        (96, True): [1999, 2559, 3071, 3967],
    }
    remaining = {(n, e, m) for (e, m), sizes in expected.items() for n in sizes
                 if not exchange or n >= 1536}
    for r in rows:
        n = r["rows"]
        remaining.remove((n, r["active"], r["mask"]))
        assert r["skew"] == (r["active"] == 96)
        assert r["exact"] and r["height"] == (16 if n < 1024 else 32 if n < 1536 else 128)
        keys = {"shuffle", "redux"}
        if exchange:
            assert 0 < r["scratch"] < r["peak"]
            keys = {"full", "1280"}
            if n <= 2048:
                keys.add("512")
            if n <= 4096:
                keys.add("256")
            if 3072 < n < 8192:
                keys.add("full64")
        assert keys == r["us"].keys() == r["med"].keys()
        for key, samples in r["us"].items():
            assert len(samples) == 10 and all(isfinite(x) and x > 0 for x in samples)
            assert round(median(samples), 2) == r["med"][key]
    assert not remaining, remaining


def compare(label, rows, before, after):
    changes = [100 * (r["med"][after] / r["med"][before] - 1) for r in rows]
    print(f"| {label} | {sum(x < 0 for x in changes)}/{len(changes)} | "
          f"{median(changes):+.2f}% | {min(changes):+.2f}% | {max(changes):+.2f}% |")


def main():
    data = json.loads((ROOT / "crossover_results.json").read_text())
    assert data["revision"] == REV
    gate, exchange = data["gate"], data["exchange"]
    verify(gate, False)
    verify(exchange, True)
    print("| Change | Faster | Median Δ time | Best | Worst |")
    print("|---|---:|---:|---:|---:|")
    compare("Warp max vs shuffles", gate, "shuffle", "redux")
    medium = [r for r in exchange if "full64" in r["med"]]
    compare("128 vs 64 rows", medium, "full64", "full")
    for e in (96, 384):
        compare(f"128 vs 64 rows, {e} eligible", [r for r in medium if r["active"] == e],
                "full64", "full")
    for lo, hi, before, after in (
        (1536, 2048, "512", "256"), (2049, 4096, "1280", "256"),
        (1536, 2048, "1280", "512"), (1536, 2048, "full", "512"),
        (2049, 3072, "full", "1280"), (3073, 16384, "full", "1280"),
    ):
        compare(f"{after} vs {before}, {lo:,}–{hi:,} rows",
                [r for r in exchange if lo <= r["rows"] <= hi], before, after)
    print()
    print("Maximum allocated bytes", max(r["peak"] for r in gate + exchange))
    print("Largest scratch in bytes", max(r["scratch"] for r in exchange))


if __name__ == "__main__":
    main()
