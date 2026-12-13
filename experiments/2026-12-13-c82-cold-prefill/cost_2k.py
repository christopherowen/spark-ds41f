"""Attribute the six saved Sonar 2K requests without running a benchmark."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
STAGES = {
    "Expert gate and up": ("gate",),
    "Expert down and local combine": ("moe_band_local", "down", "moe_local", "combine"),
    "Expert exchange waits": ("moe_band_join", "moe_join"),
    "Sparse attention": ("mla",),
    "Attention output projection": ("wo_local", "wo"),
    # At 2,000 and 2,001 rows decoder WO takes the direct exchange.
    "Attention output exchange and waits": ("wo_encoder_join", "wo_direct"),
    "Attention input": ("front",),
    "Shared expert": ("shared",),
    "Row moves": ("move",),
    "Remaining model intervals": ("pre", "global", "post", "inputs", "dispatch", "tail"),
}


def timings(run):
    assert [s[0] for s in run["samples"]] == [2000, 2001, 2000]
    assert not run["disc"] and not any(run["thermal_ms"])
    for i, (n, seconds, ok) in enumerate(run["samples"]):
        # The later exact-score probes have different input IDs.
        pair = run["trace"][2*i:2*i+2]
        assert ok and [(r["first"], r["rows"]) for r in pair] == [(0, n), (20, n)]
        gpu = [r["gpu_ms"] for r in pair]
        assert all(len(times) == 4 for g in gpu for times in g.values())
        names = [name for keys in STAGES.values() for name in keys]
        assert len(names) == len(set(names)) and set(names) == set().union(*gpu)
        ms = {k: sum(mean(g[name]) for name in keys for g in gpu if name in g)
              for k, keys in STAGES.items()}
        ms["Model"] = sum(ms.values())
        ms["Client TTFT"] = 1000 * seconds
        yield ms


def table():
    runs = json.loads((ROOT / "delay_runs.json").read_text())
    assert len({r["started"] for r in runs}) == len(runs) == 2
    boots = [list(timings(r)) for r in runs]
    print("| Foreground time in ms | Boot 1 | Boot 2 | Mean |")
    print("|---|---:|---:|---:|")
    for key in boots[0][0]:
        a, b = [mean(p[key] for p in boot) for boot in boots]
        print(f"| {key} | {a:.2f} | {b:.2f} | {(a+b)/2:.2f} |")


if __name__ == "__main__":
    table()
