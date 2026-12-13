"""Check samples, exact score hashes and on-device path markers without a cluster."""
import argparse
import json
from pathlib import Path
from statistics import mean

from range_exact import check_screen

ROOT = Path(__file__).resolve().parent
REV = "b43721b2dff09140456bbc7fc06ef61f462fab2e"
FIXED = "5a5d1010d92e90795fa3a562835135ef3fe77b1f"
ARMS = ("native", "wave", "tall", "tall-wave", "tall-wave-remote", "remote", "confirm")

SPAN_REV = "b6401a93436559e89fefc1f59fe95d5129b0fd20"
SPAN_ARMS = ("base", "pair", "full", "direct-full", "direct-pair", "direct", "base-end")


def check(span=False):
    runs = json.loads((ROOT / ("span_results.json" if span else "screen_results.json")).read_text())
    target = ROOT.parents[1] / "manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json"
    baseline = json.loads(target.read_text())
    rate = baseline["suites"]["prefill"]["points"]["2048"]["prefill_tps"]["mean"]
    assert [r["arm"] for r in runs] == list(SPAN_ARMS if span else ARMS)
    assert len({r["profile_hash"] for r in (runs if span else runs[:-1])}) == 1
    if not span:
        assert runs[-1]["profile_hash"] != runs[0]["profile_hash"]
    assert all(a["stop"] <= b["start"] for a,b in zip(runs, runs[1:]))
    print("| Policy | 2K tok/s | TTFT ms | Δ control ms | Δ 1209 rate | Min GiB |")
    print("|---|---:|---:|---:|---:|---:|")
    for pos, r in enumerate(runs):
        label = r["arm"]
        fixed = label == "confirm"
        if span:
            assert r["commit"] == SPAN_REV and Path(r["config"]).name == "span.json"
        else:
            assert r["commit"] == (FIXED if fixed else REV)
            assert Path(r["config"]).name == ("joint-wave.json" if fixed else "study.json")
        assert r["sonar"] == baseline["identity"]["sonar"]["revision"]
        assert r["work"] == dict(suites=["prefill"], seed=0, prefill_text="filler",
                                 prefill_sizes=[2048], prefill_repeats=3)
        assert len(r["failures"]) == 1 and "regression: 2048 tokens prefill tok/s" in r["failures"][0]
        assert len(r["samples"]) == 3
        assert r["discarded"] == 0 and not any(r["thermal"].values())
        assert not any(m["swap_growth_gib"] for m in r["memory"].values())
        assert set(r["thermal"]) == set(r["markers"]) == set(r["memory"]) == {
            "dgx1", "dgx2", "dgx3", "dgx4"}
        assert [n for n, s, ok in r["samples"] if ok and s > 0] == [2000, 2001, 2000]
        avg = mean(n/s for n,s,ok in r["samples"])
        assert abs(avg - r["rate"]["mean"]) < 0.00051 and r["rate"]["n"] == 3
        ms = mean(s * 1000 for n,s,ok in r["samples"])
        low = min(m["min_available_gib"] for m in r["memory"].values())
        if pos == 0:
            control = ms
        probe = r["probe"]
        assert probe["prompt"] == 2000 and probe["count"] == probe["variants"] == 1
        check_screen(label, r["seed"], probe["score"])
        for markers in r["markers"].values():
            if fixed:
                assert any("workspace=1.9 GiB" in line and "torch_allocated=91.72 GiB" in line
                           for line in markers)
                assert any("query suffix" in line and "rows=2000" in line for line in markers)
                assert not any("TP4SCREEN" in line for line in markers)
                assert any("joint expert tiles active" in line for line in markers)
                assert any("native submit" in line and "columns=512" in line for line in markers)
                assert any("columns=512" in line and "one_shot_eligible=True" in line for line in markers)
                continue
            assert len(markers) == 4
            for i, v in enumerate(markers):
                arm = "base" if label == "base-end" else label
                assert v["step"] == 4*pos+i and v["arm"] == arm
                assert v["rows"] == (2000, 2000, 2001, 2000)[i]
                assert v["s64"] + v["s128"] == 28 and v["setup_us"] > 0
                assert v["s128"] == (28 if span or "tall" in label else 0)
                assert v["wave"] == (28 if span or "wave" in label else 0)
                if span:
                    width = 512 if "full" in label else 256 if "pair" in label else 128
                    for cols in (128, 256, 512):
                        assert v[f"c{cols}"] == (28 if width == cols else 0)
                    assert v["direct"] == (28 if "direct" in label else 0)
                assert v["remote"] == (12 if "remote" in label else 0)
        diff = "—" if fixed else f"{ms-control:+.2f}"
        print(f"| {label} | {avg:,.2f} | {ms:.2f} | {diff} | {(avg/rate-1)*100:+.2f}% | {low:.2f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--span", action="store_true", help="check the 2K tile and assembly study")
    check(parser.parse_args().span)
