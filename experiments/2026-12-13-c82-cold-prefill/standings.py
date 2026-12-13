"""Print comparable, paired TP4 results without mixing configurations."""
from decimal import Decimal, ROUND_HALF_UP
import json
from statistics import mean

from check_joint_service import check_rate
from check_service import ROOT, LENGTHS, check_range

SOURCE = ROOT.parents[1] / "manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json"
FILES = (
    "service_comparison", "reuse_service", "joint_service", "wave_service",
    "compact_service", "suffix_service", "native_service", "coverage_results",
)
LABELS = (*[f"{n // 1024}K" for n in LENGTHS], "Cold ms", "Warm ms")


def extract(points, prefix):
    rates = [points[str(n)]["prefill_tps"]["mean"] for n in LENGTHS]
    times = [prefix[k + "_ttft_s"]["mean"] * 1000 for k in ("cold", "warm")]
    return [*rates, *times]


def results():
    release = json.loads(SOURCE.read_text(), parse_float=Decimal)["suites"]
    target = extract(release["prefill"]["points"], release["prefix"])
    yield "1209", target, None
    lengths = json.loads((ROOT / "sample_lengths.json").read_text())
    boots = set()
    reference = exact = None
    for filename in FILES:
        groups = json.loads((ROOT / (filename + ".json")).read_text(), parse_float=Decimal)
        for name, group in groups.items():
            nominal, sweep = group["nominal"], group["range"]
            assert len(nominal) == len(sweep) == 2, name
            assert len({b["profile"] for b in nominal}) == len({b["commit"] for b in nominal}) == 1
            if reference is None:
                reference, exact = sweep[0], nominal[0]["exact"]
                assert exact[-1] == "advanced hits 18 errors 0"
            pairs, headroom = [], []
            for i, (b, r) in enumerate(zip(nominal, sweep, strict=True), start=1):
                assert b["started"] not in boots
                boots.add(b["started"])
                assert b["quality"] == 5 and b["exact"] == exact and not b["disc"]
                assert b["thermal_ms"] == [0] * 4
                counts = b.get("prompt_lengths") or lengths[name + str(i)]
                assert counts == lengths["reuse" + str(i)]
                for n in map(str, LENGTHS):
                    point = b["points"][n]
                    assert point["failed_requests"] == 0
                    check_rate(counts[n], b["samples"][n], point["prefill_tps"]["mean"])
                assert all(not m["swap_growth_gib"] for m in b["memory"])
                assert len(b["memory"]) == 4
                headroom.extend(m["min_available_gib"] for m in b["memory"])
                check_range(r, reference, b["commit"])
                pairs.append(extract(b["points"], b["prefix"]))
            yield name, [mean(metric) for metric in zip(*pairs, strict=True)], min(headroom)


def table():
    print("| Run |", " | ".join(LABELS), "| Min GiB |")
    print("|---|" + "---:|" * (len(LABELS) + 1))
    for label, numbers, minimum in results():
        rounded = [Decimal(n).quantize(Decimal(".01"), rounding=ROUND_HALF_UP) for n in numbers]
        scores = " | ".join(f"{n:,.2f}" for n in rounded)
        memory = f"{minimum:.2f}" if minimum is not None else "—"
        print(f"| {label} | {scores} | {memory} |")


if __name__ == "__main__":
    table()
