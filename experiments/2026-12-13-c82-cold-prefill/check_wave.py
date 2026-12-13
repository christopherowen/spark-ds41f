"""Audit the short TP4 exchange trial against both the 1209 record and the tall control."""
import json
import re
from statistics import mean

from check_joint_service import check_rate
from check_service import ROOT, LENGTHS, check_bench, check_range, pair, rates

REV = "b70f1bed632014bd8c30c70286b57e62afd337df"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def transport(hit):
    widths = {}
    for entry in hit:
        match = re.fullmatch(r"rows=(\d+) columns=(\d+) bytes=(\d+) one_shot_eligible=(True|False)", entry)
        assert match, entry
        n, columns, size = map(int, match.groups()[:3])
        assert columns not in widths and 1536 <= n <= 3072
        assert columns == (512 if n <= 2048 else 1280)
        assert size == (n+3)//4 * 4 * columns * 2
        assert (match[4] == "True") == (size <= 2097152), entry
        widths[columns] = n
    assert set(widths) == {512, 1280}, widths


def main():
    source = ROOT.parents[1] / "manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json"
    target = json.loads(source.read_text())
    reference = target["suites"]["prefill"]["points"]
    control = read("reuse_service")["reuse"]
    original = read("reuse")
    original["set"]["environment"]["SPARK_COLD_VARIANT"] += "+wave"
    assert original == read("wave")
    assert original["set"]["environment"]["VLLM_DS41_CED_REPLAY_WINDOW"] == "2560"
    runs = read("wave_service")["wave"]
    boots = runs["nominal"]
    assert len(boots) == len(runs["range"]) == len({b["started"] for b in boots}) == 2
    for i, (b, r) in enumerate(zip(boots, runs["range"], strict=True)):
        check_bench(b, REV, bands=transport)
        assert b["profile"].endswith("/wave.json") and r["boot"] == "wave" + str(i+1)
        assert b["sonar"] == target["identity"]["sonar"]["revision"]
        assert b["workload"]["suites"] == ["quality", "prefill", "prefix"]
        for key in ("prefill_sizes", "prefill_repeats", "seed", "prefill_text", "prefix_tokens"):
            assert b["workload"][key] == target["workload"][key], key
        assert b["prompt_lengths"] == read("sample_lengths")["reuse" + str(i+1)]
        for n in map(str, LENGTHS):
            check_rate(b["prompt_lengths"][n], b["samples"][n], b["points"][n]["prefill_tps"]["mean"])
        assert b["exact"] == control["nominal"][i]["exact"]
        check_range(r, control["range"][i], REV)
        print(r["boot"], b["prompt_lengths"]["2048"], rates(b), b["fail"])
    for n, values, prev in zip(LENGTHS, zip(*(rates(b) for b in boots)),
                               zip(*(rates(b) for b in control["nominal"])), strict=True):
        expected = reference[str(n)]["prefill_tps"]["mean"]
        print("prompt", n, pair(values), "1209 %", round(100*(mean(values)/expected-1), 3),
              "vs reuse %", round(100*(mean(values)/mean(prev)-1), 3))
    for k in ("cold", "warm"):
        print(k, "ms", pair([b["prefix"][k+"_ttft_s"]["mean"]*1000 for b in boots]))
    print("minimum available GiB", min(v["min_available_gib"] for b in boots for v in b["memory"]))
    print("all score checks passed")
    latencies = [1000*t for b in boots for t in b["samples"]["2048"]]
    old = target["suites"]["prefill"]["samples"]["2048"]
    print("2K mean client ms", round(mean(latencies), 3),
          "over 1209", round(mean(latencies) - mean(1000*s["ttft_s"] for s in old), 3))

    # Context for the next trial. Do not mix the separate event-timed calls
    # with any of the uninstrumented Sonar measurements.
    earlier = [r for boot in read("delay_runs") for r in boot["trace"][-12:] if r["rows"] == 2000]
    assert len(earlier) == 12 and [r["first"] for r in earlier] == [0, 20]*6
    for name, keys in (
        ("gate", ["gate"]), ("down and combine", ["moe_band_local", "down", "moe_local", "combine"]),
        ("band join", ["moe_band_join"]), ("other join", ["moe_join"]), ("MLA", ["mla"]),
    ):
        total = sum(mean(r["gpu_ms"][k]) for r in earlier for k in keys if k in r["gpu_ms"])
        print("prior 2000 probe ms", name, round(total / 6, 3))


if __name__ == "__main__":
    main()
