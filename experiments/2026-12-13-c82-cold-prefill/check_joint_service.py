"""Audit the two boots with short columns and 128-row tiles in the same layer."""
import ast
from statistics import mean
import json
from pathlib import Path

from check_service import ROOT, LENGTHS, check_bench, check_range, rates, pair

REV = "29d5473793e316476d79b2e687a524d8d05999b1"


def replay_counts():
    # Keep the full-resolution layer 20 out of both counts.
    path = ROOT.parents[1] / "packages/spark_ds41/spark_ds41/model/ced.py"
    tree = ast.parse(path.read_text())
    fn, = [f for f in tree.body if getattr(f, "name", "") == "replay_width"]
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    for n, expected in ((2000, 23360), (2048, 23552), (2560, 24320)):
        width = n
        inputs = []
        for layer in range(21, 40):
            width = scope["replay_width"](width, 40 - layer, 128)
            assert width == min(n, (40-layer)*128)
            inputs.append(width)
        assert sum(inputs) == expected
        assert sum(1536 <= x <= 3072 for x in inputs) == 8
        print(n, "decoder attention input rows", sum(inputs), "vs 128 replay", 19*128)


def check_rate(values, durations, expected):
    assert len(values) == len(durations) == 3
    assert min(values) > 0 and min(durations) > 0
    recomputed = mean(n/s for n, s in zip(values, durations, strict=True))
    assert abs(recomputed - expected) < 0.00051, (values, durations, recomputed, expected)


def check_measurements(target, old, joint):
    counts = json.loads((ROOT / "sample_lengths.json").read_text())
    first = json.loads((ROOT / "service_comparison.json").read_text())
    groups = {**first, "reuse": old, "joint": joint}
    assert set(counts) == {name+str(i) for name in groups for i in (1, 2)}
    for arm, pair_data in groups.items():
        for i, b in enumerate(pair_data["nominal"], start=1):
            block = counts[arm+str(i)]
            for size in map(str, LENGTHS):
                assert block[size][0] == b["points"][size]["prompt_tokens"]
                check_rate(block[size], b["samples"][size], b["points"][size]["prefill_tps"]["mean"])
    for size in map(str, LENGTHS):
        p = target["suites"]["prefill"]
        samples = p["samples"][size]
        check_rate([s["prompt_tokens"] for s in samples], [s["ttft_s"] for s in samples],
                   p["points"][size]["prefill_tps"]["mean"])
    print("rates checked", 4*(1+len(counts)))


def main():
    replay_counts()
    source = ROOT.parents[1] / "manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json"
    target = json.loads(source.read_text())
    assert target["workload"]["prefill_sizes"] == list(LENGTHS)
    assert target["identity"]["sonar"]["revision"] == "d430736ed3af6821bf131b711add441b155a8d68"
    old = json.loads((ROOT / "reuse_service.json").read_text())["reuse"]
    runs = json.loads((ROOT / "joint_service.json").read_text())["joint"]
    before = json.loads((ROOT / "reuse.json").read_text())
    after = json.loads((ROOT / "joint.json").read_text())
    before["set"]["environment"]["SPARK_COLD_VARIANT"] += "+joint"
    assert before == after
    assert after["set"]["environment"]["VLLM_DS41_CED_REPLAY_WINDOW"] == "2560"
    check_measurements(target, old, runs)
    boots, spans = runs["nominal"], runs["range"]
    assert len({b["started"] for b in boots}) == len(boots) == len(spans) == 2
    for i, (b, s) in enumerate(zip(boots, spans)):
        assert Path(b["profile"]).stem == "joint" and s["boot"] == f"joint{i+1}"
        check_bench(b, REV, bands=True)
        assert all(m.startswith("FAIL: regression: ") for m in b["fail"]), b["fail"]
        assert len(b["tall"]) == 4
        for hit in b["tall"]:
            line, = hit
            assert line.startswith("rows=") and 1536 <= int(line.split("=")[1]) <= 3072
        for hits, striped in zip(b["tall"], b["fired"], strict=True):
            assert striped[0].startswith(hits[0] + " ")
        for ref in old["range"]:
            check_range(s, ref, REV)
        print(s["boot"], b["fail"], min(m["min_available_gib"] for m in b["memory"]))
    for n, values, short in zip(LENGTHS, zip(*(rates(b) for b in boots)),
                               zip(*(rates(b) for b in old["nominal"]))):
        expected = target["suites"]["prefill"]["points"][str(n)]["prefill_tps"]["mean"]
        print(n, "tok/s, 95% half-width", pair(values), "1209", expected, "gap %",
              round(100*(mean(values)/expected-1), 2), "vs previous %",
              round(100*(mean(values)/mean(short)-1), 2))
    for k in ("cold", "warm"):
        key = k + "_ttft_s"
        print(k, "ms", pair([b["prefix"][key]["mean"]*1000 for b in boots]),
              "1209", 1000*target["suites"]["prefix"][key]["mean"])
    for idx, n in enumerate(spans[0]["sizes"], start=2):
        before = [s["requests"][idx]["ttft"] for s in old["range"]]
        after = [s["requests"][idx]["ttft"] for s in spans]
        print(n, "ms", pair(after), "vs previous ms", round(mean(after)-mean(before), 2))


if __name__ == "__main__":
    main()
