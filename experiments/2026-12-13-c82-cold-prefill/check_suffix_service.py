"""Check causal query selection, sample means and exact histories on TP4."""
import json
import re
from statistics import mean

from check_compact_service import read, transport
from check_joint_service import check_rate
from check_service import ROOT, LENGTHS, check_bench, check_range, pair, rates

REV = "9e93e35a5ce1ba24353cdfe68cef132162e42932"


def compare(name, revision, baseline, control):
    source = ROOT.parents[1] / "manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json"
    target = json.loads(source.read_text())
    reference = target["suites"]["prefill"]["points"]
    original = read(baseline)
    original["set"]["environment"]["SPARK_COLD_VARIANT"] += "+" + name
    assert original == read(name)
    assert original["set"]["environment"]["VLLM_DS41_CED_REPLAY_WINDOW"] == "2560"
    runs = read(name + "_service")[name]
    boots = runs["nominal"]
    assert len(boots) == len(runs["range"]) == len({b["started"] for b in boots}) == 2
    for i, (b, r) in enumerate(zip(boots, runs["range"], strict=True)):
        check_bench(b, revision, bands=transport)
        assert len(b["suffix"]) == 4
        assert all(hit == b["suffix"][0] for hit in b["suffix"])
        assert all("2048 tokens prefill" in message for message in b["fail"])
        for hit in b["suffix"]:
            assert len(hit) == 1
            marker = re.fullmatch(r"layer=(\d+) rows=(\d+) kept=(\d+)", hit[0])
            assert marker, hit
            layer, before, after = map(int, marker.groups())
            assert 21 <= layer <= 35 and 512 <= after < before <= 2560
            assert after == 128 * (39 - layer) and before <= after + 128
        assert b["profile"].endswith("/" + name + ".json") and r["boot"] == name + str(i+1)
        assert b["sonar"] == target["identity"]["sonar"]["revision"]
        assert b["workload"]["suites"] == ["quality", "prefill", "prefix"]
        for key in ("prefill_sizes", "prefill_repeats", "seed", "prefill_text", "prefix_tokens"):
            assert b["workload"][key] == target["workload"][key], key
        assert b["prompt_lengths"] == read("sample_lengths")["reuse" + str(i+1)]
        for n in map(str, LENGTHS):
            check_rate(b["prompt_lengths"][n], b["samples"][n], b["points"][n]["prefill_tps"]["mean"])
        assert b["exact"] == control["nominal"][i]["exact"]
        check_range(r, control["range"][i], revision)
        print(r["boot"], b["prompt_lengths"]["2048"], rates(b), b["fail"])
    for n, values, prev in zip(LENGTHS, zip(*(rates(b) for b in boots)),
                               zip(*(rates(b) for b in control["nominal"])), strict=True):
        expected = reference[str(n)]["prefill_tps"]["mean"]
        print("prompt", n, pair(values), "1209 %", round(100*(mean(values)/expected-1), 3),
              "vs", baseline, "%", round(100*(mean(values)/mean(prev)-1), 3))
    for k in ("cold", "warm"):
        print(k, "ms", pair([b["prefix"][k+"_ttft_s"]["mean"]*1000 for b in boots]))
    # Reconstruct the shortened query schedule. Do not equate this with a
    # dynamic kernel counter. Computation can end early on other workloads.
    for prompt in (2000, 2048, 2560):
        widths = [min(prompt, 128 * (40 - layer)) for layer in range(21, 37)]
        skip = sum(a-b for a, b in zip(widths, widths[1:]))
        assert skip == min(prompt, 2432) - 512
        print("prompt", prompt, "planned query outputs skipped", skip)
    print("minimum available GiB", min(v["min_available_gib"] for b in boots for v in b["memory"]))
    print("all score checks passed")
    latencies = [1000*t for b in boots for t in b["samples"]["2048"]]
    old = target["suites"]["prefill"]["samples"]["2048"]
    print("2K mean client ms", round(mean(latencies), 3),
          "over 1209", round(mean(latencies) - mean(1000*s["ttft_s"] for s in old), 3))
    return runs


def main():
    control = read("compact_service")["padded"]
    assert all(v["commit"] == "2e35badd17aca2ecbb2280f2300a4e4dbe92f4ef" for v in control["nominal"])
    runs = compare("suffix", REV, "reuse", control)
    assert all(len(b["fail"]) == 1 for b in runs["nominal"])
    return runs


if __name__ == "__main__":
    main()
