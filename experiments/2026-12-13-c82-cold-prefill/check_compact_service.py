"""Check expert buffer layout, sample means and exact histories on TP4."""
import json
import re
from statistics import mean

from check_joint_service import check_rate
from check_service import ROOT, LENGTHS, check_bench, check_range, pair, rates

REV = "2e35badd17aca2ecbb2280f2300a4e4dbe92f4ef"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def transport(hit):
    widths = {}
    for entry in hit:
        match = re.fullmatch(r"rows=(\d+) columns=(\d+) bytes=(\d+) one_shot_eligible=(True|False)", entry)
        assert match, entry
        n, columns, size = map(int, match.groups()[:3])
        assert columns not in widths and 1536 <= n <= 3072
        assert columns == 1280
        assert size == (n+3)//4 * 4 * columns * 2
        assert (match[4] == "True") == (size <= 2097152), entry
        widths[columns] = n
    assert set(widths) == {1280}, widths


def memory(sets):
    data = read("compact_memory")
    for key in ("compact", "padded"):
        starts = data[key]
        assert len(starts) == 2 and all(len(r) == 4 for r in starts)
        for group in starts:
            assert len({v["workspace"] for v in group}) == 1
            for v in group:
                assert v["kv_cache"] == 16.5
                assert abs(v["torch_allocated"] + v["torch_allocator_slack"]
                           - v["torch_reserved"]) <= 0.02
                assert abs(v["weights"] + v["kv_cache"] + v["workspace"]
                           + v["other_torch_allocated"] - v["torch_allocated"]) <= 0.03
        for metric in ("weights", "workspace", "torch_allocated", "torch_reserved"):
            samples = [v[metric] for group in starts for v in group]
            print(key, metric, min(samples), max(samples))
    # The watchdog restored the original service between the second
    # padded Sonar run and the second padded length sweep.
    extra = data["proof_boot"]
    assert extra["label"] == "padded3"
    assert extra["exact"] == sets["padded"]["nominal"][1]["exact"]
    assert len(extra["usage"]) == len(extra["tall"]) == 4
    for v, hit in zip(extra["usage"], extra["tall"], strict=True):
        assert v["workspace"] == 1.90 and v["torch_allocated"] == 91.72
        assert len(hit) == 1 and hit[0].endswith(" route_output=False")
    assert set(data["during_sweep"]) == {"compact1", "compact2", "padded1", "padded3"}
    assert len(data["baseline"]) == 4
    assert all(v["workspace"] == 1.65 and v["torch_allocated"] == 91.32 for v in data["baseline"])
    for c, p in zip(data["compact"], data["padded"], strict=True):
        for a, b in zip(c, p, strict=True):
            for name in ("weights", "kv_cache", "other_torch_allocated"):
                assert abs(a[name] - b[name]) <= 0.01
            for name in ("workspace", "torch_allocated"):
                assert abs(b[name] - a[name] - 480/1024) <= 0.02
    for boot in [r for pair in sets.values() for r in pair["range"]]:
        key = boot["boot"]
        records = data["during_sweep"][key]
        assert len(records) == 4
        for record in records:
            avail = record["available_kib"]
            assert len(avail) == record["n"] and record["n"] > 180
            assert 0.99 < record["seconds"] / (record["n"]-1) <= record["max_interval"] + 0.001
            assert record["seconds"] >= sum(v["wall"] for v in boot["requests"])
            start, least, end = record["swap_free_kib"]
            assert min(start, end) >= least
            assert record["max_interval"] < 1.1 and min(avail) > 0
            assert record["swap_in_pages"] >= 0 and record["swap_out_pages"] >= 0
        assert boot["requests"][-1]["wall"] > 95
        tail = min(min(v["available_kib"][-95:]) for v in records)
        low = min(min(v["available_kib"]) for v in records)
        last = min(v["available_kib"][-1] for v in records)
        print(key, "min / last 95 min / end GiB", [round(v/1048576, 3) for v in (low, tail, last)],
              "pages in / out", sum(v["swap_in_pages"] for v in records),
              sum(v["swap_out_pages"] for v in records))


def main():
    source = ROOT.parents[1] / "manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json"
    target = json.loads(source.read_text())
    reference = target["suites"]["prefill"]["points"]
    control = read("reuse_service")["reuse"]
    original = read("reuse")
    original["set"]["environment"]["SPARK_COLD_VARIANT"] += "+compact"
    assert original == read("compact")
    assert original["set"]["environment"]["VLLM_DS41_CED_REPLAY_WINDOW"] == "2560"
    sets = read("compact_service")
    assert set(sets) == {"compact", "padded"}
    assert len({b["started"] for arm in sets.values() for b in arm["nominal"]}) == 4
    memory(sets)
    for name in ("padded", "compact"):
        check_pair(name, sets[name], control, target, reference)
    for n in map(str, LENGTHS):
        a, b = [mean(boot["points"][n]["prefill_tps"]["mean"] for boot in sets[label]["nominal"])
                for label in ("compact", "padded")]
        print(n, "vs current padded %", round((a / b - 1) * 100, 2))


def check_pair(name, runs, control, target, reference):
    boots = runs["nominal"]
    assert len(boots) == len(runs["range"]) == len({b["started"] for b in boots}) == 2
    for i, (b, r) in enumerate(zip(boots, runs["range"], strict=True)):
        check_bench(b, REV, bands=transport)
        assert len(b["tall"]) == 4
        for hit in b["tall"]:
            assert len(hit) == 1
            marker = re.fullmatch(r"rows=(\d+) route_output=" + str(name == "compact"), hit[0])
            assert marker and 8192 <= int(marker[1]) <= 16384, hit
        profile = "compact" if name == "compact" else "reuse"
        assert b["profile"].endswith("/" + profile + ".json")
        proof = "padded3" if name == "padded" and i == 1 else name + str(i+1)
        assert r["boot"] == proof
        assert b["sonar"] == target["identity"]["sonar"]["revision"]
        assert b["workload"]["suites"] == ["quality", "prefill", "prefix"]
        for key in ("prefill_sizes", "prefill_repeats", "seed", "prefill_text", "prefix_tokens"):
            assert b["workload"][key] == target["workload"][key], key
        assert b["prompt_lengths"] == read("sample_lengths")["reuse" + str(i+1)]
        for n in map(str, LENGTHS):
            check_rate(b["prompt_lengths"][n], b["samples"][n], b["points"][n]["prefill_tps"]["mean"])
        assert b["exact"] == control["nominal"][i]["exact"]
        check_range(r, control["range"][i], REV)
        print(name + str(i+1), "sweep", r["boot"], b["prompt_lengths"]["2048"], rates(b), b["fail"])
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


if __name__ == "__main__":
    main()
