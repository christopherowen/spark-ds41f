"""Audit the two TP4 runs against the original score and performance references."""
from hashlib import sha256
import subprocess
import json
import re
from statistics import mean

from check_service import ROOT, LENGTHS, check_bench, check_range, pair
from check_joint_service import check_rate
from range_exact import SIZES

REV = "525106664fb7bf5c6f1fce9a5cf47502b01f1a43"
IMAGE = "sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a"
PACKAGE = "packages/spark_ds41/spark_ds41"
SOURCE = "manifests/benchmarks/2026-12-09-spark-ds41f-1209-tp4.json"


def transport(hits):
    widths = set()
    for hit in hits:
        m = re.fullmatch(r"rows=(\d+) columns=(\d+) bytes=(\d+) one_shot_eligible=(True|False)", hit)
        assert m, hit
        rows, cols, size = map(int, m.groups()[:3])
        assert 1536 <= rows <= 3072 and cols == (512 if rows <= 2048 else 1280)
        assert size == (rows + 3) // 4 * 4 * cols * 2 and (size <= 2**21) == (m[4] == "True")
        assert cols not in widths
        widths.add(cols)
    assert widths == {512, 1280}


def verify(b, span, expected, target):
    assert b["profile"] == str(ROOT.relative_to(ROOT.parents[1]) / "joint-wave.json")
    assert b["sonar"] == target["identity"]["sonar"]["revision"]
    assert b["workload"]["suites"] == ["quality","prefill","prefix"]
    for k in ("seed","prefill_text","prefill_sizes","prefill_repeats","prefix_tokens"):
        assert b["workload"][k] == target["workload"][k]
    check_bench(b, REV, bands=transport)
    assert b["comparison_exit"] == int(bool(b["fail"]))
    assert all("regression: " in line for line in b["fail"])
    for n in map(str,LENGTHS):
        check_rate(b["prompt_lengths"][n], b["samples"][n], b["points"][n]["prefill_tps"]["mean"])
    assert b["prefix"]["cold_ttft_s"]["n"] == 3
    assert b["exact"] == expected["nominal"][0]["exact"]
    assert span["sizes"] == list(SIZES)
    for control in expected["range"]:
        check_range(span, control, REV)
    assert set(b["ranks"]) == {"dgx1","dgx2","dgx3","dgx4"}
    for i, rank in enumerate(sorted(b["ranks"])):
        node = b["ranks"][rank]
        assert node["image"] == IMAGE and node["commit"] == REV
        assert set(node["files"]) == {"tilelang/moe.py","model/ced.py","model/model.py","model/model_state.py"}
        assert node["files"] == b["ranks"]["dgx1"]["files"]
        if i == 0:
            for file, digest in node["files"].items():
                src = subprocess.check_output(["git", "show", f"{REV}:{PACKAGE}/{file}"], cwd=ROOT)
                assert sha256(src).hexdigest() == digest
        assert b["native"][i] == [" ".join(b["fired"][i][0].split()[:2])]
        assert b["joint"][i] == [b["native"][i][0].split()[0]]
        for k in ("suffix","handoff","fired"):
            assert b[k][i] and b[k][i] == b[k][0]
        a = b["allocations"][i]
        assert a["kv_cache"] == 16.5 and a["workspace"] <= 1.90
        assert abs(a["weights"] + a["workspace"] + a["kv_cache"]
                   + a["other_torch_allocated"] - a["torch_allocated"]) <= .03
        assert abs(a["torch_reserved"] - a["torch_allocated"] - a["torch_allocator_slack"]) <= .02
    assert all(span["memory_kib"][str(i)]["MemAvailable"] > 0 for i in range(1,5))
    match = re.fullmatch(r"layer=(\d+) rows=(\d+) kept=(\d+)", b["suffix"][0][0])
    assert match
    layer, rows, kept = map(int, match.groups())
    assert kept == 128 * (39 - layer) and kept < rows <= min(2560, kept + 128)
    match = re.fullmatch(r"rows=(\d+) selected=(\d+)", b["handoff"][0][0])
    assert match
    rows, selected = map(int, match.groups())
    assert selected == 2560 and rows - 3 * ((rows + 3) // 4) >= selected


def table(boots, target, control):
    print("| Measure | 1209 | Earlier full-range mean | Boot 1 | Boot 2 | Mean ± 95% | vs 1209 | vs earlier |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for n in list(LENGTHS) + ["cold", "warm"]:
        if isinstance(n, int):
            def metric(b):
                return b["points"][str(n)]["prefill_tps"]["mean"]
            ref = metric(target["suites"]["prefill"])
            label = f"{n//1024}K tok/s"
        else:
            def metric(b):
                return 1000*b["prefix"][n+"_ttft_s"]["mean"]
            ref = metric(target["suites"])
            label = f"{n.capitalize()} prefix ms"
        a, b = map(metric, boots)
        prior = mean(map(metric, control["nominal"]))
        value, ci = pair((a,b))
        print(f"| {label} | {ref:,.2f} | {prior:,.2f} | {a:,.2f} | {b:,.2f} | "
              f"{value:,.2f} ± {ci:,.2f} | {100*(value/ref-1):+.2f}% | {100*(value/prior-1):+.2f}% |")


def main():
    dataset = json.loads((ROOT / "coverage_results.json").read_text())["coverage"]
    target = json.loads((ROOT.parents[1] / SOURCE).read_text())
    control = json.loads((ROOT / "native_service.json").read_text())["native"]
    profile = json.loads((ROOT / "joint-wave.json").read_text())
    parent = json.loads((ROOT.parents[1] / profile["extends"]["config"]).read_text())
    assert parent["set"]["environment"]["VLLM_DS41_CED_REPLAY_WINDOW"] == "2560"
    assert list(profile["set"]) == ["environment"]
    assert list(profile["set"]["environment"]) == ["SPARK_COLD_VARIANT"]
    assert profile["set"]["environment"]["SPARK_COLD_VARIANT"].endswith("+wave+joint")
    boots = dataset["nominal"]
    spans = dataset["range"]
    assert len(boots) == len(spans) == 2
    assert boots[0]["profile_hash"] == boots[1]["profile_hash"]
    assert boots[0]["finished"] < boots[1]["started"]
    assert all(boots[0]["ranks"][n]["started"] < boots[1]["ranks"][n]["started"]
               for n in boots[0]["ranks"])
    for i, (b, r) in enumerate(zip(boots, spans, strict=True)):
        assert r["boot"] == f"coverage{i+1}"
        verify(b, r, control, target)
    table(boots, target, control)
    print()
    print("| Input | Earlier mean ms | Boot 1 ms | Boot 2 ms | Mean ± 95% ms | Δ ms |")
    print("|---:|---:|---:|---:|---:|---:|")
    old = control["range"]
    for i,(a,b) in enumerate(zip(*(s["requests"] for s in spans), strict=True)):
        if a["kind"] != "range":
            continue
        prev = mean(s["requests"][i]["ttft"] for s in old)
        x, y = a["ttft"], b["ttft"]
        value, ci = pair([x,y])
        print(f"| {a['n']:,} | {prev:,.2f} | {x:,.2f} | {y:,.2f} | "
              f"{value:,.2f} ± {ci:,.2f} | {value-prev:+,.2f} |")


if __name__ == "__main__":
    main()
