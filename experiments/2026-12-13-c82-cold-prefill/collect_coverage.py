"""Extract only the reproducible measurements from a coordinated TP4 run."""
import json
from pathlib import Path
import re
import sys


def load(directory, label):
    def lines(suffix):
        return (directory / (label + suffix)).read_text().splitlines()

    b = json.loads((directory / label / "bench.json").read_text())
    identity, work, suites = b["identity"], b["workload"], b["suites"]
    assert not identity["live_problems"] and not identity["client_dirty"]
    nodes = sorted(identity["nodes"])
    prefill = suites["prefill"]
    for samples in prefill["samples"].values():
        assert all(p["ok"] and not p["error"] and p["completion_tokens"] == 1
                   for p in samples)
    assert suites["quality"]["ok"]
    bench = dict(
        commit=identity["client_commit"], started=b["started_utc"], finished=b["finished_utc"],
        profile=identity["cluster_config"], profile_hash=identity["cluster_config_sha256"],
        sonar=identity["sonar"]["revision"], workload={k:work[k] for k in (
            "suites","seed","prefill_text","prefill_sizes","prefill_repeats","prefix_tokens")},
        quality=suites["quality"]["passed"], disc=len(b["discarded_samples"]),
        points=prefill["points"],
        samples={n:[p["ttft_s"] for p in v] for n,v in prefill["samples"].items()},
        prompt_lengths={n:[p["prompt_tokens"] for p in v] for n,v in prefill["samples"].items()},
        prefix=suites["prefix"], memory=[b["memory"][n] for n in nodes],
        thermal_ms=[b["thermal"][n]["thermal_slowdown_ms"] for n in nodes],
        fail=[s.strip() for s in lines(".bench") if s.strip().startswith("FAIL:")],
        comparison_exit=int(lines(".exit")[0]), exact=lines(".verify"),
        ranks={}, fired=[], suffix=[], native=[], joint=[], handoff=[], allocations=[],
    )
    header, *probes = map(json.loads, lines(".range"))
    assert header["boot"] == label
    span = dict(**header, requests=[], memory_kib={})
    for p in probes:
        assert p["variants"] == p["count"] == 1
        t = p["mean_ms"]
        span["requests"].append(dict(kind=p["kind"], n=p["prompt"], score=p["score"],
            ttft=t["time_to_first_token_seconds"], prefill=t["request_prefill_time_seconds"],
            wall=p["elapsed"]))
    for i, n in enumerate(nodes):
        node = identity["nodes"][n]
        rev, deployment, *ram = lines("." + n)
        assert [rev, deployment] == lines(".pre." + n)[:2]
        image, state, start = deployment.split()
        assert state == "true" and start == node["container_started_at"]
        assert image == node["image_id"] and rev == node["checkout"] == bench["commit"]
        span["memory_kib"][str(i+1)] = {s.split(":")[0]:int(s.split()[1]) for s in ram}
        files = dict(s.split() for s in lines("." + n + ".overlay"))
        bench["ranks"][n] = dict(started=start, image=image, commit=rev, files=files)
        hits = lines("." + n + ".markers")
        for key, marker in (("native","native submit"), ("joint","joint expert tiles active"),
                            ("fired","column exchange active"), ("suffix","query suffix"),
                            ("handoff","ring tail")):
            prefix = "CED " + marker + " "
            bench[key].append([s.split(prefix,1)[1] for s in hits if prefix in s])
        mem, = [s for s in hits if "torch_allocator_slack=" in s]
        assert f"rank={i} " in mem
        bench["allocations"].append({k:float(v) for k,v in re.findall(r"(\w+)=([\d.]+) GiB", mem)})
    return bench, span


if __name__ == "__main__":
    path = Path(sys.argv[1])
    sampled = [load(path, name) for name in sys.argv[2:]]
    print(json.dumps({"coverage":{"nominal":[b for b,_ in sampled], "range":[r for _,r in sampled]}},
                     separators=(",", ":"), allow_nan=False))
