"""Recompute the screening comparisons and event totals from numeric evidence."""
import json
import statistics
from pathlib import Path

here = Path(__file__).resolve().parent
mean = statistics.mean


def read(name):
    return json.loads((here / f"{name}.json").read_text())


def kernel(name, count, variants, precision):
    data = read(name)
    assert len(data) == count
    for v in data:
        assert v["exact"] and v["peak"] > 0
        assert set(v["med"]) == set(v["us"])
        assert len(v["med"]) >= variants
        for key, times in v["us"].items():
            assert len(times) == 10 and min(times) > 0
            assert round(statistics.median(times), precision) == v["med"][key]
    assert sum(v["graph"] for v in data) == count // 2
    print(name, count, "max allocated bytes", max(v["peak"] for v in data))


def serving():
    base = read("serving")
    data = read("flow")
    release = json.loads((here.parents[1] / "manifests/benchmarks/"
                          "2026-11-26-spark-ds41f-1126-tp4.json").read_text())
    target = release["suites"]["prefill"]["points"]
    assert len(data) == 8
    ripal = data["bfproj2"]["ripal"]
    assert ripal["summary"]["passed"] == ["1","9"]
    assert not any(ripal["summary"][k] for k in ("changed_ids","changed_scores","malformed"))
    assert len(ripal["tasks"]) == 7
    assert sum(t["shared"] for t in ripal["tasks"].values()) == 5115
    for t in ripal["tasks"].values():
        assert t["identical_scores"] and t["max_shared_delta"] == 0
        assert t["tokens"] == [t["shared"]]*2 and t["first_difference"] is None
    for name in ("routed","exchange","parts","bfproj"):
        boots = [data[name+str(i)] for i in [1,2]]
        expected = 1 if name=="parts" else 3
        assert boots[0]["commit"] == boots[1]["commit"]
        assert boots[0]["end"] <= boots[1]["start"]
        for i,b in enumerate(boots):
            assert b["regressions"]
            assert not b["swap"] and not b["slowdown"] and not b["discarded"]
            assert all(len(s) == expected for s in b["samples"].values())
            if name!="parts":
                assert b["quality"] == 5
                assert len(b["prefix_samples"]) == 3
                assert all(x["ok"] for x in b["prefix_samples"])
                if i==0 or name=="bfproj":
                    assert b["exact"] == "advanced hits 18 errors 0"
        for k in boots[0]["prefill"]:
            if k not in target:
                continue
            ctrl = mean(base[run]["prefill"][k] for run in ("al1","al2"))
            rate = mean(b["prefill"][k] for b in boots)
            old = target[k]["prefill_tps"]["mean"]
            gap = 1000 * mean(t-n/old for b in boots for n,t in b["samples"][k])
            print(f"{name} {k} {rate:.2f} tok/s  vs al {rate/ctrl-1:+.2%}"
                  f"  vs 1126 {rate/old-1:+.2%}  recover {gap:.2f} ms")


def stages():
    traces = read("phases")
    assert set(traces)=={"parts1","parts2"}
    for rows in (2000,3987,13810,15607):
        for first in (0,20):
            batches = [v for trace in traces.values() for v in trace
                       if v["rows"]==rows and v["first"]==first]
            assert len(batches)==2
            for b in batches:
                assert b["gpu_ms"].keys()==b["host_ms"].keys()
                assert all(len(v)==4 and min(v)>=0 for k in ("gpu_ms","host_ms")
                           for v in b[k].values())
            keys = set().union(*(b["gpu_ms"] for b in batches))
            def group(*names):
                return sum(mean(b["gpu_ms"].get(k,[0.0]*4)[r]
                                for b in batches for r in range(4)) for k in names)
            groups = [group("gate","down"),group("combine"),group("wo"),group("front"),
                      group("mla"),group("inputs","shared","dispatch"),
                      group("move","global","tail"),group("pre","post")]
            assert abs(sum(groups)-group(*keys))<0.0001
            print("stages",rows,first,*(f"{t:.2f}" for t in (sum(groups),*groups)))


if __name__=="__main__":
    kernel("panels",24,7,1)
    kernel("packed",18,4,2)
    serving()
    stages()
