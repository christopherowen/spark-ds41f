"""Read the numeric C82STAGE extracts, preserving all layers and all ranks."""
import json
from pathlib import Path
import statistics
import sys


def parse(path, rank):
    traces = []
    for line in path.read_text().splitlines():
        count, device, index, *parts = line.split()
        assert int(device) == rank
        if int(index) == 0:
            traces.append(dict(rows=int(count), layers=[]))
        trace = traces[-1]
        assert trace["rows"] == int(count)
        assert int(index) == len(trace["layers"])
        stamps = {}
        for part in parts:
            label, usec = part.split("=")
            assert label not in stamps
            stamps[label] = list(map(float, usec.split(",")))
            assert len(stamps[label]) == 2 and min(stamps[label]) >= 0
        assert {"move","pre","wo","post","combine","tail"} <= stamps.keys()
        trace["layers"].append(stamps)
    assert traces and all(len(t["layers"])==40 for t in traces)
    return traces


def combine(ranks):
    all_rows = [t["rows"] for t in ranks[0]]
    assert all([t["rows"] for t in rank] == all_rows for rank in ranks)
    for j,n in enumerate(all_rows):
        batch = [rank[j]["layers"] for rank in ranks]
        for lo,hi in ((0,20),(20,40)):
            names = list(dict.fromkeys(k for trace in batch for x in trace[lo:hi] for k in x))
            def totals(layer, clock):
                return [sum(x.get(layer,[0,0])[clock] for x in trace[lo:hi])/1000 for trace in batch]
            gpu = {k:totals(k,0) for k in names}
            cpu = {k:totals(k,1) for k in names}
            times = [sum(t) for t in zip(*gpu.values())]
            host = [sum(t) for t in zip(*cpu.values())]
            print(n,lo,"GPU ms",*[round(v,2) for v in times],"CPU ms",*[round(v,2) for v in host])
            print("  GPU rank mean", {k:round(statistics.mean(v),3) for k,v in gpu.items()})
            print("  CPU rank mean", {k:round(statistics.mean(v),3) for k,v in cpu.items()})
            yield dict(rows=n,first=lo,gpu_ms=gpu,host_ms=cpu)


if __name__=="__main__":
    root = Path(sys.argv[1])
    label = sys.argv[2]
    data = [parse(root/f"{label}-dgx{i+1}.events",i) for i in range(4)]
    reports = list(combine(data))
    with (root/f"{label}-breakdown.json").open("x") as f:
        json.dump(reports,f,indent=2)
        f.write("\n")
