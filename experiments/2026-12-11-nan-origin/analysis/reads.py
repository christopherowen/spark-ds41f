"""Inspect a complete TP4 trace without printing request or token IDs."""
import json
import sys
from pathlib import Path


def load(directory):
    steps = {}
    for rank in range(4):
        path = Path(directory) / f"nanwatch-dgx{rank+1}.jsonl"
        boots = 0
        local = {}
        with path.open() as stream:
            for line in stream:
                item = json.loads(line)
                assert item["rank"] == rank
                if item["kind"] == "start":
                    boots += 1
                    local.clear()
                if item["kind"] != "event":
                    continue
                for req in item["requests"]:
                    step = req["step"]
                    hits = [x for x in item["nonfinite"] if x["step"] == step]
                    if hits:
                        local[step] = req, hits[0]
        assert boots >= 1, (path, boots)
        for step, pair in local.items():
            steps.setdefault(step, {})[rank] = pair
    return steps


def inspect(step, ranks):
    if set(ranks) != set(range(4)):
        print("partial record", step, sorted(ranks))
        return
    base = ranks[0][0]
    if not base.get("reads"):
        print("missing trace", step)
        return
    n = base["tokens"]
    print("step", step, "n", n, "selector width", (base["padded"] + 3)//4)
    layer = str(min(int(hit["slot"][1:].split(".")[0]) for _, hit in ranks.values()))
    rows = sorted({hit["row"] for _, hit in ranks.values()})
    for rank, (req, hit) in sorted(ranks.items()):
        diffs = [sum(a[k] != b[k] for a, b in zip(req["inputs"], base["inputs"]))
                 for k in range(3)]
        print(rank, hit["slot"], hit["row"], "qsl", req["gpu_qsl"], "diff ids,pos,pad", diffs)
        if layer not in req["reads"]:
            print("  no layer", layer)
            continue
        for row in rows:
            x = req["reads"][layer][row]
            ref = base["reads"][layer][row]
            pos, window, top = x[0], x[1], x[258]
            swa = [(i, s) for i, s in enumerate(x[2:2+window]) if s >= 0 and x[130+i] == 255]
            print(" ", row, "pos", pos, "pad", req["inputs"][row][2], "swa", window,
                  "poison", len(swa), swa[:3])
            if layer == "0":
                continue
            visible = (pos+1) // (2 if layer == "2" else 1)
            ids = x[259:259+top]
            bad = [(i, j, x[771+i]) for i,j in enumerate(ids)
                   if j >= 0 and x[771+i] >= 0 and x[1283+i] == 255]
            print("   top", top, "max", max(ids, default=-1), ">=visible", sum(j >= visible for j in ids),
                  "poison", len(bad), bad[:4], "diff ids,slots,scales",
                  [sum(x[k+i] != ref[k+i] for i in range(top)) for k in (259,771,1283)])


if __name__ == "__main__":
    for step, ranks in sorted(load(sys.argv[1]).items()):
        inspect(step, ranks)
