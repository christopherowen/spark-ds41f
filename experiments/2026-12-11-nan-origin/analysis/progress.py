"""Find the first rank disagreement per request without reporting token IDs."""
import collections
import json
import sys
from pathlib import Path


def load(directory, rank):
    history = {}
    events = set()
    boots = 0
    with (Path(directory) / f"nanwatch-dgx{rank+1}.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            assert item["rank"] == rank
            if item["kind"] == "start":
                boots += 1
                history.clear()
                events.clear()
            if item["kind"] == "history":
                for rec in item["records"]:
                    assert rec["step"] not in history
                    history[rec["step"]] = rec
            if item["kind"] == "event":
                events.update(x["step"] for x in item["nonfinite"])
    assert boots >= 1 and history, (rank, boots, len(history))
    return history, events


def progress(directory):
    data = [load(directory, rank) for rank in range(4)]
    history = [h for h, _ in data]
    events = set.union(*(e for _, e in data))
    assert all(h.keys() == history[0].keys() for h in history)
    affected = collections.defaultdict(dict)
    counts = collections.Counter()
    for step in sorted(history[0]):
        batches = [h[step] for h in history]
        base = batches[0]
        if not all(b["reqs"] == base["reqs"] for b in batches):
            raise ValueError(f"request order diverged at {step}")
        for i, rid in enumerate(base["reqs"]):
            s = [b["starts"][i:i+2] for b in batches]
            x = [b["inputs"][a:z] for b, (a,z) in zip(batches,s)]
            p = [b["proposals"][i] for b in batches]
            y = [b["samples"][i] for b in batches]
            counts["requests_in_steps"] += 1
            if any(not v for v in x) or None in y or None in p:
                counts["incomplete"] += 1
                continue
            fields = {
                "pos": [r[0][1] for r in x],
                "offsets": s,
                "inputs": [[t[0] for t in r] for r in x],
                "pad": [[t[2] for t in r] for r in x],
                "count": [r[0] for r in y],
                "rejected": [r[1] for r in y],
                "output": [r[2:] for r in y],
                "choice": [r[:4] for r in p],
                "proposal": [r[4:] for r in p],
            }
            if any(r[3] for r in p):
                counts["copy_offered"] += 1
            for key, values in fields.items():
                if values[1:] != values[:-1]:
                    counts[key] += 1
                    first = affected[rid]
                    if key not in first:
                        first[key] = step
                        if key in ("count", "choice", "pos"):
                            first[key + "_ranks"] = values
            if step in events and rid in affected:
                affected[rid].setdefault("event_batch", step)
    print("history records", len(history[0]), "range", min(history[0]), max(history[0]), "event steps", sorted(events))
    print("disagreements and coverage", dict(counts), "affected requests", len(affected))
    for first in affected.values():
        if "count" in first or "pos" in first:
            print(first)
    return counts, events


if __name__ == "__main__":
    counts, events = progress(sys.argv[1])
    if "--require-clean" in sys.argv:
        assert counts["copy_offered"] and not events
        assert not any(n for k,n in counts.items() if k not in ("copy_offered","requests_in_steps"))
