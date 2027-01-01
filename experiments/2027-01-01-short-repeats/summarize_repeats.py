"""Reduce the repeat and capacity captures without inferring engine batches from TTFT."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2027-01-01-saved-end-capacity"))
from summarize import digest, identity, metrics


def waves(times, gap_ms):
    groups = []
    last = -1
    for t in sorted(times):
        if t - last >= gap_ms / 1000:
            groups.append(0)
        groups[-1] += 1
        last = t
    return groups


def details(sample):
    rows = sample["batch"]["requests"]
    groups = {gap: waves((r["first_s"] for r in rows), gap) for gap in (2, 5, 10)}
    base = metrics([sample])
    base.update(
        finish_ms=statistics.mean(r["elapsed_s"] for r in rows) * 1000,
        after_first_ms=statistics.mean(r["elapsed_s"] - r["ttft_s"] for r in rows) * 1000,
        depths=Counter(r["cached"] for r in rows),
        arrivals={k: dict(Counter(v)) for k, v in groups.items()},
        first_fours=next((i for i, size in enumerate(groups[5]) if size != 4), len(groups[5])),
        finish_groups=Counter(waves((r["last_s"] for r in rows), 5)),
        drafts=sample["batch"]["metrics"].get("spec_decode_num_draft_tokens"),
        accepted=sample["batch"]["metrics"].get("spec_decode_num_accepted_tokens"),
        preemptions=sample["batch"]["metrics"].get("num_preemptions"),
        text=digest([(r["prompt_digest"], r["output_sha256"]) for r in rows]),
    )
    return base


def summarize(path):
    raw = path.read_bytes()
    samples = list(map(json.loads, raw.splitlines()))
    index = {s["label"]: s for s in samples}
    assert len(index) == len(samples) and samples[-1]["label"] == "common-new"
    if "common-repeat" in index:
        return details(index["common-repeat"])
    assert len(index) == 18
    first = index["fresh"]["batch"]["requests"]
    errors = []
    data, scores = {}, {}
    for label, s in index.items():
        rows = s["batch"]["requests"]
        assert len(rows) == (2112 if label == "common-fill" else 96)
        assert all(r["ok"] and not r["error"] and r["completion_tokens"] == 4 for r in rows)
        data[label] = details(s)
        if label == "common-fill":
            continue
        if s["scored"]:
            scores[label] = digest([identity(r) for r in rows])
        target = 200 if label == "common-new" else 0 if label == "fresh" else 228
        for r, ref in zip(rows, first, strict=True):
            if r["cached"] != target:
                errors.append([label, r["key"], "depth", r["cached"], target])
            if label == "common-new":
                continue
            assert r["prompt_digest"] == ref["prompt_digest"]
            if r["output_sha256"] != ref["output_sha256"]:
                errors.append([label, r["key"], "text"])
            if s["scored"] and identity(r) != identity(ref):
                errors.append([label, r["key"], "score", r["pieces"], ref["pieces"],
                               max(abs(x - y) for x, y in zip(r["lp"], ref["lp"], strict=True))])
    return dict(capture_sha256=hashlib.sha256(raw).hexdigest(),
                workload=[index["common-fill"]["start"], index["common-new"]["end"]],
                samples=data, scores=scores, errors=errors)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        path = Path(name)
        record = summarize(path)
        if "samples" in record:
            with path.with_suffix(".json").open("x") as f:
                json.dump(record, f, indent=2, sort_keys=True)
            print(name, len(record["errors"]), "discrepancies", record["scores"])
            for label, data in record["samples"].items():
                print(label, round(data["mean_ms"], 2), round(data["finish_ms"], 2),
                      round(data["generated_per_s"], 2), data["arrivals"][5], data["drafts"])
        else:
            print(path.parent.name, json.dumps(record, sort_keys=True))
