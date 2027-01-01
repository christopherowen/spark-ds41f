"""Interleave idle collection windows on short Sonar loops in a diagnostic checkout."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

home = Path(__file__).resolve().parent
sys.path.insert(0, str(home.parent / "2027-01-01-short-repeats"))
from replay import Client, PREFIX, SUFFIX, ROOT, age
from summarize_repeats import waves, identity, digest

LOOPS = 128
WIDTH = 4
ROWS = 16


def collect(out):
    bench = Client(out)
    article = age.tokenize(bench.model, (ROOT / "docs/methodology.md").read_text())
    rows = [(str(i), "common", PREFIX + article[:198] + [20000 + i] + article[250:278] + SUFFIX)
            for i in range(2112)]
    repeats = rows[-96:][:ROWS]
    assert all(len(p) == 231 for _, _, p in rows)
    cold = [(k, "cold-" + k, p) for k, _, p in repeats]
    bench.send("fresh", cold, WIDTH, 4, True)
    bench.send("common-fill", rows, 24, 4)
    for i in range(LOOPS):
        bench.send(f"loop-{i}", repeats, WIDTH, 4)
    bench.send("scored", repeats, WIDTH, 4, True)


def reduce_run(capture, log):
    raw = capture.read_bytes()
    samples = list(map(json.loads, raw.splitlines()))
    assert len(samples) == LOOPS + 3
    assert [s["label"] for s in samples[2:-1]] == [f"loop-{i}" for i in range(LOOPS)]
    events = [tuple(map(int, row.split())) for row in log.read_text().splitlines()]
    results, errors, counts = [], [], Counter()
    fresh = samples[0]["batch"]["requests"]
    scores = {}
    for sample in samples:
        label = sample["label"]
        rows = sample["batch"]["requests"]
        assert len(rows) == (2112 if label == "common-fill" else ROWS)
        assert all(r["ok"] and not r["error"] and r["completion_tokens"] == 4 for r in rows)
        if label == "common-fill":
            continue
        if sample["scored"]:
            scores[label] = digest([identity(r) for r in rows])
        for r, ref in zip(rows, fresh, strict=True):
            if (r["prompt_digest"] != ref["prompt_digest"]
                    or r["output_sha256"] != ref["output_sha256"]
                    or r["cached"] != (0 if label == "fresh" else 228)
                    or sample["scored"] and identity(r) != identity(ref)):
                errors.append([label, r["key"]])
        if not label.startswith("loop-"):
            continue
        wakes = [e for e in events if sample["start"] <= e[0] / 1e9 <= sample["end"]]
        counts[len(wakes)] += 1
        groups = waves([r["first_s"] for r in rows], 5)
        results.append(dict(
            label=label, wakes=[list(e[1:]) for e in wakes], groups=groups,
            mean_ms=round(1000 * statistics.mean(r["ttft_s"] for r in rows), 4),
            finish_ms=round(1000 * statistics.mean(r["elapsed_s"] for r in rows), 4),
        ))
    summary = {}
    for us in (400, 1000, 2000, 4000):
        group = [r for r in results if len(r["wakes"]) == 1 and r["wakes"][0][0] == us]
        if not group:
            continue
        summary[us] = dict(
            n=len(group), full=sum(r["groups"] == [WIDTH] * (ROWS // WIDTH) for r in group),
            first_full=sum(r["groups"][0] == WIDTH for r in group),
            initial=Counter(r["wakes"][0][1] for r in group),
            final=Counter(r["wakes"][0][2] for r in group),
            mean_ms=statistics.mean(r["mean_ms"] for r in group),
            finish_ms=statistics.mean(r["finish_ms"] for r in group),
        )
    return dict(capture_sha256=hashlib.sha256(raw).hexdigest(),
                workload=[samples[2]["start"], samples[-2]["end"]],
                scores=scores, errors=errors, wakes=counts, summary=summary, loops=results)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if len(sys.argv) == 2:
        with path.open("x") as stream:
            collect(stream)
    else:
        data = reduce_run(path, Path(sys.argv[2]))
        with path.with_suffix(".json").open("x") as stream:
            print(json.dumps(data, sort_keys=True, indent=2), file=stream)
        print(data["wakes"], data["summary"])
