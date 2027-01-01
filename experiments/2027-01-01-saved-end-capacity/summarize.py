"""Reduce one Sonar capture on the head. Preserve mismatches and both references."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def identity(row):
    return [row["prompt_digest"], row["pieces"], row["lp"], row["output_sha256"]]


def metrics(samples, select=lambda row: True):
    rows = [r for s in samples for r in s["batch"]["requests"] if select(r)]
    times = sorted(r["ttft_s"] * 1000 for r in rows)
    per_stream = [r["decode_tps"] for r in rows if r["decode_tps"] is not None]
    tokens = sum(r["completion_tokens"] for r in rows)
    seconds = sum(s["batch"]["wall_s"] for s in samples)
    return dict(
        requests=len(rows), prefill=sum(r["prompt_tokens"] for r in rows),
        cached=sum(r["cached"] for r in rows), generated=tokens, sample_s=seconds,
        generated_per_s=tokens / seconds, median_decode=statistics.median(per_stream),
        mean_ms=statistics.mean(times), median_ms=statistics.median(times),
        p95_ms=times[math.ceil(0.95 * len(times)) - 1],
        p99_ms=times[math.ceil(0.99 * len(times)) - 1], worst_ms=times[-1],
    )


def reduce_run(path):
    raw = path.read_bytes()
    samples = list(map(json.loads, raw.splitlines()))
    index = {s["label"]: s for s in samples}
    assert len(samples) == len(index) == 48
    assert samples[0]["label"] == "warm" and samples[-1]["label"] == "common-new"
    requests = {k: v["batch"]["requests"] for k, v in index.items()}
    for label, rows in requests.items():
        assert len({r["key"] for r in rows}) == len(rows)
        for row in rows:
            assert row["ok"] and not row["error"] and row["completion_tokens"] == index[label]["count"]
            if index[label]["scored"]:
                assert len(row["pieces"]) == len(row["lp"]) == row["completion_tokens"]
                assert all(math.isfinite(v) for v in row["lp"])
    assert all(not r["cached"] for r in requests["fresh"] + requests["reference"])
    errors = []

    def mismatch(label, row, expected):
        if identity(row) == identity(expected):
            return
        assert row["prompt_digest"] == expected["prompt_digest"]
        divergence = next((i for i, (x, y) in enumerate(zip(
            row["pieces"], expected["pieces"], strict=True
        )) if x != y), len(row["pieces"]))
        differences = [abs(x - y) for x, y in zip(row["lp"], expected["lp"], strict=True)]
        errors.append(dict(label=label, key=row["key"], expected_id=digest(identity(expected)),
                           actual_id=digest(identity(row)), cached=row["cached"],
                           equal_prefix=divergence, max_delta=max(differences[:divergence], default=0)))

    def by_key(label):
        return {r["key"]: r for r in requests[label]}

    refs, fresh, near = map(by_key, ("reference", "fresh", "near"))
    assert len(refs) == 12 and refs.keys() == fresh.keys() == near.keys()
    for key in refs:
        assert near[key]["prompt_digest"] == fresh[key]["prompt_digest"]
        if not key.startswith("turn-"):
            mismatch("near", near[key], fresh[key])
        else:
            assert near[key]["cached"] >= refs[key]["prompt_tokens"] + 16 - 8

    distances = {}
    observed = {}
    timings = []
    for distance in (80, 320, 544, 700, 932, 1088, 1480, 2130):
        seed = f"seed-{distance}"
        assert len(requests[seed]) == 24
        for row in requests[seed]:
            mismatch(seed, row, refs[row["key"].split("-", 1)[1]])
        score, timing = f"score-{distance}", f"time-{distance}"
        scorers, timers = by_key(score), by_key(timing)
        assert scorers.keys() == timers.keys() == refs.keys()
        timings.append(index[timing])
        depths = {}
        for key, row in scorers.items():
            assert row["prompt_digest"] == timers[key]["prompt_digest"] == fresh[key]["prompt_digest"]
            kind = key.split("-")[0]
            is_turn = kind == "turn"
            threshold = refs[key]["prompt_tokens"] + 16 - 8
            kept = is_turn and row["cached"] >= threshold
            expected = near[key] if kept else fresh[key]
            mismatch(score, row, expected)
            observed[score + "/" + key] = digest(identity(row))
            depths[key] = [row["cached"], timers[key]["cached"], timers[key]["ttft_s"]]
        distances[distance] = dict(depths=depths, timing=metrics([index[timing]]))

    mixes = {}
    all_returns = []
    for users, others in ((128, 1), (128, 2), (256, 1)):
        prefix = f"mix-{users}-{others}"
        stages = [index[f"{prefix}-{turn}"] for turn in (0, 1, 2)]
        hits = 0
        changed = 0
        for turn, stage in enumerate(stages):
            rows = by_key(stage["label"])
            assert len(rows) == users * (1 + others)
            for i in range(users):
                key = f"chat-{i}"
                row = rows[key]
                if turn:
                    last = by_key(stages[turn - 1]["label"])[key]
                    hits += row["cached"] >= last["prompt_tokens"] + last["completion_tokens"] - 8
                if turn < 2:
                    source = (refs if turn == 0 else near)[f"turn-{i % 3}"]
                    assert source["prompt_digest"] == row["prompt_digest"]
                    changed += source["output_sha256"] != row["output_sha256"]
        mixes[prefix] = dict(
            returned=2 * users, exact=hits, different_prior_texts=changed,
            first=metrics(stages[:1]), total=metrics(stages[1:]),
            chats=metrics(stages[1:], lambda r: r["key"].startswith("chat-")),
        )
        all_returns.extend(stages[1:])
    totals = Counter()
    for s in samples[1:]:
        totals.update(s["batch"]["metrics"])
    return dict(
        source=hashlib.sha256(raw).hexdigest(),
        inputs=digest([[k, [[r["key"], r["prompt_digest"]] for r in v]] for k, v in requests.items()]),
        controls={k: digest([identity(row) for row in requests[k]]) for k in ("reference", "fresh", "near")},
        scores=observed, errors=errors, mixes=mixes, distances=distances,
        timed=metrics(timings), throughput=metrics(all_returns),
        stress={k: metrics([s]) for k, s in index.items() if k.startswith("common-")},
        intervals={k: [s["start"], s["end"]] for k, s in index.items()},
        workload=[index["reference"]["start"], index["common-new"]["end"]],
        counters=dict(totals), total=metrics(samples[1:]),
    )


if __name__ == "__main__":
    source = Path(sys.argv[1])
    summary = reduce_run(source)
    with source.with_suffix(".json").open("x") as stream:
        print(json.dumps(summary, indent=2), file=stream)
    print("Capture", summary["source"], "discrepancies", len(summary["errors"]))
    for label, workload in summary["mixes"].items():
        print(label, workload["exact"], "/", workload["returned"], workload["chats"]["mean_ms"])
