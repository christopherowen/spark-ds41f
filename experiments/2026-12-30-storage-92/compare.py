"""Reduce one host's independent ABBA or BAAB boots, retaining all requests."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

DIGEST = "db9431191f3907a9c6359e4c96c9781c69d8d49c9522dc813ec8d94541e17d72"
DRAFT = ("spec_decode_num_drafts", "spec_decode_num_draft_tokens",
         "spec_decode_num_accepted_tokens")
FAILURES = ("Traceback", " ERROR ", "EngineDeadError", "io_uring_submit failed",
            "CUDA error:", "remain unmapped", "stay without memory", "slots unavailable")


def read(path):
    if not (path / "done").exists():
        raise ValueError(f"{path} incomplete")
    boot = json.loads((path / "boot.json").read_text())
    client = (path / "client.json").read_bytes()
    data = json.loads(client)
    pin = data["sonar"]
    if (not pin["pinned"] or pin["dirty"] or data["prompts"] != DIGEST
            or len(data["records"]) != 22 or len(data["batches"]) != 22):
        raise ValueError(f"{path} workload, pin or count mismatch")
    with (path / "engine.txt").open(errors="replace") as log:
        for line in log:
            if any(k in line for k in FAILURES):
                raise ValueError(f"review engine error in {path}")
    samples = [list(map(int, x.split())) for x in (path / "live.mem").read_text().splitlines()]
    if len(samples) < 2:
        raise ValueError("missing memory measurements")
    rows = []
    for i, (r, b) in enumerate(zip(data["records"], data["batches"], strict=True), 1):
        expected = "warm" if i <= 6 else ("one-prose" if i % 2 else "one-code")
        if (r["batch"] != i or r["group"] != expected or not r["ok"]
                or r["completion_tokens"] != 256 or r["reasoning_chars"]
                or not 0 < r["first_s"] < r["last_s"] < math.inf or len(r["text_sha256"]) != 64):
            raise ValueError(f"invalid request {i} on {path}")
        rows.append(dict(group=expected, tokens=r["prompt_tokens"], sha=r["text_sha256"],
                         first=r["first_s"], last=r["last_s"],
                         draft=[b["metrics"][k] for k in DRAFT]))
    return dict(**boot, model=data["model"], pin=pin["revision"], rows=rows,
                min_gib=min(s[1] for s in samples) / 2**20,
                swap_growth_kib=max(s[2] for s in samples) - samples[0][2],
                client_sha256=hashlib.sha256(client).hexdigest())


def rates(rows):
    live = [r for r in rows if r["group"] != "warm"]
    return dict(tok_s=255 * len(live) / sum(r["last"] - r["first"] for r in live),
                first_ms=1000 * statistics.mean(r["first"] for r in live),
                active_s=sum(r["last"] for r in live))


def reduce_runs(runs, order):
    if order not in ("ABBA", "BAAB") or len(runs) != 4:
        raise ValueError("one quartet per host")
    for key in ("host", "model", "image", "profile", "pin"):
        if len({r[key] for r in runs}) != 1:
            raise ValueError(f"different {key}")
    if len({r["container"] for r in runs}) != 4 or any(
            x["boot"] >= y["boot"] for x, y in zip(runs, runs[1:])):
        raise ValueError("need four different boots in chronological order")
    labels = dict(zip(order, runs))
    if labels["A"]["revision"] == labels["B"]["revision"] or any(
            (r["revision"], r["package"]) != (labels[l]["revision"], labels[l]["package"])
            for l, r in zip(order, runs, strict=True)):
        raise ValueError("unexpected treatment sequence")
    mismatch, draft_change = [], []
    for i, rows in enumerate(zip(*(r["rows"] for r in runs), strict=True), 1):
        if len({(r["sha"], r["tokens"], r["group"]) for r in rows}) != 1:
            mismatch.append(i)
        if len({tuple(r["draft"]) for r in rows}) != 1:
            draft_change.append(i)
    groups = {}
    for group in ("one-prose", "one-code", "all"):
        metrics = [rates([r for r in run["rows"] if group == "all" or r["group"] == group])
                   for run in runs]
        pairs = []
        for j in (0, 2):
            a, b = (metrics[j:j+2] if order[j] == "A" else metrics[j:j+2][::-1])
            pairs.append(100 * (b["tok_s"] / a["tok_s"] - 1))
        groups[group] = dict(boots=metrics, gain_pct=pairs, mean_pct=statistics.mean(pairs),
                             half95_pp=12.7062 * statistics.stdev(pairs) / math.sqrt(2))
    return dict(order=order, groups=groups, answer_mismatch=mismatch, draft_change=draft_change,
                boots=[{k: v for k, v in run.items() if k != "rows"} for run in runs])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", choices=("ABBA", "BAAB"))
    parser.add_argument("runs", type=Path, nargs=4)
    args = parser.parse_args()
    result = reduce_runs([read(p) for p in args.runs], args.order)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["answer_mismatch"] or result["draft_change"]:
        raise SystemExit("inspect request differences before interpreting speed")
