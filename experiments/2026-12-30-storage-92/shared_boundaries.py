"""Review existing TP1 six-row timings. Only reads saved JSON, never engine logs."""
import argparse
import json
from pathlib import Path
from statistics import fmean

CROSSES = {
    "ffn_off": ("exwith", "exswap"),
    "mapped_ids": ("exida-common", "exidb-common"),
    "reader_delayed": ("exreada", "exreadb"),
}


def read(root, name):
    return json.loads((root / (name + ".json")).read_text())


def groups(root):
    # The per-host summaries have no "-common" suffix. Verify all six
    # rounds and all four machines before comparing their reduced cells.
    logs = [read(root, name.removesuffix("-common") + f"-{i}")["records"]
            for names in CROSSES.values() for name in names for i in range(1, 5)]
    if not all(len(log) == 22 for log in logs):
        raise ValueError("incomplete workload")
    result = {"one-prose": [], "one-code": []}
    for req, records in enumerate(zip(*logs, strict=True), 1):
        keys = ("group", "prompt_tokens", "text_sha256", "spec_decode_num_drafts",
                "spec_decode_num_draft_tokens", "spec_decode_num_accepted_tokens")
        if len({tuple(r[k] for k in keys) for r in records}) == 1:
            group = records[0]["group"]
            if group in result:
                result[group].append(req)
    return result


def crossover(arms, requests):
    if any(row["coverage"] != {"True": row["n"]} for row in arms):
        raise ValueError("incomplete device coverage")
    metrics = ["shared", "through_shared", "wait", "wall"]
    if all("copy" in row["means"][0] for row in arms):
        metrics.extend(("copy", "predict"))
    by_request = {}
    for req in requests:
        cells = [[row["cells"][f"{req}-{i}"] for row in arms] for i in range(4)]
        changes = {}
        for metric in metrics:
            fields = (("to_gate", "router", "join", "handoff", "shared")
                      if metric == "through_shared" else (metric,))
            values = [fmean(sum(cell[k] for k in fields) for cell in pair) for pair in cells]
            normal, altered = values[2] - values[0], values[3] - values[1]
            changes[metric] = (normal, altered, altered - normal)
        by_request[req] = changes
    return {
        "requests": requests,
        "shared_by_request": [by_request[i]["shared"] for i in requests],
        "equal_prompt_mean": {
            k: [fmean(by_request[i][k][j] for i in requests) for j in range(3)]
            for k in metrics
        },
    }


def window(row):
    # 'post' was omitted from the saved layer and depth records. Do not
    # add 'attn' to these intervals and call the result an elapsed time.
    shared = row["shared"]
    to_launch = shared + row["gap"]
    return dict(shared=shared, gap=row["gap"], to_launch=to_launch,
                host_launch=row["host_launch"], outside_host=to_launch - row["host_launch"],
                gate_to_launch=row["gate"] + to_launch)


def mean(rows):
    return {k: fmean(r[k] for r in rows) for k in rows[0]}


def summarize(hosts):
    return dict(mean=mean(hosts), by_host=hosts)


def fixed(pairs):
    if any(p["steps"] != 946 or len(p["layers"]) != 40 for p in pairs):
        raise ValueError("wrong paired sample")
    blocks = [(0, 2), (2, 20), (20, 40), (20, 39), (37, 39), (39, 40)]
    layers = {f"{a}-{b-1}": summarize([
        mean([window(t) for t in p["layers"][a:b]]) for p in pairs]) for a, b in blocks}
    depth = {}
    for b in pairs[0]["depth"]:
        group = [p["depth"][b] for p in pairs]
        if len({r["steps"] for r in group}) != 1:
            raise ValueError("unbalanced depth bins")
        depth[b] = dict(steps_per_host=group[0]["steps"],
                        **summarize([window(r) for r in group]))
    routes = {}
    for name in ("resident", "mixed", "changed"):
        count = sum(p["count"][name] for p in pairs)
        # Each contribution has all 946 steps as denominator.
        contributions = [window(p["contribution"][name]) for p in pairs]
        routes[name] = dict(n=count, mean={k: v * len(pairs) * 946 / count
                                           for k, v in mean(contributions).items()})
    return dict(layers=layers, depth=depth, routes=routes,
                all_steps=summarize([window(p["delta"]) for p in pairs]))


def report(root):
    consistent = groups(root)
    result = {}
    for label, names in CROSSES.items():
        runs = [read(root, n) for n in names]
        result[label] = {g: crossover([r[g] for r in runs], requests)
                         for g, requests in consistent.items()}
    result["fixed_prose"] = fixed([read(root, f"pair-{i}")["one-prose"] for i in range(1, 5)])
    # Source times are milliseconds. Keep counts and request numbers intact.
    def us(value):
        if isinstance(value, dict):
            return {k: us(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [us(v) for v in value]
        return round(value * 1000, 3) if isinstance(value, float) else value
    return dict(units="us", crossover_order=["original", "changed", "interaction"], **us(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="2026-12-30-expert-timing-92/results directory")
    print(json.dumps(report(parser.parse_args().results), indent=2, allow_nan=False))
