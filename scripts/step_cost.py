#!/usr/bin/env python3
"""Where a decode step's wall time goes in one rank's torch profiler trace, per kernel family, and how two differ.

usage:
  step_cost.py --trace TRACE [--steps N] [--decode-only] [--min-requests N] [--top 12] [--count 12]
                               [--min-ms 0.05] [--families FILE] [--markdown] [--json OUT]
  step_cost.py --trace A B --label A=B [--steps N,M] [--decode-only] [--min-requests N] [--top 25]
                               [--families FILE] [--markdown] [--json OUT]
  step_cost.py --trace TRACE --buckets 55,70 [--min-requests N] [--families FILE] [--markdown] [--json OUT]
  step_cost.py --trace TRACE --streams N [--longest 16] [--families FILE] [--markdown] [--json OUT]
  step_cost.py --summary FILE [FILE] [--label A=B] [--top 25] [--count 12] [--min-ms 0.05] [--markdown]
  step_cost.py --inspect TRACE [--families FILE]

Two inputs, the same tables. `--trace` reads one rank's trace (the `rank*.pt.trace.json.gz` a
`--profiler-config` arm writes) and `--summary` reads what `--json` wrote down from one, so the
tables of a recorded run are regenerated from the repository without its trace (traces stay on the
node: `experiments/2026-12-01-profile/receipts/analysis/` holds the summaries of its six).

The tables:

- one trace: every kernel family's ms per step (owned, the row sums, alone) and launches per
  step, the top kernels, and the idle gaps by the kernel that ran last before them;
- two traces (`--trace A B`, or two summaries): per family and kernel, B against A, in ms per step,
  and the check that the kernel deltas and the idle delta add up to the window delta;
- `--buckets e1,e2`: the decode steps of at least `--min-requests` generation requests split by
  their own length (lockstep, drift, ...), every family's owned ms per step per bucket;
- `--streams N`: the steps by kind (full decode, fewer streams, a restart's prefill beside the
  decode), with the kernel union inside each (GPU busy) and the remainder (the host).

Rules (the ones of experiments/2026-12-01-profile-prep/scripts/analyze_trace.py, which this is,
parameterised):

- Kernels are merged into their union (overlapping launches on different streams count once) and
  measured against the trace window, never against a client-side wall time.
- Owned time: each instant counts once, for the running kernel that started first, so the family
  owned times add up to the busy time exactly (experiments/2026-11-17-indexer-decode-share/
  busy_time.py). Row sums double-count the overlaps (PDL, the prefetch kernel beside the others).
- Steps come from the trace itself: the engine's step annotations
  (`execute_context_<reqs>(<tokens>)_generation_<reqs>(<tokens>)`), else `--steps`, else a kernel
  that runs once a step. `--decode-only` leaves prefill-only and mixed steps out, and keeps the
  decode steps of at least `--min-requests` generation requests.
- Families are kernel names by the ordered patterns of the families file (default: beside the
  script); the first pattern that matches a name wins, and a name nothing matches is `other`.
  Extend the file for a new name, not this script.
- Never quote cuda_runtime or cpu_op spans from a profiled trace as host cost: the profiler
  inflates them. gpu_memcpy time is reported beside the kernels and is not part of the union.
- `--grids` (a trace only) tells launches of one kernel name apart by their grid: the MoE
  grouped GEMM serves the gate/up and the down projection under one name, and only the grid
  (N / 128 by tiles) says which is which.
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import heapq
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_FAMILIES = HERE / "kernel-families.json"
STEP_ANNOTATION = re.compile(r"^execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
# Kernels that ran once per engine step on the 1120 line (busy_time.py); counted when a trace has
# no step annotations at all.
STEP_KERNELS = ("mhc_post_collapse_kernel",)
METADATA_KEYS = ("vllm_version", "host_name", "distributedInfo", "traceName")
DEFAULT_BUCKETS = (60.0, 100.0, 160.0)


class Families:
    """Kernel names to families by the ordered patterns of the families file; the first wins."""

    def __init__(self, rules: list[tuple[re.Pattern[str], str]]) -> None:
        self.rules = rules
        self.cache: dict[str, str] = {}

    def of(self, name: str) -> str:
        family = self.cache.get(name)
        if family is None:
            family = next((label for pattern, label in self.rules if pattern.search(name)), "other")
            self.cache[name] = family
        return family


def load_families(path: str | Path) -> Families:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return Families([(re.compile(pattern), label) for pattern, label in document["rules"]])


def read_trace(path: str) -> dict:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def extract(trace: dict, split_grids: bool = False) -> dict:
    """The X events of a trace as sorted lists: kernels (start, end, name, stream), the engine's step
    annotations (start, end, context requests, generation requests), and gpu_memcpy (start, end, name).
    With `split_grids` a kernel's name carries its grid (`name[gx x gy x gz]`), so launches of one
    kernel at different grids are told apart in every table."""
    kernels: list[tuple[float, float, str, object]] = []
    annotations: list[tuple[float, float, int, int]] = []
    memcpy: list[tuple[float, float, str]] = []
    categories: Counter[str] = Counter()
    annotation_names: Counter[str] = Counter()
    for event in trace.get("traceEvents", []):
        if event.get("ph") != "X":
            continue
        category = str(event.get("cat"))
        categories[category] += 1
        duration = event.get("dur")
        if not duration:
            continue
        start = float(event["ts"])
        end = start + float(duration)
        name = str(event.get("name", "?"))
        if split_grids:
            grid = (event.get("args") or {}).get("grid")
            if grid:
                name = f"{name}[{'x'.join(str(int(side)) for side in grid)}]"
        if category == "kernel":
            kernels.append((start, end, name, (event.get("args") or {}).get("stream")))
        elif category == "gpu_memcpy":
            memcpy.append((start, end, name))
        elif category == "user_annotation":
            annotation_names[name] += 1
            match = STEP_ANNOTATION.match(name)
            if match:
                annotations.append((start, end, int(match.group(1)), int(match.group(3))))
    kernels.sort()
    annotations.sort()
    memcpy.sort()
    return {
        "kernels": kernels, "annotations": annotations, "memcpy": memcpy,
        "categories": dict(categories), "annotation_names": dict(annotation_names),
        "meta": {key: trace[key] for key in METADATA_KEYS if key in trace},
    }


def decode_only_groups(kernels: list, annotations: list, min_requests: int = 0) -> tuple[list[list], int, float]:
    """The kernels launched inside decode steps (context requests 0, generation requests above 0, and at
    least --min-requests when given), one list per step: a step owns the kernels that start from its
    annotation to the next step's (its own end for the last). Kernels outside any step and those of
    prefill-only, mixed or too-small steps are left out; their count and summed time come back with
    the groups. Without annotations everything is one group."""
    if not annotations:
        return [kernels], 0, 0.0
    bounds = []
    for index, (start, end, context, generation) in enumerate(annotations):
        finish = annotations[index + 1][0] if index + 1 < len(annotations) else end
        bounds.append((start, finish, context == 0 and generation > 0 and generation >= min_requests))
    groups: list[list] = [[] for entry in bounds if entry[2]]
    decode = [entry for entry in bounds if entry[2]]
    excluded, excluded_us = 0, 0.0
    for start, end, name, stream in kernels:
        step = next((entry for entry in bounds if entry[0] <= start < entry[1]), None)
        if step is None or not step[2]:
            excluded += 1
            excluded_us += end - start
        else:
            groups[decode.index(step)].append((start, end, name, stream))
    return [group for group in groups if group], excluded, excluded_us


def merge_sweeps(sweeps: list[dict]) -> dict:
    """Sweeps of several windows (the decode steps under --decode-only) added up."""
    if len(sweeps) == 1:
        return sweeps[0]
    out = {"busy_us": 0.0, "owned_kernel": defaultdict(float), "owned_family": defaultdict(float),
           "alone_family": defaultdict(float), "gaps": defaultdict(lambda: [0.0, 0.0])}
    for result in sweeps:
        out["busy_us"] += result["busy_us"]
        for key in ("owned_kernel", "owned_family", "alone_family"):
            for name, value in result[key].items():
                out[key][name] += value
        for name, (total, count) in result["gaps"].items():
            out["gaps"][name][0] += total
            out["gaps"][name][1] += count
    out["gaps"] = {name: tuple(value) for name, value in out["gaps"].items()}
    return dict(out)


def sweep(kernels: list, families: Families) -> dict:
    """One pass over the sorted kernel intervals: the union (busy), each kernel's and family's owned
    and alone time, and the idle gaps by the kernel that ran last before each of them."""
    events: list[tuple[float, int, int]] = []
    for index, (start, end, _name, _stream) in enumerate(kernels):
        events.append((start, 0, index))
        events.append((end, 1, index))
    events.sort()
    running: dict[int, int] = {}
    starts: list[tuple[float, int]] = []  # heap of (start, index): its root is the kernel that started first
    ended: set[int] = set()
    owned_kernel: dict[str, float] = defaultdict(float)
    owned_family: dict[str, float] = defaultdict(float)
    alone_family: dict[str, float] = defaultdict(float)
    gaps: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # name -> [us, count]
    busy = 0.0
    last: str | None = None
    in_gap = False
    previous: float | None = None
    for time, kind, index in events:
        if previous is not None and time > previous:
            slice_us = time - previous
            if running:
                while starts and starts[0][1] in ended:
                    heapq.heappop(starts)
                name = kernels[starts[0][1]][2]
                family = families.of(name)
                owned_kernel[name] += slice_us
                owned_family[family] += slice_us
                busy += slice_us
                if len({families.of(kernels[index][2]) for index in running}) == 1:
                    alone_family[family] += slice_us
                in_gap = False
            else:
                if not in_gap:
                    gaps[last][1] += 1
                    in_gap = True
                gaps[last][0] += slice_us
        if kind == 0:
            running[index] = 1
            heapq.heappush(starts, (kernels[index][0], index))
        else:
            running.pop(index, None)
            ended.add(index)
            last = kernels[index][2]
        previous = time
    return {
        "busy_us": busy,
        "owned_kernel": dict(owned_kernel), "owned_family": dict(owned_family),
        "alone_family": dict(alone_family),
        "gaps": {name: tuple(value) for name, value in gaps.items() if name is not None},
    }


def step_count(extracted: dict, requested: float | None, decode_only: bool, min_requests: int = 0) -> tuple[float | None, str, dict]:
    """The steps in the window: --steps when given, else the trace's step annotations (decode steps
    only under --decode-only, of at least --min-requests generation requests), else a kernel that runs
    once a step, else none."""
    annotations = extracted["annotations"]
    decode = sum(1 for item in annotations if item[2] == 0 and item[3] > 0 and item[3] >= min_requests)
    mixed = sum(1 for item in annotations if item[2] > 0 and item[3] > 0)
    prefill = sum(1 for item in annotations if item[3] == 0)
    detail = {"decode": decode, "mixed": mixed, "prefill_only": prefill}
    if requested:
        return requested, "--steps", detail
    if annotations:
        return (decode if decode_only else len(annotations)), "step annotations", detail
    counts = Counter(name.split("[", 1)[0] for _start, _end, name, _stream in extracted["kernels"])
    for name in STEP_KERNELS:
        if counts.get(name):
            detail[f"{name} launches"] = counts[name]
            return counts[name], f"step kernel {name}", detail
    return None, "none", detail


def analyze(path: str, families: Families, decode_only: bool = False, min_requests: int = 0,
            steps: float | None = None, split_grids: bool = False) -> dict:
    """One trace: the window, the steps, every family and kernel per step, the gaps, memcpy."""
    extracted = extract(read_trace(path), split_grids)
    all_kernels = extracted["kernels"]
    if not all_kernels:
        raise SystemExit(f"{path}: no kernel events")
    report: dict = {
        "trace": path, "meta": extracted["meta"], "categories": extracted["categories"],
        "annotation_names": extracted["annotation_names"],
        "window": {
            "first_ts": all_kernels[0][0], "window_us": all_kernels[-1][1] - all_kernels[0][0],
            "launches": len(all_kernels),
            "streams": len({stream for _start, _end, _name, stream in all_kernels}),
        },
        "decode_only": bool(decode_only),
    }
    # Under --decode-only the window is the decode steps' own spans added up (first to last kept
    # kernel of each step), and each step is swept alone: the time of the steps left out is neither
    # busy nor idle here.
    groups, excluded, excluded_us = ([all_kernels], 0, 0.0)
    if decode_only:
        groups, excluded, excluded_us = decode_only_groups(all_kernels, extracted["annotations"], min_requests)
        report["excluded"] = {"kernels": excluded, "sum_us": excluded_us, "min_requests": min_requests}
        if not groups:
            raise SystemExit(f"{path}: no kernel inside a decode step")
    kernels = [kernel for group in groups for kernel in group]
    # groups are sorted by start, so a group's first kernel holds its first start; the last end is
    # the maximum, not the last kernel's own end (a later start can end earlier).
    window_us = sum(max(end for _start, end, _name, _stream in group) - group[0][0] for group in groups)
    report["window"].update(window_us=window_us, launches=len(kernels))
    step_total, source, detail = step_count(extracted, steps, decode_only, min_requests)
    report["steps"] = {"count": step_total, "source": source, **detail}
    result = merge_sweeps([sweep(group, families) for group in groups])
    sums_kernel: dict[str, float] = defaultdict(float)
    counts_kernel: Counter[str] = Counter()
    for start, end, name, _stream in kernels:
        sums_kernel[name] += end - start
        counts_kernel[name] += 1
    families_sum: dict[str, float] = defaultdict(float)
    families_launches: Counter[str] = Counter()
    for name, total in sums_kernel.items():
        families_sum[families.of(name)] += total
        families_launches[families.of(name)] += counts_kernel[name]
    idle_us = window_us - result["busy_us"]
    per = lambda us: (us / step_total / 1000.0) if step_total else None  # noqa: E731 - ms per step
    report.update({
        "per_step": {
            "window_ms": per(window_us), "busy_ms": per(result["busy_us"]), "idle_ms": per(idle_us),
            "launches": (len(kernels) / step_total) if step_total else None,
        },
        "idle_share": idle_us / window_us,
        "families": {
            label: {
                "sum_ms": per(families_sum[label]), "owned_ms": per(result["owned_family"].get(label, 0.0)),
                "alone_ms": per(result["alone_family"].get(label, 0.0)),
                "launches": (families_launches[label] / step_total) if step_total else None,
            }
            for label in sorted(families_sum)
        },
        "kernels": sorted(
            (
                {
                    "name": name, "family": families.of(name), "launches": counts_kernel[name],
                    "sum_ms": per(total), "owned_ms": per(result["owned_kernel"].get(name, 0.0)),
                }
                for name, total in sums_kernel.items()
            ),
            key=lambda row: -(row["owned_ms"] or 0.0),
        ),
        "gaps": sorted(
            (
                {
                    "before": name, "family": families.of(name), "count": int(gap_count),
                    "idle_ms": per(total), "per_step": (gap_count / step_total) if step_total else None,
                }
                for name, (total, gap_count) in result["gaps"].items()
            ),
            key=lambda row: -(row["idle_ms"] or 0.0),
        ),
        "memcpy": {
            "count": len(extracted["memcpy"]),
            "sum_ms": per(sum(end - start for start, end, _name in extracted["memcpy"])),
        },
    })
    return report


def by_span(path: str, families: Families, min_requests: int = 0, edges=DEFAULT_BUCKETS) -> dict:
    """One trace's decode steps of at least `min_requests` generation requests, bucketed by their own
    length (first to last kernel inside the step annotation): steps, mean length, kernel union,
    launches and every family's owned and summed ms per step, per bucket; then the last bucket
    against the first."""
    edges = tuple(float(value) for value in edges)
    extracted = extract(read_trace(path))
    annotations = extracted["annotations"]
    kernels = extracted["kernels"]
    bounds = []
    for index, (start, end, context, generation) in enumerate(annotations):
        finish = annotations[index + 1][0] if index + 1 < len(annotations) else end
        bounds.append((start, finish, context, generation))
    groups: dict[int, list] = defaultdict(list)
    spans: dict[int, list] = defaultdict(list)
    labels = [f"< {edge:g} ms" for edge in edges] + [f">= {edges[-1]:g} ms"]
    kept = {index: (start, finish, generation) for index, (start, finish, context, generation) in enumerate(bounds)
            if context == 0 and generation >= max(min_requests, 1)}
    order = sorted(kept, key=lambda index: kept[index][0])
    starts = [kept[index][0] for index in order]
    per_step: dict[int, list] = defaultdict(list)
    for start, end, name, stream in kernels:
        position = bisect.bisect_right(starts, start) - 1
        if position < 0:
            continue
        index = order[position]
        if start < kept[index][1]:
            per_step[index].append((start, end, name, stream))
    for index, group in per_step.items():
        span_ms = (max(end for _s, end, _n, _st in group) - min(start for start, _e, _n, _st in group)) / 1000.0
        bucket = next((i for i, edge in enumerate(edges) if span_ms < edge), len(edges))
        groups[bucket].extend(group)
        spans[bucket].append(span_ms)
    out = {"trace": path, "min_requests": min_requests, "kept_steps": len(kept), "steps_with_kernels": len(per_step),
           "annotation_names": extracted["annotation_names"], "buckets": []}
    all_families: set[str] = set()
    for bucket in sorted(groups):
        group = sorted(groups[bucket])
        result = sweep(group, families)
        steps = float(len(spans[bucket]))
        sums: dict[str, float] = defaultdict(float)
        for start, end, name, _stream in group:
            sums[families.of(name)] += end - start
        owned = {label: result["owned_family"].get(label, 0.0) / steps / 1000.0 for label in sums}
        all_families.update(sums)
        out["buckets"].append({"bucket": labels[bucket], "steps": int(steps), "mean_span_ms": sum(spans[bucket]) / steps,
                               "min_span_ms": min(spans[bucket]), "max_span_ms": max(spans[bucket]),
                               "busy_ms": result["busy_us"] / steps / 1000.0, "launches": len(group) / steps,
                               "owned_ms": owned, "sum_ms": {label: value / steps / 1000.0 for label, value in sums.items()}})
    if out["buckets"]:
        first, last = out["buckets"][0], out["buckets"][-1]
        deltas = sorted(((label, last["owned_ms"].get(label, 0.0) - first["owned_ms"].get(label, 0.0))
                         for label in sorted(all_families)), key=lambda item: -item[1])
        total = sum(delta for _label, delta in deltas)
        out["delta_last_minus_first"] = {"kernels_ms": total, "span_ms": last["mean_span_ms"] - first["mean_span_ms"],
                                         "families": dict(deltas)}
    return out


def kinds(path: str, streams: int, longest: int = 16) -> dict:
    """One trace's steps by kind with their period (annotation start to the next step's start), the
    kernel union inside it (GPU busy) and the remainder (GPU idle: the host); the mixed steps (a
    restart's prefill beside the decode) one by one, longest first."""
    events = read_trace(path)["traceEvents"]
    steps = sorted((float(e["ts"]), float(e["ts"]) + float(e["dur"]), e["name"]) for e in events
                   if e.get("ph") == "X" and e.get("cat") == "user_annotation" and STEP_ANNOTATION.search(e.get("name", "")))
    kernels = sorted((float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in events
                     if e.get("ph") == "X" and e.get("cat") == "kernel" and e.get("dur"))
    kernel_starts = [start for start, _end in kernels]
    window_ms = (steps[-1][1] - steps[0][0]) / 1000.0 if steps else 0.0
    n = streams
    rows = []
    for index, (start, end, name) in enumerate(steps):
        match = STEP_ANNOTATION.search(name)
        context, context_tokens, generation, generation_tokens = (int(match.group(i)) for i in (1, 2, 3, 4))
        finish = steps[index + 1][0] if index + 1 < len(steps) else end
        if generation == 0:
            kind = "prefill-only"
        elif context > 0:
            kind = f"mixed: prefill of {context} request(s), {context_tokens} tokens, beside {generation} decoding"
        elif generation == n:
            kind = f"decode, full {n} streams"
        else:
            kind = f"decode, {generation} stream(s)"
        busy, last_end, position = 0.0, start, bisect.bisect_left(kernel_starts, start)
        while position < len(kernels) and kernels[position][0] < finish:
            begin, stop = kernels[position]
            if stop > last_end:
                busy += min(stop, finish) - max(begin, last_end)
                last_end = min(stop, finish)
            position += 1
        rows.append({"period_ms": (finish - start) / 1000.0, "context": context, "context_tokens": context_tokens,
                     "generation": generation, "generation_tokens": generation_tokens, "kind": kind,
                     "busy_ms": busy / 1000.0, "idle_ms": (finish - start) / 1000.0 - busy / 1000.0})
    groups: dict[str, list] = defaultdict(list)
    for row in rows:
        groups["mixed (a restart's prefill beside the decode)" if row["kind"].startswith("mixed") else row["kind"]].append(row)
    out = {"trace": path, "streams": n, "window_ms": window_ms, "steps": len(rows), "kinds": [], "mixed": []}
    for kind, items in sorted(groups.items(), key=lambda item: -sum(row["period_ms"] for row in item[1])):
        periods = [row["period_ms"] for row in items]
        share = sum(periods) / window_ms if window_ms else 0.0
        out["kinds"].append({"kind": kind, "steps": len(items), "mean_ms": statistics.mean(periods), "median_ms": statistics.median(periods),
                             "min_ms": min(periods), "max_ms": max(periods), "busy_ms": sum(row["busy_ms"] for row in items),
                             "idle_ms": sum(row["idle_ms"] for row in items), "share": share})
    mixed = [row for row in rows if row["kind"].startswith("mixed")]
    out["mixed"] = sorted(mixed, key=lambda row: -row["period_ms"])[:longest]
    return out


def diff_reports(a: dict, b: dict, top: int, label_a: str = "A", label_b: str = "B") -> dict:
    """B against A, per step: every family by owned time, the top kernels by |Δ| (the rest summed),
    the idle gaps by the kernel before them, and the check that the deltas add up to the window's.
    Pure: the same two reports give the same diff, so a diff is always rebuilt from its two sides."""
    sa, sb = a["steps"]["count"], b["steps"]["count"]
    if not sa or not sb:
        raise SystemExit("both traces need a step count (annotations, --steps or a step kernel)")
    pa, pb = a["per_step"], b["per_step"]
    out: dict = {"a": label_a, "b": label_b}
    rows = []
    for label in sorted(set(a["families"]) | set(b["families"])):
        ra, rb = a["families"].get(label, {}), b["families"].get(label, {})
        rows.append({
            "family": label, "a_owned": ra.get("owned_ms") or 0.0, "b_owned": rb.get("owned_ms") or 0.0,
            "a_launches": ra.get("launches"), "b_launches": rb.get("launches"),
            "a_sum": ra.get("sum_ms") or 0.0, "b_sum": rb.get("sum_ms") or 0.0,
        })
    rows.sort(key=lambda row: (-(row["b_owned"] - row["a_owned"]), row["family"]))
    out["families"] = rows
    ka = {row["name"]: row for row in a["kernels"]}
    kb = {row["name"]: row for row in b["kernels"]}
    rows = []
    for name in sorted(set(ka) | set(kb)):
        ra, rb = ka.get(name), kb.get(name)
        rows.append({
            "name": name, "family": (ra or rb)["family"],
            "a_owned": (ra["owned_ms"] if ra else 0.0) or 0.0, "b_owned": (rb["owned_ms"] if rb else 0.0) or 0.0,
            "a_launches": ra["launches"] / sa if ra else 0.0, "b_launches": rb["launches"] / sb if rb else 0.0,
        })
    rows.sort(key=lambda row: (-abs(row["b_owned"] - row["a_owned"]), row["name"]))
    kept, rest = rows[:top], rows[top:]
    out["kernels"], out["rest"] = kept, rest
    ga = {row["before"]: row for row in a["gaps"]}
    gb = {row["before"]: row for row in b["gaps"]}
    rows = []
    for name in sorted(set(ga) | set(gb)):
        ra, rb = ga.get(name), gb.get(name)
        rows.append({
            "before": name, "family": (ra or rb)["family"],
            "a_idle": (ra["idle_ms"] if ra else 0.0) or 0.0, "b_idle": (rb["idle_ms"] if rb else 0.0) or 0.0,
            "a_per_step": (ra["per_step"] if ra else 0.0) or 0.0, "b_per_step": (rb["per_step"] if rb else 0.0) or 0.0,
        })
    rows.sort(key=lambda row: (-(row["b_idle"] - row["a_idle"]), row["before"]))
    out["gaps"] = rows
    kernel_delta = sum(row["b_owned"] - row["a_owned"] for row in out["kernels"] + out["rest"])
    idle_delta = pb["idle_ms"] - pa["idle_ms"]
    window_delta = pb["window_ms"] - pa["window_ms"]
    out["check"] = {"kernels_ms": kernel_delta, "idle_ms": idle_delta, "window_ms": window_delta}
    return out


def fmt(value, width: int = 10, digits: int = 3) -> str:
    if value is None:
        return " " * (width - 1) + "-"
    return f"{value:{width}.{digits}f}"


def signed(value: float, digits: int = 3) -> str:
    """A signed number for a table cell: +46.407, -0.005, 0.000 (never -0.000)."""
    text = f"{value:+.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


def thousands(value: float) -> str:
    return f"{value:,.0f}"


# ---- text: the analyser's own tables, from a summary -------------------------------------


def render_single(report: dict, kernel_count: int = 12, min_ms: float = 0.05, top: int = 12) -> str:
    meta = report["meta"]
    distributed = meta.get("distributedInfo") or {}
    lines = [f"trace: {report['trace']}"]
    lines.append(f"  vllm {meta.get('vllm_version', '?')} on {meta.get('host_name', '?')}, "
                 f"rank {distributed.get('rank', '?')} of {distributed.get('world_size', '?')}; events: "
                 + ", ".join(f"{key}={value}" for key, value in sorted(report["categories"].items())))
    if report["annotation_names"]:
        lines.append("  step annotations: " + ", ".join(f"{number} x {name[:60]}" for name, number in
                                                        sorted(report["annotation_names"].items(), key=lambda kv: -kv[1])[:6]))
    window = report["window"]
    steps = report["steps"]
    per = report["per_step"]
    # The stepless report's diagnostic before anything multiplies a per-step number by the None count.
    if steps["count"] is None:
        lines.append("steps: none found (no step annotation, no --steps, no step kernel): per-step numbers need --steps")
        return "\n".join(lines)
    lines.append(f"window: {window['window_us'] / 1000:.1f} ms from the first kernel to the last; GPU busy (kernel union) "
                 f"{per['busy_ms'] * steps['count']:.1f} ms, idle {per['idle_ms'] * steps['count']:.1f} ms "
                 f"({100 * report['idle_share']:.2f} %); {window['launches']:,} launches on {window['streams']} streams"
                 + (f"; --decode-only left out {report['excluded']['kernels']:,} kernels "
                    f"({report['excluded']['sum_us'] / 1000:.1f} ms)" if report["decode_only"] else ""))
    lines.append(f"steps: {steps['count']:g} from {steps['source']} "
                 f"(decode {steps['decode']}, mixed {steps['mixed']}, prefill-only {steps['prefill_only']})")
    lines.append(f"per step: window {per['window_ms']:.2f} ms, busy {per['busy_ms']:.2f} ms, idle {per['idle_ms']:.2f} ms, "
                 f"{per['launches']:.1f} launches; memcpy {report['memcpy']['sum_ms']:.3f} ms over "
                 f"{report['memcpy']['count'] / steps['count']:.1f} copies (not in the union)")
    lines.append("families per step (owned: each instant to the kernel that started first, so owned adds up to busy; "
                 "sum: row sums; alone: no other family running):")
    lines.append(f"  {'owned ms':>9}  {'sum ms':>9}  {'alone ms':>9}  {'launches':>8}  {'busy':>6}  family")
    for label, row in sorted(report["families"].items(), key=lambda item: (-(item[1]["owned_ms"] or 0.0), item[0])):
        share = 100 * row["owned_ms"] / per["busy_ms"] if per["busy_ms"] else 0.0
        lines.append(f"  {fmt(row['owned_ms'], 9)}  {fmt(row['sum_ms'], 9)}  {fmt(row['alone_ms'], 9)}  "
                     f"{fmt(row['launches'], 8, 1)}  {share:5.1f} %  {label}")
    lines.append(f"kernels per step by owned time (top {kernel_count}):")
    lines.append(f"  {'owned ms':>9}  {'sum ms':>9}  {'launches':>8}  family / kernel")
    for row in report["kernels"][:kernel_count]:
        lines.append(f"  {fmt(row['owned_ms'], 9)}  {fmt(row['sum_ms'], 9)}  {fmt(row['launches'] / steps['count'], 8, 1)}  "
                     f"[{row['family']}] {row['name'][:100]}")
    lines.append(f"idle gaps of at least {min_ms} ms, by the kernel that ran last before the gap (top {top}):")
    lines.append(f"  {'idle ms':>9}  {'gaps/step':>9}  {'mean us':>8}  kernel before the gap")
    shown = 0
    steps = report["steps"]["count"]
    for row in report["gaps"]:
        # The threshold orders known per-step ms only: a None idle_ms row is kept (fmt prints
        # its dash, like the sort at L339 does).
        if row["idle_ms"] is not None and row["idle_ms"] < min_ms:
            continue
        mean_us = (1000 * row["idle_ms"] * steps / row["count"]
                   if row["idle_ms"] is not None and row["count"] and steps else None)
        lines.append(f"  {fmt(row['idle_ms'], 9)}  {fmt(row['per_step'], 9, 3)}  "
                     f"{fmt(mean_us, 8, 1)}  "
                     f"[{row['family']}] {row['before'][:90]}")
        shown += 1
        if shown >= top:
            break
    if not shown:
        lines.append("  (none)")
    return "\n".join(lines)


def render_diff(a: dict, b: dict, label_a: str, label_b: str, top: int) -> str:
    sa, sb = a["steps"]["count"], b["steps"]["count"]
    if not sa or not sb:
        raise SystemExit("both traces need a step count (annotations, --steps or a step kernel)")
    pa, pb = a["per_step"], b["per_step"]
    out = diff_reports(a, b, top, label_a, label_b)
    lines = [f"diff: A = {label_a} ({a['trace']}), steps {sa:g} from {a['steps']['source']}",
             f"      B = {label_b} ({b['trace']}), steps {sb:g} from {b['steps']['source']}",
             "per step:            A          B          Δ"]
    for name, key in (("window ms", "window_ms"), ("busy ms", "busy_ms"), ("idle ms", "idle_ms")):
        lines.append(f"  {name:<12} {fmt(pa[key], 10):>10}  {fmt(pb[key], 10):>10}  {fmt(pb[key] - pa[key], 10):>10}")
    lines.append(f"  {'launches':<12} {fmt(pa['launches'], 10, 1):>10}  {fmt(pb['launches'], 10, 1):>10}  "
                 f"{fmt(pb['launches'] - pa['launches'], 10, 1):>10}")
    lines.append("families by owned ms per step, Δ sorted (B - A):")
    lines.append(f"  {'Δ ms/step':>10}  {'A owned':>9}  {'B owned':>9}  {'Δ launches':>10}  {'A sum':>9}  {'B sum':>9}  family")
    for row in out["families"]:
        delta_l = None if row["a_launches"] is None or row["b_launches"] is None else row["b_launches"] - row["a_launches"]
        lines.append(f"  {fmt(row['b_owned'] - row['a_owned'], 10):>10}  {fmt(row['a_owned'], 9)}  {fmt(row['b_owned'], 9)}  "
                     f"{fmt(delta_l, 10, 1)}  {fmt(row['a_sum'], 9)}  {fmt(row['b_sum'], 9)}  {row['family']}")
    kept, rest = out["kernels"], out["rest"]
    lines.append(f"kernels by owned ms per step, Δ sorted (top {top}; the rest summed):")
    lines.append(f"  {'Δ ms/step':>10}  {'A owned':>9}  {'B owned':>9}  {'A/step':>8}  {'B/step':>8}  family / kernel")
    for row in kept:
        lines.append(f"  {fmt(row['b_owned'] - row['a_owned'], 10):>10}  {fmt(row['a_owned'], 9)}  {fmt(row['b_owned'], 9)}  "
                     f"{fmt(row['a_launches'], 8, 1)}  {fmt(row['b_launches'], 8, 1)}  [{row['family']}] {row['name'][:88]}")
    if rest:
        a_rest = sum(row["a_owned"] for row in rest)
        b_rest = sum(row["b_owned"] for row in rest)
        lines.append(f"  {fmt(b_rest - a_rest, 10):>10}  {fmt(a_rest, 9)}  {fmt(b_rest, 9)}  "
                     f"{fmt(sum(row['a_launches'] for row in rest), 8, 1)}  {fmt(sum(row['b_launches'] for row in rest), 8, 1)}  "
                     f"the other {len(rest)} kernels")
    lines.append("idle gaps per step by the kernel that ran last before them, Δ sorted (top 12):")
    lines.append(f"  {'Δ ms/step':>10}  {'A idle':>9}  {'B idle':>9}  {'A gaps':>8}  {'B gaps':>8}  kernel before the gap")
    for row in out["gaps"][:12]:
        lines.append(f"  {fmt(row['b_idle'] - row['a_idle'], 10):>10}  {fmt(row['a_idle'], 9)}  {fmt(row['b_idle'], 9)}  "
                     f"{fmt(row['a_per_step'], 8, 3)}  {fmt(row['b_per_step'], 8, 3)}  [{row['family']}] {row['before'][:80]}")
    check = out["check"]
    lines.append(f"check: Σ kernel Δ {check['kernels_ms']:+.2f} + idle Δ {check['idle_ms']:+.2f} = "
                 f"{check['kernels_ms'] + check['idle_ms']:+.2f} against the window Δ {check['window_ms']:+.2f} ms per step")
    return "\n".join(lines)


def span_families(out: dict) -> list[str]:
    """The families of a by-span summary, the ones the last bucket pays most for first."""
    last = out["buckets"][-1]["owned_ms"] if out["buckets"] else {}
    every = set().union(*(bucket["owned_ms"] for bucket in out["buckets"])) if out["buckets"] else set()
    return sorted(every, key=lambda label: (-last.get(label, 0.0), -max(bucket["owned_ms"].get(label, 0.0) for bucket in out["buckets"]), label))


def render_by_span(out: dict) -> str:
    buckets = out["buckets"]
    lines = [f"trace: {out['trace']}",
             f"decode steps of at least {out['min_requests']} generation requests: {out['kept_steps']} ({out['steps_with_kernels']} with kernels); "
             f"buckets by step length: {', '.join(bucket['bucket'] for bucket in buckets)}", "",
             "steps per bucket, their own length and the kernel union:",
             f"  {'bucket':>10}  {'steps':>5}  {'span ms':>8}  {'min':>6}  {'max':>6}  {'busy ms':>8}  {'launches':>8}"]
    for row in buckets:
        lines.append(f"  {row['bucket']:>10}  {row['steps']:>5}  {row['mean_span_ms']:>8.1f}  {row['min_span_ms']:>6.1f}  "
                     f"{row['max_span_ms']:>6.1f}  {row['busy_ms']:>8.1f}  {row['launches']:>8.1f}")
    if not buckets:
        return "\n".join(lines)
    labels = span_families(out)
    lines += ["", "families by owned ms per step (each instant to the running kernel that started first):",
              "  " + f"{'family':<30}" + "".join(f"{row['bucket']:>14}" for row in buckets)]
    for label in labels:
        lines.append("  " + f"{label:<30}" + "".join(f"{row['owned_ms'].get(label, 0.0):>14.3f}" for row in buckets))
    first, last = buckets[0], buckets[-1]
    delta = out["delta_last_minus_first"]
    lines += ["", f"Δ per step, {last['bucket']} minus {first['bucket']} (steps {last['steps']} against {first['steps']}):",
              f"  {'Δ ms/step':>10}  {first['bucket']:>12}  {last['bucket']:>12}  family"]
    for label, change in delta["families"].items():
        lines.append(f"  {change:>10.3f}  {first['owned_ms'].get(label, 0.0):>12.3f}  {last['owned_ms'].get(label, 0.0):>12.3f}  {label}")
    lines.append(f"  Σ kernel Δ {delta['kernels_ms']:+.3f} against the span Δ {delta['span_ms']:+.3f} ms per step")
    return "\n".join(lines)


def render_kinds(out: dict) -> str:
    lines = [f"trace: {out['trace']}"]
    rows = out["kinds"]
    if rows and "busy_ms" not in rows[0]:
        # An earlier step_kinds.py, before the window added the kernel union inside each step:
        # the periods alone, every distinct annotation its own row.
        lines += [f"steps {out['steps']} over {out['window_ms']:.0f} ms; by kind (period = annotation start to the next step's start):",
                  f"  {'steps':>5}  {'period ms':>10}  {'median':>7}  {'min':>6}  {'max':>7}  {'share':>6}  kind"]
        for row in rows:
            lines.append(f"  {row['steps']:>5}  {row['mean_ms']:>10.1f}  {row['median_ms']:>7.1f}  {row['min_ms']:>6.1f}  "
                         f"{row['max_ms']:>7.1f}  {100 * row['share']:>5.1f}%  {row['kind']}")
        return "\n".join(lines)
    lines += [f"steps {out['steps']} over {out['window_ms']:.0f} ms; by kind (period = annotation start to the next step's start; "
              f"GPU busy = kernel union inside it):",
              f"  {'steps':>5}  {'period ms':>10}  {'median':>7}  {'min':>6}  {'max':>7}  {'GPU busy':>9}  {'GPU idle':>9}  {'share':>6}  kind"]
    for row in rows:
        lines.append(f"  {row['steps']:>5}  {row['mean_ms']:>10.1f}  {row['median_ms']:>7.1f}  {row['min_ms']:>6.1f}  "
                     f"{row['max_ms']:>7.1f}  {row['busy_ms'] / 1000:>8.2f}s  {row['idle_ms'] / 1000:>8.2f}s  "
                     f"{100 * row['share']:>5.1f}%  {row['kind']}")
    mixed = out.get("mixed", [])
    mixed_total = sum(row["steps"] for row in rows if row["kind"].startswith("mixed"))
    if mixed_total:
        lines.append(f"mixed steps one by one, longest first (top {len(mixed)} of {mixed_total}):")
        lines.append(f"  {'context':>8} {'gen':>4} {'span ms':>8} {'GPU busy':>9} {'GPU idle':>9}  step")
        for row in mixed:
            lines.append(f"  {row['context_tokens']:>8} {row['generation']:>4} {row['period_ms']:>8.1f} {row['busy_ms']:>9.1f} {row['idle_ms']:>9.1f}  {row['kind']}")
    return "\n".join(lines)


# ---- markdown: the tables the READMEs carry, from the same summaries -----------------------


def markdown_single(report: dict, top: int = 12) -> str:
    steps, per = report["steps"], report["per_step"]
    if steps["count"] is None:
        return ("steps: none found (no step annotation, no --steps, no step kernel): per-step numbers need --steps")
    lines = [f"trace `{Path(report['trace']).name}`: {steps['count']:g} steps from {steps['source']}; per step window "
             f"{per['window_ms']:.3f} ms, busy {per['busy_ms']:.3f} ms, idle {per['idle_ms']:.3f} ms, {per['launches']:.1f} launches", "",
             "| family | owned ms/step | sum ms/step | alone ms/step | launches/step | share of busy |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    rows = sorted(report["families"].items(), key=lambda item: (-(item[1]["owned_ms"] or 0.0), item[0]))
    for label, row in rows[:top]:
        share = 100 * row["owned_ms"] / per["busy_ms"] if per["busy_ms"] else 0.0
        lines.append(f"| {label} | {row['owned_ms']:.3f} | {row['sum_ms']:.3f} | {row['alone_ms']:.3f} | {row['launches']:.1f} | {share:.1f} % |")
    if len(rows) > top:
        rest = rows[top:]
        lines.append(f"| all other {len(rest)} families | {sum(row['owned_ms'] for _label, row in rest):.3f} | | | | |")
    return "\n".join(lines)


def markdown_diff(a: dict, b: dict, label_a: str, label_b: str, top: int = 10) -> str:
    # The stepless diagnostic before diff_reports's own stop, naming the side (or sides)
    # that has no step count.
    missing = [label for label, side in ((label_a, a), (label_b, b)) if side["steps"]["count"] is None]
    if missing:
        return ("steps: none found (no step annotation, no --steps, no step kernel): per-step numbers need --steps"
                f" ({', '.join(missing)})"
                + (" (both sides)" if len(missing) == 2 else ""))
    pa, pb = a["per_step"], b["per_step"]
    diff = diff_reports(a, b, top, label_a, label_b)
    lines = [f"A = {label_a} ({a['steps']['count']:g} steps, {pa['window_ms']:.3f} ms a step), "
             f"B = {label_b} ({b['steps']['count']:g} steps, {pb['window_ms']:.3f} ms a step). Owned ms per step: each instant to "
             f"the running kernel that started first, so the families add up to the busy time. A sum and B sum are the row sums.", "",
             f"| Δ ms/step | {label_a} owned | {label_b} owned | Δ launches | {label_a} sum | {label_b} sum | family |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    rows = sorted(diff["families"], key=lambda row: (-abs(row["b_owned"] - row["a_owned"]), row["family"]))
    for row in rows[:top]:
        delta_l = None if row["a_launches"] is None or row["b_launches"] is None else row["b_launches"] - row["a_launches"]
        lines.append(f"| {signed(row['b_owned'] - row['a_owned'])} | {row['a_owned']:.3f} | {row['b_owned']:.3f} | "
                     f"{signed(delta_l, 1) if delta_l is not None else ''} | {row['a_sum']:.3f} | {row['b_sum']:.3f} | {row['family']} |")
    rest = rows[top:]
    if rest:
        by_change = sorted(rest, key=lambda row: row["b_owned"] - row["a_owned"])
        within = max(abs(row["b_owned"] - row["a_owned"]) for row in rest)
        notes = []
        if by_change[-1]["b_owned"] - by_change[-1]["a_owned"] > 0:
            notes.append(f"{by_change[-1]['family']} {signed(by_change[-1]['b_owned'] - by_change[-1]['a_owned'])}")
        if by_change[0]["b_owned"] - by_change[0]["a_owned"] < 0:
            notes.append(f"{by_change[0]['family']} {signed(by_change[0]['b_owned'] - by_change[0]['a_owned'])}")
        lines.append(f"| | | | | | | all other {len(rest)} families: each within {within:.3f}"
                     + (f" ({', '.join(notes)})" if notes else "") + " |")
    check = diff["check"]
    lines.append(f"| window {signed(check['window_ms'])} | {pa['window_ms']:.3f} | {pb['window_ms']:.3f} | "
                 f"{signed(pb['launches'] - pa['launches'], 1)} launches | | | idle {signed(pa['idle_ms'])} / {signed(pb['idle_ms'])} |")
    lines += ["", f"Σ kernel Δ {check['kernels_ms']:+.2f} + idle Δ {check['idle_ms']:+.2f} = {check['kernels_ms'] + check['idle_ms']:+.2f} "
              f"against the window Δ {check['window_ms']:+.2f} ms per step."]
    return "\n".join(lines)


def markdown_by_span(out: dict, columns: int = 9) -> str:
    buckets = out["buckets"]
    labels = span_families(out)[:columns]
    lines = ["| steps | own length ms | " + " | ".join(labels) + " | launches |",
             "| ---: | ---: | " + " | ".join("---:" for _label in labels) + " | ---: |"]
    for row in buckets:
        lines.append(f"| {row['steps']} ({row['bucket']}) | {row['mean_span_ms']:.2f} | "
                     + " | ".join(f"{row['owned_ms'].get(label, 0.0):.2f}" for label in labels)
                     + f" | {thousands(row['launches'])} |")
    if not buckets:
        return "\n".join(lines)
    first, last = buckets[0], buckets[-1]
    delta = out["delta_last_minus_first"]
    lines.append(f"| Δ {last['bucket']} − {first['bucket']} | {signed(delta['span_ms'], 2)} | "
                 + " | ".join(signed(last["owned_ms"].get(label, 0.0) - first["owned_ms"].get(label, 0.0), 2) for label in labels)
                 + " | |")
    lines += ["", f"Σ kernel Δ {delta['kernels_ms']:+.3f} against the span Δ {delta['span_ms']:+.3f} ms per step."]
    return "\n".join(lines)


def markdown_kinds(out: dict) -> str:
    lines = ["| kind | steps | period ms | median | min | max | GPU busy | GPU idle | share |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in out["kinds"]:
        lines.append(f"| {row['kind']} | {row['steps']} | {row['mean_ms']:.1f} | {row['median_ms']:.1f} | {row['min_ms']:.1f} | "
                     f"{row['max_ms']:.1f} | {row['busy_ms'] / 1000:.2f} s | {row['idle_ms'] / 1000:.2f} s | {100 * row['share']:.1f} % |")
    if out["mixed"]:
        lines += ["", "Mixed steps (a restart's prefill beside the decode), longest first:", "",
                  "| context tokens | decoding | span ms | GPU busy | GPU idle |", "| ---: | ---: | ---: | ---: | ---: |"]
        for row in out["mixed"]:
            lines.append(f"| {row['context_tokens']} | {row['generation']} | {row['period_ms']:.1f} | {row['busy_ms']:.1f} | {row['idle_ms']:.1f} |")
    return "\n".join(lines)


def inspect(path: str, families: Families, min_requests: int = 0) -> str:
    """What a trace holds, so the step-count source and the family rules can be judged before analysis."""
    extracted = extract(read_trace(path))
    kernels = extracted["kernels"]
    meta = extracted["meta"]
    distributed = meta.get("distributedInfo") or {}
    lines = [f"trace: {path}",
             f"  vllm {meta.get('vllm_version', '?')} on {meta.get('host_name', '?')}, "
             f"rank {distributed.get('rank', '?')} of {distributed.get('world_size', '?')}; trace name {meta.get('traceName')}",
             "  X events by category: " + ", ".join(f"{key}={value}" for key, value in sorted(extracted["categories"].items())),
             f"  {len(kernels):,} kernels, {(max(end for _s, end, _n, _st in kernels) - kernels[0][0]) / 1000:.1f} ms window, "
             f"streams {sorted({stream for _s, _e, _n, stream in kernels})}"]
    if extracted["annotation_names"]:
        lines.append("  user annotations: " + ", ".join(f"{count} x {name[:70]}" for name, count in
                                                        sorted(extracted["annotation_names"].items(), key=lambda kv: -kv[1])[:10]))
    else:
        lines.append("  user annotations: none")
    steps, source, detail = step_count(extracted, None, False, min_requests)
    decode_steps, _, decode_detail = step_count(extracted, None, True, min_requests)
    lines.append(f"  steps: {steps if steps is not None else 'none'} from {source} under --decode-only: {decode_steps}; {detail}; "
                 f"decode steps of at least {min_requests} generation requests: {decode_detail['decode']}")
    counts = Counter(name for _start, _end, name, _stream in kernels)
    sums: dict[str, float] = defaultdict(float)
    for start, end, name, _stream in kernels:
        sums[name] += end - start
    lines.append(f"  {len(counts)} kernel names; the top 25 by summed time (row sums, overlaps counted):")
    for name, total in sorted(sums.items(), key=lambda item: -item[1])[:25]:
        lines.append(f"    {total / 1000:10.1f} ms {counts[name]:8d} x  [{families.of(name)}] {name[:90]}")
    others = [name for name in counts if families.of(name) == "other"]
    lines.append(f"  {len(others)} names fall in 'other'" + (": " + ", ".join(sorted(others)[:12]) if others else ""))
    return "\n".join(lines)


# ---- inputs ---------------------------------------------------------------------------------


def summary_kind(document: dict) -> str:
    """Which table a summary holds, by its keys."""
    if "a" in document and "b" in document and "diff" in document:
        return "diff"
    if "buckets" in document:
        return "by-span"
    if "kinds" in document:
        return "kinds"
    if "families" in document and "per_step" in document:
        return "single"
    raise SystemExit("not a summary this script wrote (expected families/per_step, a/b/diff, buckets or kinds)")


def load_summary(path: str) -> tuple[str, dict]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return summary_kind(document), document


def write_json(path: str, document: dict) -> None:
    Path(path).write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", nargs="+", default=[], metavar="TRACE",
                        help="one rank's trace, or two for the difference (B against A); rank*.pt.trace.json[.gz]")
    parser.add_argument("--summary", nargs="+", default=[], metavar="FILE",
                        help="what --json wrote (one file, or two single-trace summaries for the difference), instead of traces")
    parser.add_argument("--inspect", action="store_true", help="describe one trace and stop")
    parser.add_argument("--label", default="A,B", help="names for the two sides (default A,B)")
    parser.add_argument("--steps", default=None,
                        help="steps in the window (one number, or A,B for two traces); overrides the trace's own count")
    parser.add_argument("--decode-only", action="store_true",
                        help="keep the kernels of decode steps alone (needs step annotations)")
    parser.add_argument("--min-requests", type=int, default=0,
                        help="with --decode-only: keep the decode steps of at least this many generation requests "
                             "(a run's ramp-down steps carry fewer streams than its load)")
    parser.add_argument("--buckets", default=None,
                        help="split the decode steps by their own length at these upper edges in ms (e.g. 55,70); the last bucket is open")
    parser.add_argument("--streams", type=int, default=None,
                        help="the load's stream count: the steps by kind instead of the family table")
    parser.add_argument("--longest", type=int, default=16, help="--streams: mixed steps to list one by one")
    parser.add_argument("--min-ms", type=float, default=0.05, help="smallest idle gap to list, per step (default 0.05)")
    parser.add_argument("--top", type=int, default=None,
                        help="family rows of a difference (default 10 in markdown, 25 in text) / kernels listed in text")
    parser.add_argument("--count", type=int, default=12, help="kernels to list for one trace (default 12)")
    parser.add_argument("--markdown", action="store_true", help="the tables the experiment READMEs carry, in Markdown")
    parser.add_argument("--grids", action="store_true",
                        help="a trace only: tell launches of one kernel apart by their grid (name[gx x gy x gz])")
    parser.add_argument("--families", default=str(DEFAULT_FAMILIES), help="kernel family rules (default: beside the script)")
    parser.add_argument("--json", default=None, help="write the summary of what was read to this file")
    args = parser.parse_args(argv)
    families = load_families(args.families)
    if args.trace and args.summary:
        parser.error("--trace or --summary, not both")
    if args.inspect:
        if len(args.trace) != 1:
            parser.error("--inspect takes one --trace")
        print(inspect(args.trace[0], families, args.min_requests))
        return 0
    labels = [label for label in re.split(r"[,=]", args.label) if label] or ["A", "B"]
    if len(labels) == 1:
        labels = labels + ["B"]
    top = args.top if args.top is not None else (10 if args.markdown else 25)
    steps = [None, None]
    if args.steps:
        parts = args.steps.split(",")
        steps = [float(part) if part else None for part in parts] + [None] * (2 - len(parts))
        if len(steps) != 2:
            parser.error("--steps is one number, or A,B")

    def compute(path: str, index: int) -> dict:
        """A trace's summary, the view the flags ask for."""
        if args.streams is not None:
            return kinds(path, args.streams, args.longest)
        if args.buckets:
            return by_span(path, families, args.min_requests, args.buckets.split(","))
        report = analyze(path, families, args.decode_only, args.min_requests, steps[index], args.grids)
        return report

    # Read: traces are analysed, summaries are taken as they are. A two-side summary (a diff) is
    # split into its sides and named as it was named; the difference is always rebuilt from them.
    view = "kinds" if args.streams is not None else ("by-span" if args.buckets else "single")
    documents: list[dict] = []
    sides: list[str] = []
    for index, path in enumerate(args.trace or args.summary):
        if args.summary:
            kind, document = load_summary(path)
            if kind in ("by-span", "kinds"):
                if len(args.summary) != 1:
                    parser.error(f"one --summary for a {kind} table")
                view, documents = kind, [document]
                break
            if kind == "diff":
                documents += [document["a"], document["b"]]
                sides += [document["diff"]["a"], document["diff"]["b"]]
                continue
            documents.append(document)
            sides.append(labels[min(index, 1)])
        else:
            documents.append(compute(path, index))
            sides.append(labels[index] if len(args.trace) == 2 else labels[0])
    if not documents:
        parser.error("give --trace or --summary")
    if view == "single" and len(documents) == 2:
        view = "diff"

    if view == "kinds":
        summary = documents[0]
        text = markdown_kinds(summary) if args.markdown else render_kinds(summary)
    elif view == "by-span":
        summary = documents[0]
        text = markdown_by_span(summary) if args.markdown else render_by_span(summary)
    elif view == "diff":
        a, b = documents
        text = (markdown_diff(a, b, sides[0], sides[1], top) if args.markdown
                else render_diff(a, b, sides[0], sides[1], top))
        diff = diff_reports(a, b, top, sides[0], sides[1])
        # The archived form: the two sides and the diff without the summed rest, which the sides carry.
        summary = {"a": a, "b": b, "diff": {key: value for key, value in diff.items() if key != "rest"}}
    else:
        summary = documents[0]
        text = (markdown_single(summary, top) if args.markdown
                else render_single(summary, args.count, args.min_ms, args.top or 12))
    print(text)
    if args.json:
        write_json(args.json, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
