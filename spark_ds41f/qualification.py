"""Sanity checks for Sonar repeat boots and the pinned client's headline rows."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path


def repeat_problems(first: dict, repeat: dict, role: str) -> list[str]:
    """Two cold boots of one resolved profile, image and checkout on the same ranks."""
    a, b = [run.get("metadata", {}).get("identity", {}) for run in (first, repeat)]
    problems = []
    for key in ("cluster_config_sha256", "image"):
        if not a.get(key) or a.get(key) != b.get(key):
            problems.append(f"{role} repeat differs or is missing {key}")
    nodes, again = a.get("nodes"), b.get("nodes")
    if not nodes or not again or nodes.keys() != again.keys():
        return problems + [f"{role} repeat has missing or different ranks"]
    for rank, node in nodes.items():
        other = again[rank]
        for key in ("checkout", "image_id", "image_content_sha256", "image_labels"):
            if not node.get(key) or node.get(key) != other.get(key):
                problems.append(f"{role} repeat differs or is missing {key} on {rank}")
        boot = node.get("container_started_at")
        if not boot or not other.get("container_started_at") or boot == other["container_started_at"]:
            problems.append(f"{role} needs two distinct container starts on {rank}")
    return problems


def receipt_problems(path: Path, index: dict, digest: str, *, recorded_reference: bool) -> list[str]:
    """The client skips missing steps. Check every receipt before accepting its table."""
    problems = []
    if not digest or index.get("suite_sha256") != digest:
        problems.append("suite digest mismatch")
    if not index.get("finished_utc"):
        problems.append("incomplete suite")
    identity = index.get("metadata", {}).get("identity", {})
    if not identity or identity.get("live_problems") or identity.get("client_dirty"):
        problems.append("missing or inconsistent run identity")
    expected = [(s["id"], s["command"]) for s in index["suite"]["steps"]]
    actual = [(s["id"], s["command"]) for s in index["steps"]]
    if not expected or actual != expected or len(set(expected)) != len(expected):
        problems.append("missing, reordered or duplicate steps")
    for step in index["steps"]:
        if step.get("exit") != 0 or step.get("skipped"):
            problems.append(f"{step['id']} failed or skipped")
        # Published references omit model text. The candidate must retain it.
        elif recorded_reference and step["command"] == "model":
            continue
        elif not (path / step.get("output", "")).is_file():
            problems.append(f"{step['id']} has no output")
    return problems


# The same parser handles archived logs and fresh tables. The last column
# may be followed by parenthesized details about floors or repeats.
_ROW = re.compile(
    r"^(?P<step>\S+):\s+.+?\s+(?:[+-]?\d+(?:\.\d+)?%\s+){3}"
    r"(?:-|\d+(?:\.\d+)?%)\s+\d+(?:\.\d+)?%\s+(?P<result>better|same|worse)(?:\s+\(.*\))?$"
)


def verdict_problems(lines: list[str], steps: list[dict] | None = None,
                     floors: dict | None = None) -> list[str]:
    problems = []
    counts: Counter[str] = Counter()
    for line in lines:
        if line.startswith(("verdicts:", "metric ", "floors (", "paired rows:")) or not line.strip():
            continue
        match = _ROW.fullmatch(line.strip())
        if not match:
            problems.append(f"unrecognized verdict row {line}")
            continue
        counts[match["step"]] += 1
        if match["result"] == "worse":
            problems.append(line.strip())
    if not counts:
        problems.append("no headline verdicts")
    for step in steps or ():
        key, command = step["id"], step["command"]
        if command == "model":
            continue
        minimum = 1
        if command in ("prefill", "stall"):
            minimum = max(1, len(step.get("args", {}).get("sizes", ())))
        elif command == "run" and key in (floors or {}):
            minimum = 2  # paired throughput and the full window
        if counts[key] < minimum:
            problems.append(f"{key} missing headline verdicts")
    return problems
