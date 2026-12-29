"""Rescore the redacted synthetic receipts offline, without contacting a server."""

import json
from pathlib import Path

from replay import score

ROOT = Path(__file__).resolve().parent


def summarize(path):
    counts = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        arm = row["route"]
        key = row["case"].removeprefix("single-")
        result = row["response"]
        choice = result["choices"][0]
        message = choice["message"]
        text = message.get("content") or ""
        # The early short retrieval probe predates the full suite.
        matches = (
            text == "LEMON-5182"
            if key == "long"
            else score(key, message, choice.get("finish_reason"))
        )
        ok = result["model"] == arm and matches
        stats = counts.setdefault(
            arm,
            {
                "requests": 0,
                "passed": 0,
                "target_newlines": 0,
                "targets": 0,
                "tool_calls_by_path": {},
                "failed_cases": [],
            },
        )
        stats["requests"] += 1
        stats["passed"] += int(ok)
        if not ok:
            stats["failed_cases"].append(row["case"])
        if key.startswith("target") and row["via"] == "direct":
            stats["targets"] += 1
            stats["target_newlines"] += int(text.startswith("\n"))
        if key == "tool":
            tool = stats["tool_calls_by_path"].setdefault(
                row["via"], {"requests": 0, "passed": 0}
            )
            tool["requests"] += 1
            tool["passed"] += int(ok)
    return counts


def results():
    return {
        name: summarize(ROOT / "runs" / (name + ".jsonl"))
        for name in (
            "stock",
            "iso_stock",
            "l15",
            "extra",
            "restored",
            "first",
            "reboot",
        )
    }


if __name__ == "__main__":
    print(json.dumps(results(), indent=2))
