"""Check saved canary responses without making requests or reading reasoning text."""

import argparse
import json
from pathlib import Path

from canary import ALIASES


def check(directory, *, tools_only):
    failures = []

    def choice(name):
        return json.loads((directory / (name + ".json")).read_text())["choices"][0]

    for alias in ALIASES[:2]:
        for suffix in ("max-auto", "high-auto", "max-named"):
            name = alias + "-" + suffix
            message = choice(name)["message"]
            calls = message.get("tool_calls") or []
            function = calls[0]["function"] if len(calls) == 1 else {}
            try:
                arguments = json.loads(function.get("arguments", "{}"))
            except (TypeError, ValueError):
                arguments = None
            if function.get("name") != "lookup_city" or arguments != {"city": "上海"}:
                failures.append(name + " failed to return the requested Shanghai call")
            if any(tag in (message.get("content") or "") for tag in
                   ("<｜DSML｜", "<tool calls>", "<invoke ")):
                failures.append(name + " exposed tool markup in the answer")
    if tools_only:
        return failures

    for cap in (0, 50, 100):
        name = f"budget-{cap}"
        data = json.loads((directory / (name + ".json")).read_text())
        count = data["usage"]["completion_tokens_details"]["reasoning_tokens"]
        if not 0 <= count <= cap:
            failures.append(f"{name} used {count} reasoning tokens")
        if "1517" not in (data["choices"][0]["message"].get("content") or ""):
            failures.append(name + " did not return the expected product")
    if choice("repeat")["finish_reason"] != "repetition":
        failures.append("explicit repetition detector did not stop the request")

    for i, alias in enumerate(ALIASES):
        ids = choice(f"alone-{i}").get("token_ids")
        if not ids:
            failures.append(alias + " missing native token IDs")
            continue
        tests = [f"mixed-0-{i}", f"mixed-1-{i}"]
        if i < 2:
            tests.append(f"after-{i}")
        for test in tests:
            if choice(test).get("token_ids") != ids:
                failures.append(test + " changed " + alias + " token IDs")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tools-only", action="store_true")
    args = parser.parse_args()
    failures = check(args.directory, tools_only=args.tools_only)
    if failures:
        raise SystemExit("\n".join(failures))
    print("Saved canary checks passed")
