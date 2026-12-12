"""Summarize saved diagnostic responses with no access to the serving endpoint."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics

import sys
sys.path.insert(0, str(Path.cwd() / 'experiments/2026-12-12-c82-r14'))
from study import cases, fixtures, read, letter, paired


def inspect_gpqa(data, name):
    scores = read(data / name / "scores.json")
    counts = Counter()
    chars = []
    for (key, _, correct), row in zip(cases(data), scores, strict=True):
        assert key == row["id"]
        result = read(data / name / ("q-" + key + ".json"))
        msg = result["choices"][0]["message"]
        answer = letter(msg.get("content"))
        assert row["answer"] == answer and row["correct"] == (answer == correct)
        counts["unparsed" if not answer else "right" if answer == correct else "wrong"] += 1
        chars.append(len(msg.get("reasoning") or ""))
    print(name, dict(counts), "reasoning characters", sum(chars),
          "median", statistics.median(chars))


def inspect_ripal(data, labels):
    for task, length, fixture, _ in fixtures(data):
        expected = fixture["target"]
        words = expected["payload"].split()
        rule = fixture["transformation"]
        reference = [w[::-1] if rule == "reverse_words" else re.sub("[aeiou]", "", w, flags=re.I)
                     for w in words]
        entries = []
        for label in labels:
            result = read(data / label / f"ced-{task}.json")
            assert result["usage"]["prompt_tokens"] == length
            choice = result["choices"][0]
            calls = choice["message"].get("tool_calls") or []
            if len(calls) != 1 or calls[0]["function"]["name"] != "submit_result":
                entries.append("wrong tool")
                continue
            try:
                claim = json.loads(calls[0]["function"]["arguments"])
                if not all(claim[k] == expected[k] for k in ("id", "revision")) or claim["key"] != fixture["submit_key"]:
                    raise ValueError("identity")
                actual = claim["text"].split()
            except (TypeError, KeyError, ValueError, AttributeError):
                entries.append("invalid call")
                continue
            matched = sum(x == y for x, y in zip(actual, reference))
            entries.append((matched, len(actual), claim["text"] == " ".join(reference)))
        print(task, length, rule, len(reference), *entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["ced", "gpqa"])
    parser.add_argument("data", type=Path)
    parser.add_argument("labels", nargs="+")
    args = parser.parse_args()
    if args.case == "gpqa":
        for name in args.labels:
            inspect_gpqa(args.data, name)
        paired(args.data, args.labels)
    else:
        inspect_ripal(args.data, args.labels)
