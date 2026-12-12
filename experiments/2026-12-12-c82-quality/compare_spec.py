"""Run one private diagnostic against the r13 service in an owned window."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import canary


def guarded(d):
    original = json.loads((d / "base/loan.json").read_text())
    reference = original["choices"][0]["message"]["reasoning"]
    body = canary.chat(canary.LOAN, limit=32768, reasoning_effort="low",
                       repetition_detection=dict(min_count=12, min_pattern_size=5,
                                                 max_pattern_size=64))
    response = canary.request("loan-guarded", body)
    choice = response["choices"][0]
    reasoning = choice["message"].get("reasoning") or ""
    n = next((i for i, (x, y) in enumerate(zip(reasoning, reference)) if x != y),
             min(len(reference), len(reasoning)))
    print("stop", choice.get("stop_reason"), "shared prefix", n, "of", len(reasoning),
          "reasoning sha256", hashlib.sha256(reasoning.encode()).hexdigest())
    print("numbers in final answer",
          re.findall(r"[0-9][0-9,.]+", choice["message"].get("content") or "")[-9:])


def replay(d):
    # A single identical greedy case without the multi-seed sample sweep.
    body = json.loads((d / "104367.json").read_text())
    body.pop("stream_options", None)
    body.update(stream=False, return_token_ids=True, logprobs=True, top_logprobs=5,
                temperature=0, top_p=1, seed=1)
    result = canary.request("ripal-0-1-1", body)
    canary.compare(json.loads((d / "base/ripal-0-1-1.json").read_text()), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["guarded", "replay"])
    parser.add_argument("records", type=Path)
    parser.add_argument("label")
    args = parser.parse_args()
    output = args.records / args.label
    output.mkdir(parents=True, exist_ok=True)
    canary.args = SimpleNamespace(output=output, url="http://127.0.0.1:8000")
    (guarded if args.case == "guarded" else replay)(args.records)
