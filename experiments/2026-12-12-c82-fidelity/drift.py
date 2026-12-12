"""Identify the first unequal row of an exact history without publishing inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity as f


def compare_rows(left, right):
    """Compare only positions given identical preceding IDs and the same target."""
    n = min(len(left), len(right))
    unequal = [i for i in range(n) if left[i] != right[i]]
    flipped = [i for i in unequal if left[i]["top_id"] != right[i]["top_id"]]
    return dict(compared=n, changed=len(unequal), first=unequal[0] + 1 if unequal else None,
                last=unequal[-1] + 1 if unequal else None, winners=len(flipped),
                peak=max((abs(left[i][k] - right[i][k]) for i in unequal
                          for k in ("top_lp", "second_lp", "target_lp")), default=0.))


def sweep(packet, post, directory):
    code = packet["code-20480-0@16393"]
    target = packet["code-20480-0@1025"]
    f.require(target == code[:1026], "witness differs from the longer prefix")
    # Keep every position through the disputed token. Vary only the history
    # immediately preceding the request, its cache namespace, or a suffix.
    base = None
    signatures = Counter()
    for trial in range(4):
        for label, size, scoring in (("short", 514, True), ("after-short", 1026, True),
                                    ("repeat", 1026, True), ("greedy", 1025, False),
                                    ("after-greedy", 1026, True), ("suffix", 1059, True),
                                    ("after-suffix", 1026, True), ("long", 2049, True),
                                    ("after-long", 1026, True), ("fresh", 1026, True)):
            name = f"{trial}-{label}"
            prompt = code[:size]
            body = dict(model=f.MODEL, prompt=prompt, add_special_tokens=False,
                        return_token_ids=True, temperature=0, seed=0, max_tokens=1)
            if label == "fresh":
                body["cache_salt"] = f"{directory.name}-{name}"
            if scoring:
                body["prompt_logprobs"] = 2
            result = post(body)
            choice = result["choices"][0]
            f.require(choice["prompt_token_ids"] == prompt and len(choice["token_ids"]) == 1
                      and result["usage"]["prompt_tokens"] == size and result["model"] == f.MODEL,
                      f"{name}: truncated or misaligned completion")
            cached = (result["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
            if not scoring:
                print(name, "cached", cached, "greedy matched", choice["token_ids"][0] == base[-1]["top_id"])
                continue
            rows = [f.completion_score(name, prompt, result, position=i)
                    for i in range(1, min(len(target), size))]
            f.save(directory / (name + ".json"),
                   dict(cached=cached, digest=f.digest(prompt), rows=rows))
            if base is None and size >= len(target):
                base = rows
            if base:
                signature = f.digest(rows)
                signatures[(len(rows), signature)] += 1
                print(name, "cached", cached, "group", signature[:10], json.dumps(compare_rows(base, rows)),
                      flush=True)
    print("distinct score histories", len(signatures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "profile", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    packet = f.validate(f.read(args.cases))
    args.output.mkdir(mode=0o700)
    f.save(args.output / "run.json", f.configuration(args.profile))
    sweep(packet, f.live_post(args.profile), args.output)


if __name__ == "__main__":
    main()
