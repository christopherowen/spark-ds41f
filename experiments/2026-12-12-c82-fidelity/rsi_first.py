"""Recheck the first register decision on a byte-identical response prefix."""
import argparse
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hosted
from hosted import Invalid, require
import rsi_greedy as greedy
from rsi_reference import dump, read, sha
from rsi_register import entry, lookup

COUNT = 4
LIMIT = 400000  # peak units, $0.02 off-peak


def decision(reply, expected):
    rows = reply["choices"][0]["logprobs"]["content"]
    prefix = [bytes(row["bytes"]) for row in rows[:3]]
    want = [expected[:1].encode(), expected[1:4].encode(), expected[4:7].encode()]
    require(prefix == want, "first record ID or token boundaries changed")
    scores = {bytes(row["bytes"]).decode("ascii"): row["logprob"] for row in rows[3]["top_logprobs"]
              if bytes(row["bytes"]) in (b"=A", b"=B", b"=C", b"=D")}
    require({"=C", "=D"} <= scores.keys()
            and all(math.isfinite(v) and -9999 < v <= 0 for v in scores.values()),
            "missing or censored C/D alternative")
    require(math.fsum(map(math.exp, scores.values())) <= 1.00001, "invalid probabilities")
    return scores


def prompt_info():
    layout, items, _ = greedy.register()
    key, _, prompt = items[0]
    item = layout["cases"][key]
    target = entry(lookup(item["count"])[0])
    require(key == "32768" and target == "R003243=C" and
            hosted.cost(item["prompt_tokens"], greedy.OUTPUT) * COUNT <= LIMIT, "unexpected prompt or cost")
    return item, prompt, target


SETTINGS = dict(greedy.SETTINGS, temperature=1, logprobs=True, top_logprobs=5)
MANIFEST = "4bdc9a67f8a021d86249e4fa03e1b6689b28eb1a51bce506982b28129251692b"


def charge(reply, item):
    usage = reply["usage"]
    require(reply["model"] == hosted.REMOTE and len(reply["choices"]) == 1
            and not reply["choices"][0]["message"].get("reasoning_content")
            and usage["prompt_tokens"] == item["prompt_tokens"]
            and 0 < usage["completion_tokens"] <= greedy.OUTPUT, "wrong model, length or mode")
    return greedy.estimate(dict(prompt_tokens=usage["prompt_tokens"], hits=usage["prompt_cache_hit_tokens"],
                                 output_tokens=usage["completion_tokens"]))


def report(folder):
    item, _, target = prompt_info()
    require(sha(folder / "manifest.json") == MANIFEST, "expected the four original probability checks")
    manifest = read(folder / "manifest.json")
    cost = 0
    values = []
    fingerprints = set()
    for i in range(COUNT):
        path = folder / f"{i}.json"
        require(sha(path) == manifest["files"][path.name], f"{path.name}: altered response")
        row = read(path)
        require(row["settings"] == SETTINGS and row["prompt_sha256"] == item["sha256"],
                f"{path.name}: different prompt or settings")
        reply = row["reply"]
        cost += charge(reply, item)
        fingerprints.add(reply["system_fingerprint"])
        scores = decision(reply, target)
        values.append(scores)
        print(i, "P(C)", math.exp(scores["=C"]), "P(D)", math.exp(scores["=D"]),
              "cache hits", reply["usage"]["prompt_cache_hit_tokens"])
    require(cost == manifest["estimated_billionths"], "invalid recorded cost")
    print("backend identifiers", len(fingerprints), "estimated USD", f"{cost / 1e9:.9f}")
    return int(any(v != values[0] for v in values) or any(v["=D"] > v["=C"] for v in values))


def collect(folder, post):
    item, prompt, target = prompt_info()
    folder.mkdir(mode=0o700)
    files = {}
    cost = 0
    data = dict(SETTINGS, messages=[dict(role="user", content=prompt)])
    for i in range(COUNT):
        require(greedy.off_peak(greedy.now()), "off-peak only")
        reply = post(data)
        path = folder / f"{i}.json"
        dump(path, dict(reply=reply, settings=SETTINGS,
                        prompt_sha256=item["sha256"]))
        files[path.name] = sha(path)
        cost += charge(reply, item)
        scores = decision(reply, target)
        print(i, "P(C)", math.exp(scores["=C"]), "P(D)", math.exp(scores["=D"]),
              "estimated cumulative USD", f"{cost / 1e9:.9f}", flush=True)
    dump(folder / "manifest.json", dict(files=files, estimated_billionths=cost))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", type=Path)
    mode.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        if args.report:
            sys.exit(report(args.report))
        collect(args.collect, hosted.provider(timeout=120))
    except Exception as exc:
        why = str(exc) if isinstance(exc, (Invalid, OSError)) else type(exc).__name__
        print(f"first decision stopped: {why}", file=sys.stderr)
        sys.exit(2)
