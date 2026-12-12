"""Known-answer retrieval through the last available position of a candidate profile."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity as f

# Pinned 1017 encoding. No external corpus, tokenization drift or hidden answers.
# "Look up the requested record in this register and copy its letter.\n"
HEADER = [0, 18948, 890, 270, 21361, 3676, 295, 566, 9318, 305, 7610, 1009, 7010, 603]
WORDS = (10463, 9051, 17408, 25131, 10828, 12334, 16115, 15106, 4332, 6726, 8295,
         13754, 13009, 43698, 16975, 8495, 5159, 28684, 5403, 21432, 12709, 12494,
         5902, 10639, 2237, 1606, 3107, 1017, 3072, 1669, 3157, 6406)
LETTERS = (334, 406, 345, 420)  # space followed by A, B, C or D
DEPTHS = ("early", "middle", "late")


def key(index):
    # Multiplication by an odd number permutes the 20-bit key space.
    value = (index * 0x9E377 + 1017) % (1 << 20)
    return [WORDS[(value >> shift) & 31] for shift in (0, 5, 10, 15)]


def probes(limit):
    lengths = f.lengths(limit)
    # A single deterministic register, extended in place as the length increases.
    labels = hashlib.shake_256(b"1017-register-v1").digest(limit // 8)
    register = HEADER.copy()
    count = 0
    for length in lengths:
        # Keep records and queries identical across each boundary triplet.
        # Only the blank lines before the final query vary.
        boundary = min(f.BOUNDARIES, key=lambda n: abs(n - length))
        size = (boundary - len(HEADER) - 12) // 8
        for i in range(count, size):
            register.extend([24694, *key(i), 28, LETTERS[labels[i] % 4], 201])
        count = size
        used = set()
        for depth, start in zip(DEPTHS, (16, count // 2, count - 32)):
            index = next(i for i in range(start, start + 32) if labels[i] % 4 not in used)
            used.add(labels[index] % 4)
            # "Requested record <key>\nAnswer:"
            query = [8546, 284, 3676, *key(index), 201, 7805, 28]
            prompt = register + [201] * (length - len(register) - len(query)) + query
            offset = len(HEADER) + 8 * index + 6
            f.require(len(prompt) == length and prompt[offset] in LETTERS, "bad register alignment")
            yield f"{length}-{depth}", prompt, offset


def measure(name, prompt, offset, post):
    body = dict(model=f.MODEL, prompt=prompt, add_special_tokens=False, temperature=0,
                max_tokens=1, seed=0, return_token_ids=True, return_tokens_as_token_ids=True,
                logprobs=4, logprob_token_ids=list(LETTERS))
    reply = post(body)
    usage = reply["usage"]
    f.require(reply["model"] == f.MODEL and len(reply["choices"]) == 1
              and usage["prompt_tokens"] == len(prompt) and usage["completion_tokens"] == 1,
              f"{name}: wrong model or token counts")
    choice = reply["choices"][0]
    f.require(choice["prompt_token_ids"] == prompt and len(choice["token_ids"]) == 1
              and choice["finish_reason"] in ("stop", "length"), f"{name}: truncated or failed request")
    token = choice["token_ids"][0]
    probs = choice["logprobs"]
    f.require(type(token) is int and 0 <= token < 129280 and len(probs["top_logprobs"]) == 1,
              f"{name}: invalid generated token or score count")
    row = probs["top_logprobs"][0]
    f.require(isinstance(row, dict) and all(f"token_id:{t}" in row for t in (*LETTERS, token)),
              f"{name}: missing generated or choice score")
    scores = [row[f"token_id:{t}"] for t in (*LETTERS, token)]
    f.require(all(type(p) in (float, int) and math.isfinite(p) and p <= 0 for p in scores)
              and scores[-1] == max(scores) and probs["token_logprobs"] == [scores[-1]],
              f"{name}: inconsistent log probabilities")
    cache = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    f.require(cache is None or (type(cache) is int and 0 <= cache <= len(prompt)),
              f"{name}: invalid cache hit count")
    target = LETTERS.index(prompt[offset])
    return dict(correct=token == prompt[offset], generated=token, scores=scores,
                margin=scores[target] - max(p for i, p in enumerate(scores[:4]) if i != target),
                cached_tokens=cache)


def collect(limit, post=None):
    rows = {}
    for name, prompt, offset in probes(limit):
        row = dict(prompt_tokens=len(prompt), answer_at=offset, digest=f.digest(prompt))
        if post is not None:
            print(f"checking {name} with source token at {offset}", file=sys.stderr, flush=True)
            row["first"] = measure(name, prompt, offset, post)
            row["repeat"] = measure(name, prompt, offset, post)
        rows[name] = row
    return rows


def summarize(run, previous=None):
    limit = run["max_model_len"]
    records = [run] if previous is None else [run, previous]
    names = {f"{p}-{d}" for p in f.lengths(limit) for d in DEPTHS}
    for record in records:
        f.require(record["revision"] == f.REVISION and record["max_model_len"] == limit
                  and set(record["rows"]) == names, "incomplete or incompatible context sweep")
    summary = {}
    for name, row in run["rows"].items():
        a, b = row["first"], row["repeat"]
        delta = max(abs(x - y) for x, y in zip(a["scores"], b["scores"], strict=True))
        result = dict(correct=a["correct"] and b["correct"], margin=a["margin"],
                      repeat_changed=a["generated"] != b["generated"] or delta != 0,
                      repeat_max_abs_delta=delta, cached=[a["cached_tokens"], b["cached_tokens"]])
        if previous is not None:
            old = previous["rows"][name]
            f.require(all(old[k] == row[k] for k in ("digest", "prompt_tokens", "answer_at")),
                      f"{name}: mismatched inputs")
            result.update(choice_changed=a["generated"] != old["first"]["generated"],
                          margin_delta=a["margin"] - old["first"]["margin"],
                          previously_correct=old["first"]["correct"] and old["repeat"]["correct"])
        summary[name] = result
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, fields in (("plan", ("profile",)), ("served", ("profile", "output")),
                           ("compare", ("previous", "current"))):
        command = commands.add_parser(action)
        for field in fields:
            command.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        results = summarize(f.read(args.current), f.read(args.previous))
    else:
        config = f.configuration(args.profile)
        limit = config["max_model_len"]
        if args.action == "plan":
            print(json.dumps(collect(limit), indent=2))
            return 0
        f.require(not args.output.exists(), "choose a new output file")
        rows = collect(limit, f.live_post(args.profile))
        run = dict(**config, revision=f.REVISION, rows=rows)
        f.save(args.output, run)
        results = summarize(run)
    print(json.dumps(results, allow_nan=False, indent=2))
    return int(any(not row["correct"] or row["repeat_changed"] for row in results.values()))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, IndexError, OSError, subprocess.CalledProcessError) as exc:
        why = str(exc) if isinstance(exc, f.InvalidProbe) else type(exc).__name__
        print(f"context check failed: {why}", file=sys.stderr)
        sys.exit(2)
