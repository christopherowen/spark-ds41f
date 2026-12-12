"""Rescore captured 1017 requests. Never print tokens, prompts, tool values or reasoning."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fidelity import InvalidProbe, MODEL, digest, read, require, score

RIPAL = "c4e8465abc8f7ae7d795cb06e4cea9119e31b2a43613ddb4d027d6cf6e4ce78a"
PROMPTS = {
    "loan": "d890a1bb3d4d8c3cb6883cfc4853e761d382976411d9e1ce4190cb6a7b4bbedd",
    "ced-1": "165fab72dd90236bdc7aa329aafd20fa334e1401efebbfcdc12cb435438a7e05",
    "ced-4": "3df101d045680b44da1ef657d3fd96179d0f952e18e4bc3409b1446d8bc56e51",
    "ced-8": "08f7f241654819e2ec1d7318d29d004025a596f9d9517b8f7c1d4e9db0ba5bc6",
    "ced-9": "ebdd8cdeeaeb951b2ca2dbd394581a6b2c760197fee2797bff6515ef3a9d4343",
    "ced-12": "9292b58ce21d7c29720bf0baebfd2a7cc2fe3d40f68d982aa10cdb33b1dda2de",
    "ced-13": "58b413dcd693a76d739ab46c6455bfb3d87dd3806178facaaae40b1ff0309082",
    "ced-16": "12bff5e029eb4c8934128780924ae36a2b5d58ba2a0dc1afd25d56c8d0ab34da",
}


def distance(expected, actual):
    """Minimum word insertions, deletions and substitutions."""
    row = list(range(len(actual) + 1))
    for i, left in enumerate(expected, 1):
        previous, row = row, [i]
        for j, right in enumerate(actual, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
    return row[-1]


def transformation(text, fixture):
    original = fixture["target"]["payload"]
    words = original.split()
    reversed_text = " ".join(w[::-1] for w in words)
    stripped = re.sub("[aeiou]", "", original, flags=re.I)
    rule = fixture["transformation"]
    require(rule in {"reverse_words", "remove_vowels"}, "unknown transformation")
    expected, other = (reversed_text, stripped) if rule == "reverse_words" else (stripped, reversed_text)
    ref, got = expected.split(), text.split()
    return dict(correct=text == expected, edits=distance(ref, got),
                ordered=sum(a == b for a, b in zip(ref, got)), returned=len(got),
                other_rule_only=sum(a != b == c for a, b, c in zip(ref, got, other.split())))


def outcome(choice, fixture):
    msg = choice["message"]
    if fixture is None:
        text = (msg.get("content") or "").replace(",", "")
        fields = re.findall(r"(?m)^\s*(PAYMENT|BALANCE_36|INTEREST_36):\s*\$?(\d+\.\d+)\s*$", text)
        answers = {"PAYMENT": "9979.09", "BALANCE_36": "655863.79", "INTEREST_36": "165110.97"}
        correct = choice["finish_reason"] == "stop" and len(fields) == 3 and dict(fields) == answers
        return dict(correct=correct, repetition=choice["finish_reason"] == "repetition")
    calls = msg.get("tool_calls") or []
    if choice["finish_reason"] != "tool_calls" or len(calls) != 1 or calls[0]["function"]["name"] != "submit_result":
        return dict(correct=False, error="wrong_tool")
    try:
        submitted = json.loads(calls[0]["function"]["arguments"])
    except (ValueError, TypeError):
        return dict(correct=False, error="invalid_arguments")
    if (not isinstance(submitted, dict) or not isinstance(submitted.get("text"), str)
            or submitted.get("key") != fixture["submit_key"]
            or any(submitted.get(k) != fixture["target"][k] for k in ("id", "revision"))):
        return dict(correct=False, error="wrong_record_or_fields")
    return transformation(submitted["text"], fixture)


def capture(path, name):
    data = read(path / (name + ".json"))
    require(data["model"] == MODEL and len(data["choices"]) == 1, f"{name}: wrong model or choices")
    prompt = data["prompt_token_ids"]
    require(digest(prompt) == PROMPTS[name] and data["usage"]["prompt_tokens"] == len(prompt),
            f"{name}: prompt mismatch")
    c = data["choices"][0]
    ids = c["token_ids"]
    rows = c["logprobs"]["content"]
    require(len(rows) == len(ids) == data["usage"]["completion_tokens"] > 0,
            f"{name}: incomplete token scores")
    for pos, (token, r) in enumerate(zip(ids, rows)):
        top = sorted((item["logprob"] for item in r["top_logprobs"]), reverse=True)
        require(len(top) >= 2, f"{name} position {pos}: need two alternatives")
        require(type(token) is int and 0 <= token < 129280, f"{name} position {pos}: invalid token")
        require(r["logprob"] == top[0], f"{name} position {pos}: greedy token below top score")
        score(dict(top_id=token, target_lp=r["logprob"], top_lp=top[0], second_lp=top[1]),
              f"{name} position {pos}")
    return c


def pair(before, after):
    x, y = before["token_ids"], after["token_ids"]
    shared = next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))
    left, right = [c["logprobs"]["content"] for c in (before, after)]
    deltas = [abs(a["logprob"] - b["logprob"]) for a, b in zip(left[:shared], right[:shared])]
    # After the first different choice, the model sees a different history.
    return dict(tokens=[len(x), len(y)], shared=shared, first_difference=None if x == y else shared,
                max_shared_delta=max(deltas, default=None),
                finish=[before["finish_reason"], after["finish_reason"]])


def replay(telemetry, before, after):
    raw = telemetry.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RIPAL, "unexpected RIPAL source")
    events = json.loads(raw)["runs"]["c=1"]["lanes"][0]["telemetry"]["run"]
    fixtures = {f"ced-{e['task']}": e["fixture"] for e in events if e["type"] == "task_start"}
    report = {}
    for name in PROMPTS:
        fixture = None if name == "loan" else fixtures[name]
        a, b = [capture(path, name) for path in (before, after)]
        report[name] = dict(**pair(a, b), before=outcome(a, fixture), after=outcome(b, fixture))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("telemetry", "before", "after"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    try:
        results = replay(args.telemetry, args.before, args.after)
    except (KeyError, TypeError, IndexError, ValueError, OSError) as exc:
        reason = str(exc) if isinstance(exc, InvalidProbe) else type(exc).__name__
        parser.error(f"could not validate replay: {reason}")
    print(json.dumps(results, allow_nan=False, indent=2))
    sys.exit(int(any(not row["after"]["correct"] for row in results.values())))
