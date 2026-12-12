"""Known-answer register probes for 1017. No hosted samples or API credentials."""
import argparse
import math
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
from hosted import Invalid, digest, require
from rsi_cases import CHAT_PREFIX, CHAT_SUFFIX, OUTPUT, tokenizer_bytes
from rsi_reference import REGISTER_DIGEST, dump, plan, read, sha
from rsi_register import LENGTHS
from rsi_score import predict

SCHEMA = "flash-register-answer-key-v1"
PACKET = "2da7102d478d2ebdc520234e015c1df3412ee0ccfd9f68497037afb9e2812458"
LIMIT = 25
LETTERS = "ABCD"
# Index 21 is the first 262K disagreement we investigated, at position 262124.
FOCUS = (262144, 21)
# Hash (record, source, answer, position, prefix digest) from the packet alone.
# Report readers need neither the tokenizer nor a copy of the large input.
ASSIGNMENTS = dict(A=68819, B=82215, C=62534, D=108006)
HISTORIES = {
    "32768": "4b44e323fa1d8785c5635586e4595710d3dbe0c56ded16baa15f1ed608c2d363",
    "65536": "fcda2e8a792384023c1798800e73d454e20b89e53f1358aa7ae717af582c2361",
    "131072": "aa3a72ccbfcb65e72c4a91f5a91ab35ec526e4480a466fc9c4ab78a4b74a80c8",
    "262144": "d92506e69fbf84e9df6f3e8721de98a02b9230a8a723b694f86e16eaf0fb2cc9",
    "524288": "1e078b3381a417e4aaeb4f5a0fd2a467df0ce311af8abd0bad04fac63190be17",
    "1048576": "94755f208f562c8bf52c18a803ade169c32912dd50581b683c98692587f6dd1f",
    "changes": "af778fbadd9f8978c051ee92bc0a3914aba4fbfa2b701621947b59e114a784e7",
}


def parse(text):
    """Read the exact presented records and the requested order, independently of the generator."""
    records, separator, instructions = text.partition("\nMargin:")
    require(separator and "\n" in instructions, "missing register boundary or query")
    lookup = {}
    for number, line in enumerate(records.splitlines()[1:]):
        match = re.fullmatch(r"(R[0-9]{6})=([ABCD])", line)
        require(match and match[1] not in lookup, f"invalid or duplicate record at line {number + 2}")
        lookup[match[1]] = (number, match[2])
    keys = instructions.splitlines()[-1].split(", ")
    require(len(keys) == 33 and len(set(keys)) == len(keys) and all(k in lookup for k in keys),
            "expected 33 distinct keys present in the prompt")
    return [(k, *lookup[k]) for k in keys[:LIMIT]]


def prepare(tokenizer, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(tokenizer_bytes(tokenizer).decode())

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    letters = {c: encode("=" + c) for c in LETTERS}
    require(all(len(x) == 1 for x in letters.values()), "expected one token per assignment")
    letters = {c: x[0] for c, x in letters.items()}
    require(len(set(letters.values())) == 4, "ambiguous assignment tokens")
    layout, items, _ = plan(Path(__file__).with_name("rsi_register_layout.json"))
    out.mkdir(mode=0o700)
    files = {}
    for key, size, text in items:
        prompt = CHAT_PREFIX + encode(text) + CHAT_SUFFIX
        require(len(prompt) == size - OUTPUT and digest(",".join(map(str, prompt))) ==
                layout["cases"][key]["ids_sha256"], f"{key}: prompt differs from pinned layout")
        start = len(CHAT_PREFIX) + len(encode(text.split("\n", 1)[0] + "\n"))
        rows, suffix = [], []
        for record, number, want in parse(text):
            line = record + "=" + want + "\n"
            tokens = encode(line)
            # Derive the source by its line number, then check every token at that address.
            at = start + 5 * number
            require(len(tokens) == 5 and tokens[3] == letters[want]
                    and prompt[at:at + 5] == tokens, f"{key}: token alignment failed for {record}")
            rows.append(dict(record=record, source=at + 3, expected=want))
            suffix.extend(tokens)
        require(suffix == encode("".join(r["record"] + "=" + r["expected"] + "\n" for r in rows)),
                f"{key}: answer changes at a tokenizer boundary")
        path = out / (key + ".json")
        dump(path, dict(prompt=prompt, suffix=suffix, rows=rows))
        files[key] = sha(path)
        print(key, len(rows), "answers", "first source", rows[0]["source"], flush=True)
    dump(out / "manifest.json", dict(schema=SCHEMA, layout=REGISTER_DIGEST, files=files, letters=letters))


def histories(size, packet, letters):
    prompt, suffix, rows = (packet[k] for k in ("prompt", "suffix", "rows"))
    require(len(prompt) == size - OUTPUT and len(suffix) == 5 * LIMIT and len(rows) == LIMIT,
            f"{size}: incomplete register packet")
    for index, row in enumerate(rows):
        offset = 5 * index + 3
        at = row["source"]
        require(3 <= at < len(prompt) - 1 and prompt[at] == suffix[offset] == letters[row["expected"]]
                and prompt[at - 3:at + 2] == suffix[offset - 3:offset + 2],
                f"{size} question {index}: key and source disagree")
        yield row, prompt + suffix[:offset]


def measure(label, prefix, row, letters, post):
    expected = row["expected"]
    require(prefix[row["source"]] == letters[expected], f"{label}: wrong source token")
    winner, scores, cached = predict(label, prefix, list(letters.values()), post)
    other = max(scores[x] for c, x in letters.items() if c != expected)
    require(cached is None or (type(cached) is int and 0 <= cached <= len(prefix)),
            f"{label}: invalid cache count")
    return dict(**row, position=len(prefix), history=fidelity.digest(prefix), cached=cached,
                winner=winner, correct=winner == letters[expected],
                target_lp=scores[letters[expected]], margin=scores[letters[expected]] - other,
                letters={c: scores[t] for c, t in letters.items()})


def interventions(size, packet, letters, post):
    """Change one assignment in the source. Never change the key, request or earlier answers."""
    index = FOCUS[1]
    from itertools import islice
    row, prefix = next(islice(histories(size, packet, letters), index, None))
    out = {}
    for c, token in letters.items():
        modified = prefix.copy()
        modified[row["source"]] = token
        item = measure(f"{size} change {c}", modified, dict(row, expected=c), letters, post)
        out[c] = item
        print(size, "change", c, item["position"], item["correct"], item["margin"], flush=True)
    return out


def statistics(checks):
    return dict(correct=sum(x["correct"] for x in checks), total=len(checks),
                mean_nll=-math.fsum(x["target_lp"] for x in checks) / len(checks),
                hits=sum(bool(x["cached"]) for x in checks))


def validate_rows(key, rows):
    history = [[r[f] for f in ("record", "source", "expected", "position", "history")] for r in rows]
    require(fidelity.digest(history) == HISTORIES[key], f"{key}: changed answer, source or prefix")
    for r in rows:
        loc = f"{key} {r['record']} at {r['position']}"
        scores, want, winner = r["letters"], r["expected"], r["winner"]
        require(set(scores) == set(LETTERS) and all(math.isfinite(x) and -9999 < x <= 0
                for x in scores.values()), f"{loc}: incomplete or invalid scores")
        cached = r["cached"]
        require(cached is None or (type(cached) is int and 0 <= cached <= r["position"]),
                f"{loc}: invalid cache count")
        margin = scores[want] - max(scores[c] for c in LETTERS if c != want)
        require(type(winner) is int and winner >= 0 and
                all(winner != token or scores[c] == max(scores.values()) for c, token in ASSIGNMENTS.items())
                and r["correct"] is (winner == ASSIGNMENTS[want])
                and scores[want] == r["target_lp"] and margin == r["margin"],
                f"{loc}: stored verdict disagrees with scores or winner")


def audit(folder):
    summary = read(folder / "summary.json")
    limit = summary["max_model_len"]
    require(limit in (262144, 1048576) and summary["samples"] == PACKET
            and summary["schema"] == SCHEMA and summary["letters"] == ASSIGNMENTS,
            f"{folder}: unrecognized test, labels or length")
    keys = [str(n) for n in LENGTHS if n <= limit]
    require(set(summary["bands"]) == set(keys), f"{folder}: incomplete bands")
    groups = {}
    for key in keys:
        result = read(folder / (key + ".json"))
        rows = result.pop("checks")
        validate_rows(key, rows)
        require(result == statistics(rows) == summary["bands"][key], f"{key}: inconsistent statistics")
        groups[key] = rows
    changes = read(folder / "changes.json")
    require(set(changes) == set(LETTERS), "missing source substitutions")
    groups["changes"] = [changes[c] for c in LETTERS]
    validate_rows("changes", groups["changes"])
    original = groups[str(FOCUS[0])][FOCUS[1]]
    require(same_prediction(original, changes[original["expected"]]),
            f"{folder}: changed prediction for unchanged source")
    return summary, groups


def same_prediction(a, b):
    return all(a[k] == b[k] for k in ("history", "winner", "letters"))


def compare(first, second):
    require(not first.samefile(second), "expected two distinct runs")
    left, a = audit(first)
    right, b = audit(second)
    for k in ("image", "prompt_replay_tokens", "max_model_len"):
        require(left[k] == right[k], f"runs differ in {k}")
    print("profiles", left["profile_sha256"], right["profile_sha256"])
    failed = False
    for key, rows in a.items():
        changes = [i for i, (x, y) in enumerate(zip(rows, b[key], strict=True)) if not same_prediction(x, y)]
        correct = [sum(x["correct"] for x in run[key]) for run in (a, b)]
        print(key, "correct", *correct, "of", len(rows), "changed predictions", changes)
        failed |= bool(changes) or min(correct) != len(rows)
    return int(failed)


def served(folder, profile, out):
    require(sha(folder / "manifest.json") == PACKET, "unexpected answer packet or tokenizer")
    manifest = read(folder / "manifest.json")
    require(manifest["schema"] == SCHEMA and manifest["layout"] == REGISTER_DIGEST
            and set(manifest["files"]) == set(map(str, LENGTHS)), "bad register manifest")
    letters = manifest["letters"]
    require(set(letters) == set(LETTERS) and len(set(letters.values())) == 4, "invalid letters")
    cfg = fidelity.configuration(profile)
    post = fidelity.live_post(profile)
    out.mkdir(mode=0o700)
    require(cfg["max_model_len"] >= FOCUS[0], "profile must support the 262144 control")
    bands, changes = {}, {}
    for size in LENGTHS:
        if size > cfg["max_model_len"]:
            continue
        path = folder / f"{size}.json"
        require(sha(path) == manifest["files"][str(size)], f"{size}: packet checksum changed")
        packet = read(path)
        checks = []
        for i, (row, prefix) in enumerate(histories(size, packet, letters)):
            result = measure(f"{size} question {i}", prefix, row, letters, post)
            checks.append(result)
            if not result["correct"]:
                print(size, i, result["record"], result["position"], "miss", result["margin"], flush=True)
        validate_rows(str(size), checks)
        stats = statistics(checks)
        bands[str(size)] = stats
        dump(out / path.name, dict(**stats, checks=checks))
        print(size, stats, flush=True)
        if size == FOCUS[0]:
            changes = interventions(size, packet, letters, post)
            dump(out / "changes.json", changes)
            original = checks[FOCUS[1]]
            repeated = changes[original["expected"]]
            validate_rows("changes", [changes[c] for c in LETTERS])
            require(same_prediction(original, repeated),
                    f"{size}: identical history changed on repeat")
    require(set(bands) == {str(n) for n in LENGTHS if n <= cfg["max_model_len"]} and bands,
            "incomplete context sweep")
    dump(out / "summary.json", dict(**cfg, schema=SCHEMA, samples=sha(folder / "manifest.json"),
                                       letters=letters, bands=bands))
    return int(any(b["correct"] != b["total"] for b in bands.values())
               or any(not x["correct"] for x in changes.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for name, fields in (("prepare", ("tokenizer", "out")), ("served", ("folder", "profile", "out")),
                         ("compare", ("first", "second"))):
        command = modes.add_parser(name)
        for key in fields:
            command.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.tokenizer, args.out)
        return 0
    if args.action == "compare":
        return compare(args.first, args.second)
    return served(args.folder, args.profile, args.out)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main())
    except Exception as exc:
        reason = str(exc) if isinstance(exc, (Invalid, fidelity.InvalidProbe, OSError)) else type(exc).__name__
        print(f"register answer check stopped: {reason}", file=sys.stderr)
        sys.exit(2)
