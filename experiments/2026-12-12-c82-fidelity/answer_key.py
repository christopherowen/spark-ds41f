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
        stats = dict(correct=sum(x["correct"] for x in checks), total=len(checks),
                     mean_nll=-math.fsum(x["target_lp"] for x in checks) / len(checks),
                     hits=sum(bool(x["cached"]) for x in checks))
        bands[str(size)] = stats
        dump(out / path.name, dict(**stats, checks=checks))
        print(size, stats, flush=True)
        if size == FOCUS[0]:
            changes = interventions(size, packet, letters, post)
            dump(out / "changes.json", changes)
            original = checks[FOCUS[1]]
            repeated = changes[original["expected"]]
            require(all(original[k] == repeated[k] for k in ("history", "winner", "letters")),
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
    for name, fields in (("prepare", ("tokenizer", "out")), ("served", ("folder", "profile", "out"))):
        command = modes.add_parser(name)
        for key in fields:
            command.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.tokenizer, args.out)
        return 0
    return served(args.folder, args.profile, args.out)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main())
    except Exception as exc:
        reason = str(exc) if isinstance(exc, (Invalid, fidelity.InvalidProbe, OSError)) else type(exc).__name__
        print(f"register answer check stopped: {reason}", file=sys.stderr)
        sys.exit(2)
