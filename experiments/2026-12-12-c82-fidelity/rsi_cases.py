"""Generate original public prompts. Only integer counts and hashes cross the planning boundary."""
import hashlib
from pathlib import Path

from hosted import digest, require

TOKENIZER = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
BANDS = (512, 2048, 8192, 20480)
FAMILIES = ("prose", "math", "code", "structured")
OUTPUT = 128
CHAT_PREFIX = [0, 128803]
CHAT_SUFFIX = [128804, 128822]
SCHEMA = "flash-1017-synthetic-v1"
PLACES = ("Brook", "Quarry", "Linden", "Harbor", "Arbor", "Orchard", "Heath", "Marsh")


def cases():
    for band in BANDS:
        for family in FAMILIES:
            for variant in (0, 1):
                yield f"{family}-{band}-{variant}", band, family, variant


def parts(family, v, count):
    site = ("Elm", "Pine")[v]
    header = f"Notebook for the {site} district. "
    if family == "prose":
        header += "These are field notes from a network of small public libraries."
        task = ("Write a letter of at least 350 words to a new volunteer explaining how to "
                "improve the next reading day. Include three specific observations from the notes."
                if v == 0 else
                "Write a 350-word local newspaper feature about the reading groups. "
                "Use the notes to develop two contrasting scenes. Give it a headline.")
    elif family == "math":
        header += "Each row lists the number of crates, units per crate and a fixed reserve."
        task = ("Reference 39. Start by stating the result of 37 times 41. Then calculate "
                "the units after reserve for the last twelve rows. Show each calculation "
                "and explain how to check the grand total in at least 300 words."
                if v == 0 else
                "For the first twelve rows, multiply the two counts and subtract the reserve. "
                "Explain the computation line by line, keeping a running subtotal. "
                "End with a detailed verification in at least 300 words.")
    elif family == "code":
        header += "Each input row is one sensor reading. A missing value is written as NA."
        task = ("Write a complete Python module with type hints, docstrings, error handling "
                "and six unit tests to parse these rows, group by station and compute medians."
                if v == 0 else
                "Implement a streaming parser and per-station running average in Rust, "
                "including explicit errors, documentation and tests for missing data.")
    else:
        header += "The following records list a route, a stop and the number of passengers."
        task = ("Return a JSON array with one object per row for the first 24 rows in order. "
                "Each object must have the fields route, stop, passengers, and seatsLeft "
                "for a bus with 80 seats. Do not abbreviate."
                if v == 0 else
                "Write a CSV table for the last 24 rows in order with columns "
                "route,stop,passengers,doubleCount,full. full is true for 50 or more "
                "passengers. Output only the CSV, including a header and all rows.")
    lines = []
    for i in range(count):
        place = PLACES[(i * 3 + v) % len(PLACES)]
        n, m = 11 + (i * 37 + v * 13) % 59, 7 + (i * 17 + 3 * v) % 43
        if family == "prose":
            topic = ("gardening", "poetry", "mapping", "music", "printing")[(i + v) % 5]
            line = (f"Visit {i}: At {place}, {n} readers shared {m} books about {topic}. "
                    f"The group asked to meet again in {1 + i % 4} weeks.")
        elif family == "math":
            line = f"Row {i}: {n} crates of {m} units, reserve {i % 7}."
        elif family == "code":
            value = "NA" if i % 11 == 0 else f"{n}.{m}"
            line = f"{i},{place},{value}"
        else:
            line = f"{i} | {place} | {n}"
        lines.append(line)
    return header + "\n" + "\n".join(lines), "\n\n" + task


def make(family, variant, count, pad):
    prefix, task = parts(family, variant, count)
    return prefix + "\nMargin:" + " ." * pad + task


def tokenizer_bytes(path):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TOKENIZER, "expected the pinned 1017 tokenizer")
    return raw


def plan(path):
    # This is the only phase that needs the tokenizers library.
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(tokenizer_bytes(path).decode())
    result = {}
    for key, band, family, variant in cases():
        target = band - OUTPUT

        def encode(count, pad):
            text = make(family, variant, count, pad)
            ids = tok.encode(text, add_special_tokens=False).ids
            return text, CHAT_PREFIX + ids + CHAT_SUFFIX

        lo, hi = 1, band // 4
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if len(encode(mid, 0)[1]) <= target:
                lo = mid
            else:
                hi = mid
        pad = target - len(encode(lo, 0)[1])
        text, ids = encode(lo, pad)
        require(len(ids) == target and 0 <= pad <= 64, f"{key}: expected {target} prompt tokens, got {len(ids)} with pad {pad}")
        result[key] = dict(count=lo, pad=pad, sha256=digest(text), prompt_tokens=target,
                           ids_sha256=digest(",".join(map(str, ids))))
    return dict(schema=SCHEMA, tokenizer=TOKENIZER, cases=result)


def prompts(manifest):
    require(manifest["schema"] == SCHEMA and manifest["tokenizer"] == TOKENIZER,
            "wrong suite or tokenizer")
    require(set(manifest["cases"]) == {k for k, *_ in cases()}, "incomplete prompt plan")
    for key, band, family, variant in cases():
        item = manifest["cases"][key]
        n, pad = item["count"], item["pad"]
        require(type(n) is int and 1 <= n < band // 4 and type(pad) is int and 0 <= pad <= 64,
                f"{key}: invalid record or padding count")
        text = make(family, variant, n, pad)
        require(item["sha256"] == digest(text) and item["prompt_tokens"] == band - OUTPUT,
                f"{key}: changed prompt or length")
        yield key, band, text
