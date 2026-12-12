"""One shared-prefix record lookup per power of two through the 1017 limit."""
import hashlib

from hosted import digest, require
from rsi_cases import CHAT_PREFIX, CHAT_SUFFIX, OUTPUT, tokenizer_bytes

LENGTHS = (32768, 65536, 131072, 262144, 524288, 1048576)
SCHEMA = "flash-1017-register-v1"
HEADER = ("This is a register. Each line contains a record ID and its stored letter. "
          "Read the records and answer the lookup request at the end.\n")
LABELS = hashlib.shake_256(b"flash-1017-register-v1").digest(220000)


def key(i):
    return f"R{i:06d}"


def entry(i):
    return f"{key(i)}={'ABCD'[LABELS[i] % 4]}"


def lookup(count):
    # The first three requests target the middle, start and end. Include
    # enough further queries to keep a full suffix available for scoring.
    return [count // 2, 17, count - 18] + [count * j // 32 for j in range(1, 32) if j != 16]


def text(count, pad):
    require(type(count) is int and 1000 <= count <= len(LABELS) and type(pad) is int
            and 0 <= pad <= 64, "invalid register size")
    ids = ", ".join(key(i) for i in lookup(count))
    return (HEADER + "".join(entry(i) + "\n" for i in range(count))
            + "Margin:" + " ." * pad
            + "\nReturn only the requested register lines in the following order. "
              "Copy each complete line including the ID, equals sign and stored letter. "
              "Use one line per record. No explanations or code fences.\n"
            + ids)


def plan(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(tokenizer_bytes(path).decode())
    layout = {}
    for band in LENGTHS:
        target = band - OUTPUT

        def encode(count, pad):
            message = text(count, pad)
            ids = tok.encode(message, add_special_tokens=False).ids
            return message, CHAT_PREFIX + ids + CHAT_SUFFIX

        # Estimate using the measured stride of six-digit register lines.
        overhead = len(encode(1000, 0)[1])
        stride = len(encode(2000, 0)[1]) - overhead
        n = 1000 + (target - overhead) * 1000 // stride
        for _ in range(6):
            _, ids = encode(n, 0)
            pad = target - len(ids)
            if 0 <= pad <= 64:
                break
            n += min(-1, pad * 1000 // stride) if pad < 0 else pad * 1000 // stride
        prompt, ids = encode(n, pad)
        require(len(ids) == target, f"{band}: expected {target} prompt tokens, got {len(ids)}")
        layout[str(band)] = dict(count=n, pad=pad, sha256=digest(prompt), prompt_tokens=target,
                                 ids_sha256=digest(",".join(map(str, ids))))
    return dict(schema=SCHEMA, cases=layout)


def prompts(layout):
    require(layout["schema"] == SCHEMA and set(layout["cases"]) == set(map(str, LENGTHS)),
            "incomplete register layout")
    previous = 0
    for band in LENGTHS:
        name = str(band)
        item = layout["cases"][name]
        prompt = text(item["count"], item["pad"])
        require(item["count"] > previous and item["sha256"] == digest(prompt)
                and item["prompt_tokens"] == band - OUTPUT, f"{band}: prompt plan changed")
        previous = item["count"]
        yield name, band, prompt
