#!/usr/bin/env python3
"""Fixed-prompt load for constrained and unconstrained decoding.

Each arm sends the same prompts, the same length and the same seeds, and differs only in
its constraint. Every request ignores end-of-sequence, so a round keeps ``--streams``
requests decoding together until all of them finish. One JSON line a round.
"""

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request

PROSE = (
    "Explain {} to a curious teenager, with concrete examples. Write at least 900 words.",
    "Write a long short story in which {} changes the main character's day.",
    "Compare two different approaches to {} in depth and say when you would choose each.",
    "Write a detailed step-by-step plan for a beginner who wants to get started with {}.",
    "Tell the history of {} in detail, period by period.",
    "Write a long dialogue between a skeptic and an expert about {}.",
    "Design a two-week lesson plan that teaches {}, day by day, with exercises.",
    "Argue at length for and then against the claim that {} matters more than people think.",
)
TOPICS = (
    "hash maps", "photosynthesis", "the printing press", "public-key cryptography",
    "sourdough baking", "plate tectonics", "jazz improvisation", "compound interest",
)
RECORDS = (
    "warehouse parts", "hiking trails", "museum exhibits", "bus routes",
    "coffee varieties", "library books", "satellites", "garden plants",
)
ITEM = {
    "type": "object",
    "properties": {
        "id": {"type": "integer"},
        "name": {"type": "string"},
        "category": {"type": "string"},
        "value": {"type": "number"},
        "active": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
    },
    "required": ["id", "name", "category", "value", "active", "tags"],
    "additionalProperties": False,
}
SCHEMA = {"type": "array", "items": ITEM, "minItems": 200}
# Any text at all: the grammar's whole cost with nothing for it to refuse but
# special tokens, so the text is the unconstrained text.
ANY_TEXT = 'root ::= [\\u0001-\\U0010ffff]*'

GREEDY = {"temperature": 0.0}
SAMPLED = {"temperature": 1.0}
ANY = {"structured_outputs": {"grammar": ANY_TEXT}}
JSON_SCHEMA = {
    "response_format": {
        "type": "json_schema",
        "json_schema": {"name": "records", "schema": SCHEMA},
    }
}
# name: (prompt kind, base sampling, constraint, constrain only the first stream)
ARMS = {
    "greedy": ("prose", GREEDY, {}, False),
    "greedy-any": ("prose", GREEDY, ANY, False),
    "greedy-one-any": ("prose", GREEDY, ANY, True),
    "greedy-json": ("json", GREEDY, {}, False),
    "greedy-json-schema": ("json", GREEDY, JSON_SCHEMA, False),
    "sampled": ("prose", SAMPLED, {}, False),
    "sampled-any": ("prose", SAMPLED, ANY, False),
    "sampled-one-any": ("prose", SAMPLED, ANY, True),
    "sampled-json": ("json", SAMPLED, {}, False),
    "sampled-json-schema": ("json", SAMPLED, JSON_SCHEMA, False),
    "sampled-top-p-0.95": ("prose", SAMPLED, {"top_p": 0.95}, False),
    "sampled-top-p-1e-6": ("prose", SAMPLED, {"top_p": 0.999999}, False),
    "sampled-one-top-p": ("prose", SAMPLED, {"top_p": 0.95}, True),
    "sampled-top-k-40": ("prose", SAMPLED, {"top_k": 40}, False),
    "sampled-top-k-wide": ("prose", SAMPLED, {"top_k": 100000}, False),
    "sampled-min-p-0.05": ("prose", SAMPLED, {"min_p": 0.05}, False),
    "sampled-min-p-tiny": ("prose", SAMPLED, {"min_p": 1e-9}, False),
}


def prompt(kind: str, stream: int, round_: int) -> str:
    n = stream + 64 * round_
    if kind == "json":
        return (
            f"Return a JSON array of 200 records about {RECORDS[n % 8]} (set {n}). Each record is "
            "an object with exactly these fields: id (integer), name (string), category "
            "(string), value (number), active (boolean), tags (array of exactly 2 strings). "
            "Return only the JSON array, compact, with no commentary."
        )
    topic = TOPICS[(n // 8 + 3 * n) % 8]
    return f"[{n}] " + PROSE[n % 8].format(topic)


def ask(base: str, model: str, arm: str, stream: int, round_: int, tokens: int) -> dict:
    kind, sampling, constraint, only_first = ARMS[arm]
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt(kind, stream, round_)}],
        "max_tokens": tokens,
        "ignore_eos": True,
        "seed": 1000 + stream + 64 * round_,
        "chat_template_kwargs": {"thinking": False},
        "return_token_ids": True,
        **sampling,
    }
    if constraint and (stream == 0 or not only_first):
        body.update(constraint)
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=900) as reply:
            data = json.load(reply)
    except urllib.error.HTTPError as error:
        return {"error": error.read().decode()[:400], "start": started, "end": time.time()}
    choice = data["choices"][0]
    ids = choice.get("token_ids") or []
    text = choice["message"].get("content") or ""
    return {
        "start": started,
        "end": time.time(),
        "tokens": data["usage"]["completion_tokens"],
        "finish": choice["finish_reason"],
        "sha": hashlib.sha256(json.dumps(ids or text).encode()).hexdigest()[:12],
        "ids": ids,
        "text": text,
    }


def counters(base: str) -> dict:
    with urllib.request.urlopen(base + "/metrics", timeout=30) as reply:
        text = reply.read().decode()
    out = {}
    for name in (
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:generation_tokens_total",
    ):
        out[name.split(":")[1]] = sum(
            float(v) for v in re.findall(rf"^{name}(?:\{{[^}}]*\}})? (\S+)$", text, re.M)
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("out")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--streams", default="1,8")
    parser.add_argument("--tokens", type=int, default=384)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--label", default="")
    options = parser.parse_args()
    arms = options.arms.split(",")
    failed = 0
    with open(options.out, "a", buffering=1) as out:
        for streams in map(int, options.streams.split(",")):
            for round_ in range(options.rounds):
                # Interleaved: drift over a run falls on every arm alike.
                order = arms if round_ % 2 == 0 else arms[::-1]
                for arm in order:
                    if ARMS[arm][3] and streams == 1:
                        continue
                    before = counters(options.base)
                    with concurrent.futures.ThreadPoolExecutor(streams) as pool:
                        replies = list(pool.map(
                            lambda s: ask(options.base, options.model, arm, s, round_, options.tokens),
                            range(streams),
                        ))
                    after = counters(options.base)
                    errors = [r["error"] for r in replies if "error" in r]
                    short = [r for r in replies if r.get("tokens") != options.tokens]
                    failed += bool(errors)
                    record = {
                        "label": options.label, "arm": arm, "streams": streams, "round": round_,
                        "start": min(r["start"] for r in replies),
                        "end": max(r["end"] for r in replies),
                        "metrics": {k: after[k] - before[k] for k in after},
                        "replies": replies,
                    }
                    out.write(json.dumps(record) + "\n")
                    m = record["metrics"]
                    seconds = record["end"] - record["start"]
                    print(
                        f"{arm:<22} x{streams:<3} r{round_} {seconds:7.2f} s "
                        f"{sum(r.get('tokens', 0) for r in replies) / seconds:8.1f} tok/s "
                        f"tok/req-step {m['generation_tokens_total'] / max(1, m['spec_decode_num_drafts_total']):.2f} "
                        f"short {len(short)} {errors[:1] or ''} {replies[0].get('sha')}",
                        flush=True,
                    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
