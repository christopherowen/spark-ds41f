#!/usr/bin/env python3
"""Ask about two pictures that look the same to the cache's token compare.

    check.py URL [--model MODEL]

Every position of every picture has the same token id, so two chats that differ only in
their picture are the same tokens. Each layout puts a red circle or a blue square, the
same size, at another place in the prompt: with no whole block, across a block boundary,
in whole blocks, far down. Greedy, thinking off. Both chats run

- alone: each under a cache salt of its own, so neither can meet the other, and
- mixed: under one salt, in turns.

Mixed answers must be the ones given alone:

- other:  a picture's first question after the other picture's. It may also have nothing
          cached from the picture on.
- repeat: the same question twice more for each, in turns.
- next:   each chat's next turn.
- crowd:  both questions twice, all four at once.

``missed`` counts repeats that did not continue from the prompt's end, and
``same_answer`` layouts whose two pictures got one answer, which prove nothing. One JSON
line per layout, then a summary. Exits 1 if any count is not zero. Two to three minutes on
four nodes.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import statistics
import struct
import sys
import time
import urllib.request
import uuid
import zlib

IMAGE = 129264
WORDS = ("harbour ledger copper window seven orchard signal paper river engine quiet "
         "marble northern basket theory lantern velvet station cobalt meadow").split()
QUESTION = "Name the shape in this picture, its colour and the background colour."
FOLLOW = "Now say the same in French, then name one thing of that shape."
SMALL, LARGE = (546, 546), (1092, 1008)  # 184 and 650 tokens
# Words before the picture, its size, words between it and the question.
LAYOUTS = (
    (0, SMALL, 0), (30, SMALL, 0), (60, SMALL, 0), (90, SMALL, 0), (150, SMALL, 0),
    (0, SMALL, 60), (0, SMALL, 200), (40, SMALL, 500),
    (0, LARGE, 90), (300, LARGE, 0), (3000, SMALL, 0), (8000, LARGE, 0),
)


def picture(size, circle, ink, paper) -> str:
    """A circle or a square in the middle of a plain picture, as a PNG data URL."""
    width, height = size
    radius, rows = min(size) // 3, bytearray()
    for y in range(height):
        off = abs(y - height // 2)
        half = 0 if off > radius else int((radius**2 - off**2) ** 0.5) if circle else radius
        side = width // 2 - half
        rows += b"\0" + bytes(paper) * side + bytes(ink) * (2 * half)
        rows += bytes(paper) * (width - side - 2 * half)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def ask(url, model, messages, salt):
    body = {"model": model, "messages": messages, "max_tokens": 48, "temperature": 0,
            "chat_template_kwargs": {"thinking": False}, "cache_salt": salt, "stream": True,
            "return_token_ids": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    begin, first, tokens, text, sent, usage = time.perf_counter(), None, [], "", None, {}
    with urllib.request.urlopen(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            sent = event.get("prompt_token_ids") or sent
            for choice in event.get("choices", ()):
                got = choice.get("token_ids") or []
                if got and first is None:
                    first = time.perf_counter() - begin
                tokens += got
                text += (choice.get("delta") or {}).get("content") or ""
    if not sent or not tokens:
        raise SystemExit("the server did not return token ids")
    details = usage.get("prompt_tokens_details") or {}
    return {"tokens": tokens, "text": text, "first": first, "sent": sent,
            "cached": details.get("cached_tokens") or 0}


def check_layout(url, model, before, size, after, rng):
    def words(count):
        return " ".join(rng.choice(WORDS) for _ in range(count))

    lead, tail = words(before), f"{words(after)}\n{QUESTION}".strip()
    chats = [
        [{"role": "user", "content": [
            *([{"type": "text", "text": lead}] if lead else []),
            {"type": "image_url", "image_url": {"url": shown}},
            {"type": "text", "text": tail},
        ]}]
        for shown in (picture(size, True, (220, 20, 20), (255, 255, 255)),
                      picture(size, False, (20, 40, 220), (255, 220, 0)))
    ]

    def follow(chat, answer):
        return [*chat, {"role": "assistant", "content": answer["text"]},
                {"role": "user", "content": FOLLOW}]

    alone, turns, alone_next = [], [], []
    for chat in chats:
        salt = uuid.uuid4().hex
        alone.append(ask(url, model, chat, salt))
        turns.append(follow(chat, alone[-1]))
        alone_next.append(ask(url, model, turns[-1], salt))
    sent = alone[0]["sent"]
    if sent != alone[1]["sent"]:
        raise SystemExit("the two pictures are not the same tokens")
    length, image_at = len(sent), sent.index(IMAGE)

    salt = uuid.uuid4().hex
    mixed = [[ask(url, model, chat, salt) for chat in chats] for _ in range(3)]
    mixed_next = [ask(url, model, turn, salt) for turn in turns]
    with ThreadPoolExecutor(4) as pool:
        crowd = list(pool.map(lambda i: ask(url, model, chats[i % 2], salt), range(4)))

    def differ(got, want):
        return int(got["tokens"] != want["tokens"])

    repeats = [(got, alone[i]) for turn in mixed[1:] for i, got in enumerate(turn)]
    # Where a prompt goes on from its own end, or from its last whole block.
    end = max((length - 2) // 2 * 2, (length - 1) // 256 * 256)
    return {
        "image_at": image_at,
        "image_tokens": sent.count(IMAGE),
        "prompt_tokens": length,
        "wrong": {
            "other": differ(mixed[0][0], alone[0])
            + int(differ(mixed[0][1], alone[1]) or mixed[0][1]["cached"] > image_at),
            "repeat": sum(differ(*pair) for pair in repeats),
            "next": sum(map(differ, mixed_next, alone_next)),
            "crowd": sum(differ(got, alone[i % 2]) for i, got in enumerate(crowd)),
        },
        "missed": sum(got["cached"] < end for got, _ in repeats),
        "same_answer": 1 - differ(*alone),
        "computed_tokens": {
            "repeat": length - min(got["cached"] for got, _ in repeats),
            "next": max(len(got["sent"]) - got["cached"] for got in mixed_next),
        },
        "first_token_s": {
            "cold": round(statistics.median(got["first"] for got in alone), 4),
            "repeat": round(statistics.median(got["first"] for got, _ in repeats), 4),
            "next": round(statistics.median(got["first"] for got in mixed_next), 4),
        },
    }


def main(argv=None) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from spark_ds41f import api_key

    api_key.install()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    args = parser.parse_args(argv)
    url = args.url.rstrip("/").removesuffix("/v1")
    rng = random.Random(20261224)

    results = []
    for before, size, after in LAYOUTS:
        results.append(check_layout(url, args.model, before, size, after, rng))
        print(json.dumps(results[-1]), flush=True)
    wrong = {case: sum(r["wrong"][case] for r in results) for case in results[0]["wrong"]}
    counts = {name: sum(r[name] for r in results) for name in ("missed", "same_answer")}
    print(json.dumps({
        "summary": "cached image chats asked again",
        "layouts": len(results),
        "wrong": wrong,
        **counts,
        **{field: {case: statistics.median(r[field][case] for r in results)
                   for case in results[0][field]}
           for field in ("computed_tokens", "first_token_s")},
    }))
    return int(any(wrong.values()) or any(counts.values()))


if __name__ == "__main__":
    sys.exit(main())
