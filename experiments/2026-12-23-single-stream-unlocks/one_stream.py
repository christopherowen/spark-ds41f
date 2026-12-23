#!/usr/bin/env python3
"""Distinct prompts, one request at a time, each with the sha256 of its text.

usage: one_stream.py BASE_URL [--requests 192] [--tokens 192]

Two uses. Against a recording server it makes the steps ``mid_cut_probe.py`` fits. Against
the control and the cut it must print the same ``text_sha256``: three requests in four are
greedy, the fourth samples at temperature 1 with a fixed seed, and neither output may move.

The topics are not Sonar's, so every timed run reads text the probe has not seen. The order
is shuffled once, so the held-out requests are not all of one kind.
"""
import argparse
import hashlib
import json
import random
import sys
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from spark_ds41f import sonar  # noqa: E402

TOPICS = (
    "woodworking joints", "container ports", "cheese making", "satellite navigation", "sign languages",
    "glacier formation", "public libraries", "electric guitars", "crop rotation", "file compression",
    "the human digestive system", "medieval castles",
)


def requests(count: int) -> list[dict]:
    templates = sonar.module("prompts").TEMPLATES
    made = [
        {"content": template.format(topic=topic),
         **({"temperature": 1.0, "seed": 1000 + i} if i % 4 == 3 else {"temperature": 0})}
        for i, (template, topic) in enumerate((t, s) for s in TOPICS for t in templates)
    ]
    random.Random(0).shuffle(made)
    return made[:count]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("--requests", type=int, default=192)
    parser.add_argument("--tokens", type=int, default=192)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    with urllib.request.urlopen(base + "/v1/models", timeout=60) as response:
        model = json.load(response)["data"][0]["id"]
    every = hashlib.sha256()
    for number, made in enumerate(requests(args.requests)):
        body = {
            "model": model, "messages": [{"role": "user", "content": made.pop("content")}],
            "max_tokens": args.tokens, "ignore_eos": True, "cache_salt": uuid.uuid4().hex,
            "chat_template_kwargs": {"thinking": False}, **made,
        }
        request = urllib.request.Request(
            base + "/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=900) as response:
            text = json.load(response)["choices"][0]["message"]["content"]
        digest = hashlib.sha256(text.encode()).hexdigest()
        every.update(digest.encode())
        print(json.dumps({"request": number, **made, "sha256": digest[:16]}), flush=True)
    print(json.dumps({"summary": "one stream text", "requests": args.requests, "tokens": args.tokens,
                      "text_sha256": every.hexdigest()}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
