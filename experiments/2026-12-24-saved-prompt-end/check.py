#!/usr/bin/env python3
"""Ask cached prompts again and compare every answer with a cold one.

    check.py URL [--model MODEL] [--deep]

Prompts are sent as token ids, so each length is exact. The lengths cover odd and even
prompts and every way a prompt can end near a block boundary. For each length, greedy:

- repeat: the same prompt three more times. The answer must stay the same.
- near:   the same length with another last token. The answer must be its own.
- next:   the prompt, its answer and a new question. Same answer as when cold.
- short:  the prompt plus one token, and the prompt minus one. Same as when cold.
- crowd:  four repeats at once beside two long answers. Same as alone.

"Cold" is the same tokens under a new cache salt. ``first_token_s`` separates repeats
that run no model pass from those whose last rows begin a block of their own and run
one, so one run shows both. ``--deep`` adds 131K prompts. One JSON line per length, then
a summary. Exits 1 if anything is wrong. A few minutes on four nodes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import statistics
import sys
import time
import urllib.request
import uuid

WORDS = ("harbour ledger copper window seven orchard signal paper river engine quiet "
         "marble northern basket theory lantern velvet station cobalt meadow").split()
ANSWER = 48


def ask(url, model, prompt, salt, max_tokens=ANSWER):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
            "ignore_eos": True, "cache_salt": salt, "stream": True, "return_token_ids": True,
            "stream_options": {"include_usage": True}}
    request = urllib.request.Request(f"{url}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    begin, first, tokens, sent, usage = time.perf_counter(), None, [], None, {}
    with urllib.request.urlopen(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", ()):
                sent = choice.get("prompt_token_ids") or sent
                got = choice.get("token_ids") or []
                if got and first is None:
                    first = time.perf_counter() - begin
                tokens += got
    details = usage.get("prompt_tokens_details") or {}
    return {"tokens": tokens, "first": first, "sent": sent, "cached": details.get("cached_tokens")}


def text_tokens(url, model, count, rng):
    """``count`` token ids of plain text, as the server's own tokenizer splits it."""
    words = " ".join(rng.choice(WORDS) for _ in range(count + 64))
    sent = ask(url, model, words, uuid.uuid4().hex, 1)["sent"]
    if not sent or len(sent) < count:
        raise SystemExit("the server did not return enough prompt token ids")
    return sent[:count]


def check_length(url, model, prompt, question, rng):
    length, salt = len(prompt), uuid.uuid4().hex
    other = next(t for t in question if t != prompt[-1])

    first = ask(url, model, prompt, salt)
    repeats = [ask(url, model, prompt, salt) for _ in range(3)]
    wrong = {"repeat": sum(r["tokens"] != first["tokens"] for r in repeats)}
    variants = {
        "near": [prompt[:-1] + [other]],
        "next": [prompt + first["tokens"] + question],
        "short": [prompt + [other], prompt[:-1]],
    }
    asked = [(case, p) for case, prompts in variants.items() for p in prompts]
    # One at a time from the cache, as a client would; the cold ones together.
    warm = [ask(url, model, p, salt)["tokens"] for _, p in asked]
    with ThreadPoolExecutor(6) as pool:
        cold = list(pool.map(lambda item: ask(url, model, item[1], uuid.uuid4().hex)["tokens"], asked))
        for (case, _), got, want in zip(asked, warm, cold):
            wrong[case] = wrong.get(case, 0) + (got != want)
        busy = [pool.submit(ask, url, model, prompt[: 200 + i], uuid.uuid4().hex, 160) for i in range(2)]
        time.sleep(0.3)
        crowd = list(pool.map(lambda _: ask(url, model, prompt, salt), range(4)))
        for job in busy:
            job.result()
    wrong["crowd"] = sum(r["tokens"] != first["tokens"] for r in crowd)
    return {
        "prompt_tokens": length,
        "model_pass": length % 128 in (1, 2, 3),
        "wrong": wrong,
        "cached_tokens": repeats[-1]["cached"],
        "cold_first_token_s": round(first["first"], 4),
        "first_token_s": round(statistics.median(r["first"] for r in repeats), 4),
        "crowd_first_token_s": round(statistics.median(r["first"] for r in crowd), 4),
    }


def main(argv=None) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from spark_ds41f import api_key

    api_key.install()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args(argv)
    url = args.url.rstrip("/").removesuffix("/v1")
    rng = random.Random(20261224)

    lengths = [base + more for base in (256, 8192) for more in (0, 1, 2, 3, 4, 5, 90, 131)]
    lengths += [32768, 32769, 32771, 32858]
    if args.deep:
        lengths += [131072, 131073]
    question = text_tokens(url, args.model, 24, rng)
    results = []
    for length in lengths:
        prompt = text_tokens(url, args.model, length, rng)
        results.append(check_length(url, args.model, prompt, question, rng))
        print(json.dumps(results[-1]), flush=True)

    def median(model_pass, low):
        times = [r["first_token_s"] for r in results
                 if r["model_pass"] == model_pass and low <= r["prompt_tokens"] < 4 * low]
        return statistics.median(times) if times else None

    wrong = {case: sum(r["wrong"][case] for r in results) for case in results[0]["wrong"]}
    print(json.dumps({
        "summary": "cached prompts asked again",
        "lengths": len(results),
        "wrong": wrong,
        "first_token_s": {
            str(low): {"no_model_pass": median(False, low), "model_pass": median(True, low)}
            for low in (256, 8192, 32768, 131072) if any(r["prompt_tokens"] >= low for r in results)
        },
    }))
    return int(any(wrong.values()))


if __name__ == "__main__":
    sys.exit(main())
