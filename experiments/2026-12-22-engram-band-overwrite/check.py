#!/usr/bin/env python3
"""Check that cold prompts are read correctly on both sides of 768 tokens a step.

Each prompt is a numbered list with one access code in the middle; the answer
must contain it. Every request carries its own cache salt, so nothing is served
from the prefix cache, and prompts are the same in every run, so two builds can
be compared. The first cases stay under 768 tokens, where the banded exchange is
off: if one of those fails, the check itself is at fault (exit 2).

    python3 check.py --url http://127.0.0.1:8000 --model MODEL --out runs/fix-1.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import urllib.request
import uuid
from pathlib import Path

LIMIT = 768  # DECODE_1BIT_MAX_ROWS: larger steps exchange the experts in bands
# (prompt tokens, identical prompts sent together)
CASES = (
    (400, 1),
    (700, 1),
    (850, 1),
    (1500, 1),
    (3000, 1),
    (5000, 1),
    (9000, 1),
    (16000, 1),
    (32000, 1),
    (150, 8),
    (150, 16),
    (150, 32),
)
QUESTION = "\nWhat is the access code in the notes above? Reply with the code only."


def build_prompt(lines: int, seed: int) -> tuple[str, str]:
    rng = random.Random(seed)
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    code = f"{''.join(rng.choices(letters, k=3))}-{rng.randrange(1000, 10000)}"
    notes = [
        f"{i}. Shelf {rng.randrange(100, 1000)} holds {rng.randrange(10, 100)} jars."
        for i in range(1, lines + 1)
    ]
    notes[lines // 2] = f"{lines // 2 + 1}. The access code is {code}."
    return "Notes:\n" + "\n".join(notes) + "\n" + QUESTION, code


def ask(url: str, model: str, prompt: str, max_tokens: int = 24) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": 5,
        "chat_template_kwargs": {"thinking": False},
        "cache_salt": uuid.uuid4().hex,
    }
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        reply = json.load(response)
    choice = reply["choices"][0]
    first = ((choice.get("logprobs") or {}).get("content") or [{}])[0]
    return {
        "prompt_tokens": reply["usage"]["prompt_tokens"],
        "text": choice["message"].get("content") or "",
        "first_token": first.get("token"),
        "first_logprob": first.get("logprob"),
    }


def lines_for(url: str, model: str):
    """A function from a prompt size in tokens to a number of note lines."""
    small, large = (
        ask(url, model, build_prompt(n, 0)[0], 1)["prompt_tokens"] for n in (10, 40)
    )
    per_line = (large - small) / 30
    return lambda tokens: max(3, round(10 + (tokens - small) / per_line))


def run_case(url, model, lines, copies, seed) -> dict:
    prompt, code = build_prompt(lines, seed)
    with concurrent.futures.ThreadPoolExecutor(copies) as pool:
        replies = list(pool.map(lambda _: ask(url, model, prompt), range(copies)))
    logprobs = [r["first_logprob"] for r in replies if r["first_logprob"] is not None]
    return {
        "prompt_tokens": replies[0]["prompt_tokens"],
        "copies": copies,
        "code": code,
        "correct": sum(code in r["text"] for r in replies),
        "texts": len({r["text"] for r in replies}),
        "first_logprob_spread": max(logprobs) - min(logprobs) if logprobs else None,
        "replies": replies,
    }


def verdict(results: list[dict]) -> int:
    wrong = [r for r in results if r["correct"] < r["copies"]]
    if any(r["prompt_tokens"] * r["copies"] <= LIMIT for r in wrong):
        return 2
    return int(bool(wrong))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    size = lines_for(args.url, args.model)
    results = []
    print("tokens  copies  correct  texts  first-token logprob spread")
    for repeat in range(args.repeats):
        for index, (tokens, copies) in enumerate(CASES):
            seed = 1000 * repeat + index + 1
            result = run_case(args.url, args.model, size(tokens), copies, seed)
            results.append(result)
            spread = result["first_logprob_spread"]
            print(
                f"{result['prompt_tokens']:6d}  {copies:6d}  "
                f"{result['correct']:3d}/{copies:<3d}  {result['texts']:5d}  "
                f"{'-' if spread is None else format(spread, '.1e')}",
                flush=True,
            )
    code = verdict(results)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"exit": code, "cases": results}, indent=1) + "\n")
    print(
        {
            0: "Every answer is correct.",
            1: "Wrong answers above 768 tokens a step.",
            2: "Wrong answers at 768 tokens or fewer: not the banded exchange.",
        }[code]
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
