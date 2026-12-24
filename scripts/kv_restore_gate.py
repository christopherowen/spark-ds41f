#!/usr/bin/env python3
"""Force conversations out of GPU memory, restore them from NVMe, and compare with a prefill.

    kv_restore_gate.py URL --phase before --state FILE    # needs VLLM_SERVER_DEV_MODE=1
    (restart the engine with the same profile, keeping its saved conversations)
    kv_restore_gate.py URL --phase after --state FILE

*before* asks each question three times: cold, from GPU memory, and from NVMe once the GPU's
prefix cache has been emptied. Then the short ones again all at once, and a follow-up question
in each conversation. *after* asks the same questions of the restarted engine.

Every restored answer must have the text and the token logprobs of the cold one and report most
of its prompt as cached. Reported but not judged: the time to the first token, and how many cold
answers copied the right rows (a wrong one is the model's or the prefill's, not the cache's).

One JSON line per answer, then a summary. Exits 1 if anything is wrong, 2 if it cannot test.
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
import urllib.error
import urllib.request
import uuid

LENGTHS = (8_000, 32_000, 128_000)
WORDS = ("amber basil cedar delta ember fjord grove heron indigo jasper kelp linen maple nickel onyx "
         "pearl quartz raven slate topaz umber velvet willow xenon yarrow zinc").split()
# What a hit may leave to compute: the last part of a block and the replayed window.
RESTORED = 0.8
RESET_SECONDS = 120


class CannotTest(RuntimeError):
    """The engine does not allow the test; nothing was learned about the cache."""


def post(url: str, body: dict | None, timeout: float = 900):
    request = urllib.request.Request(url, data=json.dumps(body or {}).encode(),
                                     headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=timeout)


def rows(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [f"Row {i}: {rng.choice(WORDS)} {rng.choice(WORDS)} {rng.randrange(10_000, 100_000)}"
            for i in range(1, count + 1)]


def question(count: int, seed: int, asked: tuple[int, ...]) -> str:
    return ("Below is a numbered list.\n\n" + "\n".join(rows(count, seed)) + "\n\nCopy rows "
            + ", ".join(map(str, asked)) + " exactly, one per line, and write nothing else.")


def spread(count: int, offset: int = 0) -> tuple[int, ...]:
    """Rows near the start, in the middle and near the end."""
    return 3 + offset, count // 2 + offset, count - 3 - offset


def ask(url: str, model: str, salt: str, messages: list[dict]) -> dict:
    body = {"model": model, "messages": messages, "cache_salt": salt, "temperature": 0, "max_tokens": 160,
            "logprobs": True, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False}}
    began, first, tokens, usage = time.monotonic(), None, [], {}
    with post(f"{url}/v1/chat/completions", body) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise CannotTest(f"the engine refused a request: {event['error']}")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                new = (choice.get("logprobs") or {}).get("content") or []
                if new and first is None:
                    first = time.monotonic() - began
                tokens += [[token["token"], token["logprob"]] for token in new]
    if first is None:
        raise CannotTest("the engine answered without a token")
    return {"text": "".join(token for token, _ in tokens), "tokens": tokens, "seconds": round(first, 3),
            "prompt_tokens": usage["prompt_tokens"],
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0}


def empty_gpu_cache(url: str) -> None:
    """Empty the GPU's prefix cache and leave NVMe's. Refused while blocks are being saved, so
    success also says that everything asked so far is on disk."""
    deadline = time.monotonic() + RESET_SECONDS
    while True:
        try:
            with post(f"{url}/reset_prefix_cache", None) as response:
                if json.load(response)["success"]:
                    return
        except urllib.error.HTTPError as error:
            raise CannotTest(f"POST /reset_prefix_cache: HTTP {error.code}; the engine needs "
                             "VLLM_SERVER_DEV_MODE=1") from None
        if time.monotonic() > deadline:
            raise CannotTest(f"the GPU's prefix cache was still in use after {RESET_SECONDS} s")
        time.sleep(0.5)


class Gate:
    def __init__(self, url: str, model: str) -> None:
        self.url, self.model = url, model
        self.failed = {"cached": 0, "logprobs": 0, "text": 0}
        self.cases = 0
        self.cold = {"right": 0, "asked": 0}
        self.seconds: dict[str, dict[str, list[float]]] = {}

    def ask(self, talk: dict, follow_up: bool = False, salt: str | None = None) -> dict:
        messages = [{"role": "user", "content": question(talk["rows"], talk["seed"], spread(talk["rows"]))}]
        if follow_up:
            asked = ", ".join(map(str, spread(talk["rows"], 5)))
            messages += [{"role": "assistant", "content": talk["cold"]["text"]},
                         {"role": "user", "content": f"Now copy rows {asked} in the same way."}]
        return ask(self.url, self.model, salt or talk["salt"], messages)

    def check(self, case: str, talk: dict, reply: dict, cold: dict | None, follow_up: bool = False,
              timed: bool = True) -> dict:
        """Judge one answer; without ``cold`` it is the prefill the others are held to."""
        wrong, share = [], reply["cached"] / reply["prompt_tokens"]
        if (share > 0) if cold is None else (share < RESTORED):
            wrong.append("cached")
        if cold is None:
            listed = rows(talk["rows"], talk["seed"])
            wanted = "\n".join(listed[row - 1] for row in spread(talk["rows"], 5 if follow_up else 0))
            self.cold["asked"] += 1
            self.cold["right"] += reply["text"].strip() == wanted
        elif reply["text"] != cold["text"]:
            wrong.append("text")
        elif reply["tokens"] != cold["tokens"]:
            wrong.append("logprobs")
        for kind in wrong:
            self.failed[kind] += 1
        self.cases += 1
        if timed:
            self.seconds.setdefault(talk["length"], {}).setdefault(case, []).append(reply["seconds"])
        print(json.dumps({"case": case, "length": talk["length"], "prompt_tokens": reply["prompt_tokens"],
                          "cached": reply["cached"], "seconds": reply["seconds"], "wrong": wrong,
                          **({"text": reply["text"][:200]} if "text" in wrong or cold is None else {})}),
              flush=True)
        return reply

    def together(self, case: str, talks: list[dict]) -> None:
        """The shortest conversations restored all at once."""
        short = [talk for talk in talks if talk["length"] == talks[0]["length"]]
        with ThreadPoolExecutor(len(short)) as pool:
            for talk, reply in zip(short, pool.map(self.ask, short)):
                self.check(case, talk, reply, talk["cold"], timed=False)

    def before(self, lengths: list[int], repeats: int) -> list[dict]:
        empty_gpu_cache(self.url)  # Without dev mode this fails now, not after the long prompts.
        sample = [{"role": "user", "content": question(400, 0, spread(400))}]
        density = 400 / ask(self.url, self.model, uuid.uuid4().hex, sample)["prompt_tokens"]
        talks = [{"length": f"{length // 1000}k", "rows": int(length * density), "seed": 1000 * repeat + length,
                  "salt": uuid.uuid4().hex} for length in sorted(lengths) for repeat in range(repeats)]
        for talk in talks:
            talk["cold"] = self.check("cold", talk, self.ask(talk), None)
            self.check("gpu", talk, self.ask(talk), talk["cold"])
        empty_gpu_cache(self.url)
        for talk in talks:
            self.check("nvme", talk, self.ask(talk), talk["cold"])
        empty_gpu_cache(self.url)
        self.together("nvme-together", talks)
        empty_gpu_cache(self.url)
        for talk in talks:
            cold = self.ask(talk, follow_up=True, salt=uuid.uuid4().hex)
            talk["cold_follow_up"] = self.check("cold-follow-up", talk, cold, None, follow_up=True)
            self.check("nvme-follow-up", talk, self.ask(talk, follow_up=True), cold, follow_up=True)
        empty_gpu_cache(self.url)
        return talks

    def after(self, talks: list[dict]) -> None:
        self.together("restart-together", talks)
        empty_gpu_cache(self.url)
        for talk in talks:
            self.check("restart", talk, self.ask(talk), talk["cold"])
        empty_gpu_cache(self.url)
        for talk in talks:
            self.check("restart-follow-up", talk, self.ask(talk, follow_up=True), talk["cold_follow_up"],
                       follow_up=True)

    def summary(self, phase: str) -> dict:
        return {"summary": "KV restored from NVMe", "phase": phase, "failed": self.failed, "cases": self.cases,
                "cold_answers": self.cold,
                "seconds_to_first_token": {
                    length: {case: round(statistics.median(times), 3) for case, times in cases.items()}
                    for length, cases in self.seconds.items()}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    parser.add_argument("--state", type=Path, required=True, help="what the phase before leaves for the one after")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS), help="prompt tokens")
    parser.add_argument("--repeats", type=int, default=3, help="conversations of each length")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from spark_ds41f import api_key

    api_key.install()
    gate = Gate(args.url.rstrip("/").removesuffix("/v1"), args.model)
    try:
        if args.phase == "before":
            talks = gate.before(args.lengths, args.repeats)
            args.state.parent.mkdir(parents=True, exist_ok=True)
            args.state.write_text(json.dumps(talks))
        else:
            if not args.state.is_file():
                raise CannotTest(f"{args.state} is missing: run --phase before first")
            gate.after(json.loads(args.state.read_text()))
    except CannotTest as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(json.dumps(gate.summary(args.phase)))
    return int(any(gate.failed.values()))


if __name__ == "__main__":
    sys.exit(main())
