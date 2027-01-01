# SPDX-License-Identifier: Apache-2.0
"""Many people who chat for several turns, beside requests that never come back.

    python3 chats.py http://127.0.0.1:8000 --people 128 --others 1 --turns 5 --out a.json

A round is one turn of every person and ``--others`` unrelated short requests a person, all
in a new random order. ``--at-once`` is how many requests of the later rounds are in flight
together: 1 shows the first token alone, the number of people shows it under load. Texts and
order follow from ``--seed``, so two starts of a server get the same first turns. Start each
with an empty KV cache and give every run on one start a seed of its own.

``again`` is what the turn computed a second time: the tokens of the last prompt and its
answer less the cached ones. After an exact end it is a handful, after a lost one up to a
few hundred.
"""

import argparse
import hashlib
import http.client
import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

WORDS = (
    "river stone market winter letter garden engine window simple bright carry follow "
    "season paper listen travel copper silver planet bridge answer morning colour island "
    "careful village thunder harvest mirror candle forest signal quiet number station"
).split()
QUESTIONS = (
    "Continue the story from here in plain sentences.",
    "Which part of this matters most, and why?",
    "Explain the last point again for a child.",
    "What would you change about it?",
    "Tell me more about the beginning.",
)
# The most tokens a turn computes again when it goes on from the exact end.
EXACT = 8


def ask(base, model, messages, max_tokens):
    address = urlsplit(base)
    body = {
        "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }  # fmt: skip
    connection = http.client.HTTPConnection(address.hostname, address.port, timeout=900)
    began, first, text, usage = time.perf_counter(), None, [], None
    try:
        connection.request(
            "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(300)!r}")
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", ()):
                if piece := choice["delta"].get("content"):
                    first = first or time.perf_counter()
                    text.append(piece)
    finally:
        connection.close()
    if first is None or usage is None:
        raise RuntimeError("an answer without text or usage")
    ended, text = time.perf_counter(), "".join(text)
    details = usage.get("prompt_tokens_details") or {}
    return text, {
        "ttft_s": first - began, "total_s": ended - began,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "cached_tokens": details.get("cached_tokens") or 0,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }  # fmt: skip


def percentile(values, share):
    values = sorted(values)
    return values[min(len(values) - 1, int(share * len(values)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--people", type=int, default=128)
    parser.add_argument("--others", type=int, default=1, help="unrelated requests a person and round")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--at-once", type=int, help="requests in flight; default: all people")
    parser.add_argument("--words", type=int, nargs=2, default=(1500, 6000), help="of a first turn")
    parser.add_argument("--answer", type=int, default=128, help="most tokens of an answer")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source = random.Random(args.seed)

    def text(count):
        return " ".join(source.choice(WORDS) for _ in range(count))

    chats = [
        [{"role": "user", "content": f"{text(source.randrange(*args.words))}\n\n{QUESTIONS[0]}"}]
        for _ in range(args.people)
    ]
    before, records, spans = [None] * args.people, [], []

    def turn(who, number):
        if number:
            question = QUESTIONS[(who + number) % len(QUESTIONS)]
            chats[who].append({"role": "user", "content": question})
        answer, record = ask(args.base, args.model, chats[who], args.answer)
        chats[who].append({"role": "assistant", "content": answer})
        last, before[who] = before[who], record
        record.update(person=who, turn=number)
        if last:
            known = last["prompt_tokens"] + last["completion_tokens"]
            record["again"] = known - record["cached_tokens"]
        return record

    def alone(prompt, number):
        message = {"role": "user", "content": prompt}
        return {**ask(args.base, args.model, [message], 16)[1], "person": None, "turn": number}

    for number in range(args.turns):
        work = [*range(args.people)]
        work += [text(source.randrange(150, 400)) for _ in range(args.people * args.others)]
        source.shuffle(work)
        at_once = min(32, args.people) if number == 0 else args.at_once or args.people
        began = time.perf_counter()
        with ThreadPoolExecutor(at_once) as pool:
            records += pool.map(
                lambda item: (turn if isinstance(item, int) else alone)(item, number), work
            )
        if number:
            spans.append(time.perf_counter() - began)

    later = [record for record in records if record["turn"] and record["person"] is not None]
    summary = {"arguments": vars(args), "later_turns": len(later)}
    if later:
        times = [record["ttft_s"] for record in later]
        again = [record["again"] for record in later]
        tokens = sum(record["completion_tokens"] for record in records if record["turn"])
        summary.update(
            exact_end=sum(a <= EXACT for a in again) / len(later),
            again_mean=statistics.mean(again), again_most=max(again),
            ttft_mean_s=statistics.mean(times), ttft_p50_s=percentile(times, 0.5),
            ttft_p90_s=percentile(times, 0.9), ttft_p99_s=percentile(times, 0.99),
            output_tok_s=tokens / sum(spans),
        )  # fmt: skip
    with open(args.out, "w") as out:
        json.dump({"summary": summary, "records": records}, out, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
