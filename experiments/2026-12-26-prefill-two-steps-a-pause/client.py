# SPDX-License-Identifier: Apache-2.0
"""One 130k document read beside 4, 8 and 16 streams that write.

Every text comes from the seeds and the word list below and from the served tokenizer, so
each boot gets the same prompts, at temperature 0. Every prompt is cold: a new
``cache_salt`` matches nothing the server has read. Nothing else may use the server.

    python3 client.py --url http://127.0.0.1:8000 --model NAME --out A1.json

A document starts six seconds after the last stream's first token. The rate while reading
counts the tokens of all streams from sending the document to its first token. The longest
gap is the longest wait of any stream for its next text in that time.
"""

import argparse
import hashlib
import json
import random
import threading
import time
import urllib.request
import uuid

REPEATS = {4: 3, 8: 3, 16: 2}  # streams -> repeats
STREAM_TOKENS = {4: 1100, 8: 800, 16: 600}  # enough to write past the document's first token
DOCUMENT, ANSWER = 130_000, 64
RUN_UP_S, BEFORE_S, LIMIT_S = 6.0, 5.0, 120.0
WORDS = (
    "platforma silownik czujnik ruch serwis klient zamowienie magazyn faktura dostawa "
    "projekt montaz test pomiar temperatura napiecie prad sterownik program wersja blad "
    "naprawa raport zespol termin plan koszt material aluminium stal kabel zlacze "
    "zasilacz rama lozysko przekladnia the of and to in is for with that on as are this "
    "by from"
).split()
QUESTION = "\nWypisz trzy najczestsze slowa z tego tekstu."  # name the three commonest words
TOPICS = [
    "Napisz bardzo dlugie opowiadanie o latarniku.",
    "Napisz bardzo dlugi list do przyjaciela o pracy w warsztacie.",
    "Opisz bardzo obszernie historie kolei w Europie.",
    "Wyjasnij bardzo obszernie, jak dziala silnik spalinowy.",
    "Write a very long story about a mountain rescue team.",
    "Explain at great length how bridges are designed and built.",
    "Opisz bardzo obszernie, jak powstaje chleb, od ziarna do stolu.",
    "Write a very long essay about the history of navigation at sea.",
]


class Request:
    """One streamed answer: when it was sent, its tokens over time, and its text."""

    def __init__(self, client, text, tokens):
        self.client, self.content, self.tokens = client, text, tokens
        self.trace, self.text, self.error = [], "", None

    def run(self):
        body = {
            "cache_salt": uuid.uuid4().hex,
            "stream": True,
            "max_tokens": self.tokens,
            "temperature": 0,
            "ignore_eos": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            "chat_template_kwargs": {"thinking": False},
            "messages": [{"role": "user", "content": self.content}],
        }
        done, self.sent = False, time.perf_counter()
        try:
            with self.client.post("/v1/chat/completions", body) as reply:
                for raw in reply:
                    line = raw.decode().strip()
                    done |= line == "data: [DONE]"
                    if not line.startswith("data: {"):
                        continue
                    event = json.loads(line[6:])
                    if "error" in event:
                        raise RuntimeError(str(event["error"])[:200])
                    delta = (event.get("choices") or [{}])[0].get("delta", {})
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        written = int(event["usage"]["completion_tokens"])
                        self.trace.append((time.perf_counter(), written))
                        self.text += piece
            if not done or not self.trace:
                raise RuntimeError("empty or cut answer")
        except Exception as error:  # a thread must not end unseen
            self.error = repr(error)
        return self

    def written(self, at):
        return max((n for when, n in self.trace if when <= at), default=0)


class Client:
    def __init__(self, url, model):
        self.url, self.model = url.rstrip("/"), model

    def post(self, path, body):
        body = json.dumps({"model": self.model, **body}).encode()
        headers = {"Content-Type": "application/json"}
        return urllib.request.urlopen(
            urllib.request.Request(self.url + path, body, headers), timeout=LIMIT_S
        )

    def count(self, text):
        messages = [{"role": "user", "content": text}]
        with self.post("/tokenize", {"messages": messages, "add_generation_prompt": True}) as reply:
            return len(json.load(reply)["tokens"])

    def document(self, seed):
        """A text of DOCUMENT tokens with the template, or up to 60 fewer."""
        rng = random.Random(seed)
        lines = [
            f"{seed}.{i} " + " ".join(rng.choices(WORDS, k=14)) + f" {rng.randint(0, 99999)}.\n"
            for i in range(DOCUMENT // 12)
        ]
        n = int(DOCUMENT / (self.count("".join(lines[:400])) / 400))
        for _ in range(8):
            text = "".join(lines[:n]) + QUESTION
            got = self.count(text)
            if DOCUMENT - 60 <= got <= DOCUMENT:
                return text
            n += int((DOCUMENT - 20 - got) / 38) or (1 if got < DOCUMENT else -1)
        raise RuntimeError(f"no text of {DOCUMENT} tokens, the last one has {got}")

    def beside(self, count, repeat, text):
        streams = [
            Request(self, f"{TOPICS[i % 8]} Wariant {count}-{repeat}-{i}.", STREAM_TOKENS[count])
            for i in range(count)
        ]
        threads = [threading.Thread(target=each.run, daemon=True) for each in streams]
        end = time.perf_counter() + LIMIT_S
        for thread in threads:
            thread.start()
        while not all(each.trace for each in streams):
            if any(each.error for each in streams) or time.perf_counter() > end:
                raise RuntimeError(f"streams did not start: {[each.error for each in streams]}")
            time.sleep(0.01)
        time.sleep(RUN_UP_S)
        document = Request(self, text, ANSWER).run()
        for thread in threads:
            thread.join(max(0.0, end - time.perf_counter()))
        errors = [each.error for each in (*streams, document) if each.error]
        if errors or any(thread.is_alive() for thread in threads):
            raise RuntimeError(errors[0] if errors else "a stream ran out of time")
        start, first = document.sent, document.trace[0][0]
        wrote = [each.written(first) - each.written(start) for each in streams]
        if min(wrote) < 1 or min(each.trace[-1][0] for each in streams) <= first:
            raise RuntimeError("a stream did not write while the document was read")
        before = sum(each.written(start) - each.written(start - BEFORE_S) for each in streams)
        gaps = [
            after - at
            for each in streams
            for (at, _), (after, _) in zip(each.trace, each.trace[1:])
            if after > start and at < first
        ]
        return {
            "document_s": round(first - start, 3),
            "streams_tok_s_before": round(before / BEFORE_S, 1),
            "streams_tok_s_while_reading": round(sum(wrote) / (first - start), 2),
            "longest_gap_s": round(max(gaps), 3),
            "answers_sha": sha([each.text for each in (*streams, document)]),
        }


def sha(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:12]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    client = Client(args.url, args.model)
    texts = [client.document(940_000 + i) for i in range(max(REPEATS.values()))]
    for _ in range(2):  # the first is a warm-up, the second counts
        alone = Request(client, texts[0], ANSWER).run()
        if alone.error:
            raise RuntimeError(alone.error)
    first = round(alone.trace[0][0] - alone.sent, 3)
    result = {"document_alone": {"document_s": first, "answer_sha": sha(alone.text)}}
    for count, repeats in REPEATS.items():
        result[f"{count} streams"] = rows = []
        for i in range(repeats):
            rows.append(client.beside(count, i, texts[i]))
            print(count, "streams", rows[-1], flush=True)
        time.sleep(1)
    with open(args.out, "w", encoding="utf-8") as out:
        json.dump(result, out, indent=1)


if __name__ == "__main__":
    main()
