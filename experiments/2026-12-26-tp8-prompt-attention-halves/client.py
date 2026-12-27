# SPDX-License-Identifier: Apache-2.0
"""The eight-node client: cold prompts one at a time, then prompts of exact lengths and a
long prompt beside eight streams.

Every text comes from the seeds and the word list below and from the served tokenizer, so
each boot gets the same prompts. Every prompt is cold: a new ``cache_salt`` matches nothing
the server has read. Nothing else may use the server.

    python3 client.py --url http://127.0.0.1:8000 --model NAME --out A1.json

``first_token_ms`` counts from sending the request to the first streamed text. The file must
not exist yet. It is saved as the run goes on, and ``complete`` in it is true only when every
check passed.
"""

import argparse
import hashlib
import json
import os
import random
import statistics
import threading
import time
import urllib.request
import uuid

# Prompt length in tokens with the chat template -> number of texts.
PROMPTS = {29_300: 15, 32_700: 15, 130_000: 6}
EXACT = (32_768, 28_672, 24_576, 16_384)  # twice each; the answers are compared, not the time
EXACT_SLACK = 7
ANSWER = 64
TEMPLATE = {"thinking": False}  # for the requests and for counting their tokens
STREAMS, STREAM_TOKENS, ALONE_TOKENS = 8, 600, 300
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


class Record:
    """The result file. It must not exist yet, so an earlier run is never overwritten.

    What is measured is saved as the run goes on. ``complete`` turns true only at the end,
    and what stops a run is kept as ``error``.
    """

    def __init__(self, path):
        self.path, self.data = path, {"complete": False}
        with open(path, "x", encoding="utf-8"):
            pass
        self.save()

    def save(self):
        part = f"{self.path}.part"
        with open(part, "w", encoding="utf-8") as out:
            json.dump(self.data, out, indent=1)
        os.replace(part, self.path)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if error is None:
            self.data["complete"] = True
        else:
            self.data["error"] = repr(error)
        self.save()


class Client:
    def __init__(self, url, model):
        self.url, self.model = url.rstrip("/"), model
        self.errors = []  # of the streams

    def _request(self, path, body):
        body = {"model": self.model, **body}
        headers = {"Content-Type": "application/json"}
        return urllib.request.Request(self.url + path, json.dumps(body).encode(), headers)

    def _open(self, path, body):
        return urllib.request.urlopen(self._request(path, body), timeout=600)

    def count(self, text):
        messages = [{"role": "user", "content": text}]
        body = {
            "messages": messages,
            "add_generation_prompt": True,
            "chat_template_kwargs": TEMPLATE,
        }
        with self._open("/tokenize", body) as reply:
            return len(json.load(reply)["tokens"])

    def text(self, tokens, seed):
        """A text of ``tokens`` tokens with the template, or up to 60 fewer."""
        rng = random.Random(seed)
        lines = [
            f"{seed}.{i} " + " ".join(rng.choices(WORDS, k=14)) + f" {rng.randint(0, 99999)}.\n"
            for i in range(tokens // 12)
        ]
        n = int(tokens / (self.count("".join(lines[:400])) / 400))
        for _ in range(8):
            text = "".join(lines[:n]) + QUESTION
            got = self.count(text)
            if tokens - 60 <= got <= tokens:
                return text, got
            n += int((tokens - 20 - got) / 38) or (1 if got < tokens else -1)
        raise RuntimeError(f"no text of {tokens} tokens, the last one has {got}")

    def ask(self, text, tokens=ANSWER, salt=None, times=None):
        """Seconds to the first text, and the whole answer at temperature 0."""
        body = {
            "cache_salt": salt or uuid.uuid4().hex,
            "stream": True,
            "max_tokens": tokens,
            "temperature": 0,
            "ignore_eos": True,
            "chat_template_kwargs": TEMPLATE,
            "messages": [{"role": "user", "content": text}],
        }
        request = self._request("/v1/chat/completions", body)
        start, first, answer, done = time.perf_counter(), None, "", False
        with urllib.request.urlopen(request, timeout=600) as reply:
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
                    now = time.perf_counter()
                    first = now - start if first is None else first
                    answer += piece
                    if times is not None:
                        times.append(now)
        if first is None or not done:
            raise RuntimeError("empty or cut answer")
        return first, answer

    def exact(self, tokens, seed):
        """A prompt the server counts as ``tokens``, or up to EXACT_SLACK fewer."""
        base, off = self.text(tokens - 80, seed)[0].removesuffix(QUESTION), 0
        for _ in range(2):
            pad = 0
            for _ in range(8):
                text = base + " a" * pad + QUESTION
                got = self.count(text) + off
                if got == tokens:
                    break
                pad = max(0, pad + tokens - got)
            body = {
                "messages": [{"role": "user", "content": text}],
                "chat_template_kwargs": TEMPLATE,
                "cache_salt": uuid.uuid4().hex,
                "max_tokens": ANSWER,
                "temperature": 0,
                "ignore_eos": True,
            }
            with self._open("/v1/chat/completions", body) as raw:
                reply = json.load(raw)
            counted = int(reply["usage"]["prompt_tokens"])
            if tokens - EXACT_SLACK <= counted <= tokens:
                message = reply["choices"][0]["message"]
                content, thought = message.get("content"), message.get("reasoning_content")
                return counted, (content or "") + (thought or "")
            off += counted - got
        raise RuntimeError(f"a prompt of {counted} tokens instead of {tokens}")

    def streams(self, number, tokens, salt):
        answers, times = [""] * STREAMS, [[] for _ in range(STREAMS)]

        def one(i):
            text = f"{TOPICS[i]} Wariant {number}-{i}."
            try:
                answers[i] = self.ask(text, tokens, salt, times[i])[1]
            except Exception as error:  # a thread must not end unseen
                self.errors.append(repr(error))

        threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(STREAMS)]
        for thread in threads:
            thread.start()
        return threads, answers, times

    def beside(self, number, document, row, save):
        """A long prompt while eight streams write, then the same streams without it.

        ``row`` gets each reading as soon as there is one.
        """
        salt = uuid.uuid4().hex
        threads, answers, times = self.streams(number, STREAM_TOKENS, salt)
        while min(map(len, times)) < 8:
            if not all(thread.is_alive() for thread in threads):
                raise RuntimeError(f"a stream ended before the prompt was sent {self.errors}")
            time.sleep(0.01)
        start = time.perf_counter()
        first, answer = self.ask(document, ANSWER, salt)
        row.update(first_token_s=round(first, 2), document_sha=sha(answer))
        save()
        for thread in threads:
            thread.join(240)
        if not all(answers):
            raise RuntimeError(f"a stream failed beside the prompt {self.errors}")
        if any(each[-1] < start + first for each in times):
            raise RuntimeError("a stream ended before the prompt was read")
        row["streams_sha"] = sha(answers)
        save()
        threads, alone, _ = self.streams(number, ALONE_TOKENS, uuid.uuid4().hex)
        for thread in threads:
            thread.join(240)
        if not all(alone):
            raise RuntimeError(f"a stream failed without the prompt {self.errors}")
        row["streams_alone_sha"] = sha(alone)
        save()


def sha(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:12]


def measure(client, record):
    result = record.data
    texts = {n: [client.text(n, 1000 * i + n) for i in range(k)] for n, k in PROMPTS.items()}
    for n, each in texts.items():
        result[n] = {"tokens": [t[1] for t in each], "first_token_ms": []}
    answers = {n: [] for n in texts}
    for n in texts:
        client.ask(client.text(n, 7)[0])  # warm-up, not counted
    for i in range(max(PROMPTS.values())):  # the lengths take turns
        for n in (n for n in texts if i < PROMPTS[n]):
            first, answer = client.ask(texts[n][i][0])
            result[n]["first_token_ms"].append(round(1000 * first, 1))
            answers[n].append(answer)
            result[n]["answers_sha"] = sha(answers[n])
            record.save()
    for n in texts:
        print(n, statistics.median(result[n]["first_token_ms"]), "ms", result[n]["answers_sha"])

    for i, n in enumerate(EXACT):
        result[f"exactly {n}"] = row = {"tokens": []}
        pair = []
        for j in range(2):
            counted, answer = client.exact(n, 900_000 + 10 * i + j)
            row["tokens"].append(counted)
            pair.append(answer)
            row["answers_sha"] = sha(pair)
            record.save()
    for i in (4, 5):
        document = client.text(130_000, 910_000 + i)[0]
        result[f"beside eight streams {i - 3}"] = row = {}
        client.beside(i, document, row, record.save)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with Record(args.out) as record:
        measure(Client(args.url, args.model), record)


if __name__ == "__main__":
    main()
