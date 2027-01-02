# SPDX-License-Identifier: Apache-2.0
"""A long conversation gets a new part of 3,000 to 24,000 tokens while eight streams write.

The conversation's history is cached. Every text comes from the seeds and the word list
below and from the served tokenizer, so each boot gets the same prompts, at temperature 0.
Nothing else may use the server.

    python3 client.py --url http://127.0.0.1:8000 --model NAME --history 60000 --out A.json

The longest gap is the longest wait of any stream for its next text between sending the new
part and its first token.
"""

import argparse
import hashlib
import http.client
import json
import os
import random
import statistics
import threading
import time
import uuid
from contextlib import closing
from urllib.parse import urlparse

NEW, REPEATS = (3000, 3900, 4300, 6000, 8000, 12000, 24000), 8
ANSWER, STREAMS, STREAM_TOKENS = 16, 8, 1500
LIMIT_S = 170.0
QUIET_S, QUIET_WINDOW_S = 4.0, 3.0  # no new part before the first and after the last one
WORDS = (
    "platforma czujnik ruch klient zamowienie magazyn dostawa projekt montaz test pomiar "
    "temperatura napiecie prad program wersja raport zespol termin plan koszt material "
    "aluminium stal kabel zlacze zasilacz rama lozysko przekladnia the of and to in is for "
    "with that on as are this by from"
).split()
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
        self.url, self.model = urlparse(url), model

    def _post(self, path, body):
        connection = http.client.HTTPConnection(self.url.hostname, self.url.port, timeout=120)
        body = json.dumps({"model": self.model, **body}).encode()
        connection.request("POST", path, body, {"Content-Type": "application/json"})
        return connection, connection.getresponse()

    def count(self, text):
        connection, reply = self._post("/tokenize", {"prompt": text})
        with closing(connection):
            return len(json.loads(reply.read())["tokens"])

    def ask(self, messages, salt, tokens, out, stop=None):
        """Fills ``out``: when it was sent, (time, tokens so far), the text, prompt counts."""
        out.update(trace=[], text="", error=None)
        body = {
            "messages": messages,
            "cache_salt": salt,
            "stream": True,
            "max_tokens": tokens,
            "temperature": 0,
            "ignore_eos": True,
            "chat_template_kwargs": {"thinking": False},
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        }
        done, out["sent"] = False, time.perf_counter()
        try:
            connection, reply = self._post("/v1/chat/completions", body)
            with closing(connection):
                while raw := reply.readline():
                    line = raw.decode().strip()
                    done |= line == "data: [DONE]"
                    if line.startswith("data: {"):
                        event = json.loads(line[6:])
                        if "error" in event:
                            raise RuntimeError(str(event["error"])[:200])
                        usage = event.get("usage") or {}
                        delta = (event.get("choices") or [{}])[0].get("delta", {})
                        piece = (delta.get("content") or "") + (
                            delta.get("reasoning_content") or ""
                        )
                        if piece:
                            written = int(usage["completion_tokens"])
                            out["trace"].append((time.perf_counter(), written))
                            out["text"] += piece
                        if details := usage.get("prompt_tokens_details"):
                            out["read"] = usage["prompt_tokens"] - (details["cached_tokens"] or 0)
                    if stop and stop.is_set():
                        return
            if not done or not out["trace"]:
                raise RuntimeError("empty or cut answer")
        except Exception as error:  # a thread must not end unseen
            out["error"] = repr(error)


def text(seed, tokens, per_word):
    rng = random.Random(seed)
    note = f"Notatka {rng.randint(0, 10**9)}. "
    return note + " ".join(rng.choices(WORDS, k=round((tokens - 8) / per_word)))


def gap(trace, start, end):
    pairs = zip(trace, trace[1:])
    return max((b - a for (a, _), (b, _) in pairs if b > start and a < end), default=0.0)


def written(trace, at):
    return max((n for when, n in trace if when <= at), default=0)


def sha(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:12]


def timeline(answers):
    """One time line a stream; the count runs on through its answers."""
    line = []
    for answer in list(answers):
        base = line[-1][1] if line else 0
        line += [(when, base + n) for when, n in list(answer.get("trace", []))]
    return line


def reading(turn, lines):
    a, b = turn["sent"], turn["trace"][0][0]
    return {
        "new": turn["new"],
        "repeat": turn["repeat"],
        "read": turn["read"],
        "first_token_s": round(b - a, 3),
        "longest_gap_s": round(max(gap(t, a, b) for t in lines), 3),
        "streams_tok_s": round(sum(written(t, b) - written(t, a) for t in lines) / (b - a), 1),
        "answer_sha": sha(turn["text"]),
    }


def measure(client, history, record):
    per_word = client.count(" ".join(random.Random(1).choices(WORDS, k=2000))) / 2000
    salt, end = uuid.uuid4().hex, time.perf_counter() + LIMIT_S
    question = text("historia", history, per_word) + "\nPotwierdz, ze przeczytales."
    past = [{"role": "user", "content": question}, {"role": "assistant", "content": "Dobrze."}]
    for i in range(3):  # the first reads the history, the others mark where it ends
        first = {}
        turn = {"role": "user", "content": text(f"wstep {i}", 40, per_word)}
        client.ask([*past, turn], salt, 4, first)
        if first["error"]:
            raise RuntimeError(first["error"])

    stop, streams = threading.Event(), [[] for _ in range(STREAMS)]

    def write(i):
        while not stop.is_set():
            streams[i].append({})
            topic = {"role": "user", "content": f"{TOPICS[i]} Wariant {i}-{len(streams[i])}."}
            client.ask([topic], uuid.uuid4().hex, STREAM_TOKENS, streams[i][-1], stop)
            if streams[i][-1]["error"]:
                return

    threads = [threading.Thread(target=write, args=(i,), daemon=True) for i in range(STREAMS)]
    for thread in threads:
        thread.start()
    rng = random.Random(8192)
    record.data.update(history=history, turns=[])
    try:
        while not all(each and each[0].get("trace") for each in streams):
            if time.perf_counter() > end or any(each and each[0].get("error") for each in streams):
                raise RuntimeError("the streams did not start")
            time.sleep(0.05)
        time.sleep(QUIET_S)
        start = time.perf_counter()
        for repeat in range(REPEATS):
            for new in rng.sample(NEW, len(NEW)):
                time.sleep(rng.uniform(0.3, 0.7))
                out = {"new": new, "repeat": repeat}
                turn = {"role": "user", "content": text(f"{new}-{repeat}", new, per_word)}
                client.ask([*past, turn], salt, ANSWER, out)
                failed = out["error"] or next(
                    (e[-1]["error"] for e in streams if e[-1]["error"]), ""
                )
                if failed or time.perf_counter() > end:
                    raise RuntimeError(failed or "out of time")
                record.data["turns"].append(reading(out, [timeline(each) for each in streams]))
                record.save()
        finish = time.perf_counter()
        time.sleep(QUIET_S)
        quiet_end = time.perf_counter()
    finally:
        stop.set()
        for thread in threads:
            thread.join(20)

    lines = [timeline(each) for each in streams]
    total = sum(written(t, finish) - written(t, start) for t in lines)
    record.data["streams_tok_s"] = round(total / (finish - start), 1)
    record.data["streams_tok_s_alone"] = [
        round(
            sum(written(t, x) - written(t, x - QUIET_WINDOW_S) for t in lines) / QUIET_WINDOW_S, 1
        )
        for x in (start, quiet_end)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--history", type=int, default=60_000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with Record(args.out) as record:
        measure(Client(args.url, args.model), args.history, record)
    for new in NEW:
        rows = [row for row in record.data["turns"] if row["new"] == new]
        first = statistics.median(row["first_token_s"] for row in rows)
        print(new, f"{first:.3f} s", f"{statistics.median(r['longest_gap_s'] for r in rows):.2f} s")


if __name__ == "__main__":
    main()
