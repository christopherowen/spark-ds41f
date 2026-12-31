"""Several questions about one cached text: first token, and the answer against a cold one.

    python3 ask.py --url http://127.0.0.1:8000 --model NAME --out boot-1.json

Prompts are token ids for /v1/completions. A cache_salt of its own keeps a prompt cold.
Every answer is asked three times: after the questions before it, beside others, and cold.
Exits with 1 when an answer differs from the cold one."""

import argparse
import http.client
import json
import random
import statistics
import threading
import time
import urllib.parse
import uuid

KINDS = {
    "same 40": lambda source: [40] * 5,
    "same 100": lambda source: [100] * 4,
    "longer": lambda source: [20, 60, 100, 100],
    "any 10-120": lambda source: [source.randint(10, 120) for _ in range(6)],
}


def ask(args, prompt, salt):
    """The answer's text, the seconds to its first token, and the cached tokens if the
    server says them."""
    url = urllib.parse.urlsplit(args.url)
    kind = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    connection = kind(url.hostname, url.port, timeout=900)
    body = json.dumps({
        "model": args.model, "prompt": prompt, "max_tokens": args.tokens, "temperature": 0,
        "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
        "cache_salt": salt,
    })
    began = time.perf_counter()
    connection.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    answer = connection.getresponse()
    if answer.status != 200:
        raise SystemExit(f"HTTP {answer.status}: {answer.read(500)!r}")
    text, first, cached = [], None, None
    for line in answer:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        event = json.loads(line[6:])
        if "error" in event:
            raise SystemExit(f"the server says: {event}")
        for choice in event.get("choices", ()):
            if first is None:
                first = time.perf_counter() - began
            text.append(choice.get("text", ""))
        details = (event.get("usage") or {}).get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens", cached)
    connection.close()
    if first is None:
        raise SystemExit("an answer without a token")
    return "".join(text), first, cached


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--lengths", default="2048,8192,32768,131072")
    parser.add_argument("--texts", type=int, default=4, help="texts a length and kind")
    parser.add_argument("--tokens", type=int, default=32, help="tokens an answer")
    parser.add_argument("--seed", type=int, default=1, help="the same in every boot")
    args = parser.parse_args()
    rows, run = [], uuid.uuid4().hex

    for length in map(int, args.lengths.split(",")):
        for kind, sizes in KINDS.items():
            for number in range(args.texts):
                source = random.Random(f"{args.seed} {length} {kind} {number}")
                # Another place in a 256-token block each time, odd ones too.
                exact = length + (1, 77, 130, 203)[number % 4]
                text = [source.randrange(1000, 50000) for _ in range(exact)]
                prompts = [
                    text + [source.randrange(1000, 50000) for _ in range(size)]
                    for size in sizes(source)
                ]
                salt = f"{run} {length} {kind} {number}"
                warm = [ask(args, prompt, salt + " warm") for prompt in prompts]
                # Beside each other, after the first question only.
                ask(args, prompts[0], salt + " beside")
                beside = [None] * len(prompts)

                def one(index):
                    beside[index] = ask(args, prompts[index], salt + " beside")

                threads = [
                    threading.Thread(target=one, args=(i,)) for i in range(1, len(prompts))
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                for index, prompt in enumerate(prompts):
                    cold = ask(args, prompt, f"{salt} cold {index}")
                    if index and beside[index] is None:
                        raise SystemExit("a question beside others got no answer")
                    rows.append({
                        "length": exact, "about": length, "kind": kind, "question": index + 1,
                        "asks": len(prompt) - exact, "first_token_s": warm[index][1],
                        "cached": warm[index][2], "cold_first_token_s": cold[1],
                        "equal": warm[index][0] == cold[0],
                        "equal_beside": index == 0 or beside[index][0] == cold[0],
                    })
                with open(args.out, "w") as file:
                    json.dump(rows, file, indent=1)

    print("length  kind        question  first token ms (median, worst)  tokens computed  cold ms")
    for length in dict.fromkeys(r["about"] for r in rows):
        for kind in KINDS:
            for question in range(1, 7):
                some = [
                    r for r in rows
                    if (r["about"], r["kind"], r["question"]) == (length, kind, question)
                ]
                if not some:
                    continue
                first = [r["first_token_s"] * 1e3 for r in some]
                left = [
                    r["length"] + r["asks"] - r["cached"]
                    for r in some if r["cached"] is not None
                ]
                cold = statistics.median(r["cold_first_token_s"] for r in some) * 1e3
                computed = f"{statistics.mean(left):.0f}" if left else "not said"
                print(f"{length:6}  {kind:10}  {question:8}  {statistics.median(first):10.1f} "
                      f"{max(first):10.1f}  {computed:>15}  {cold:8.0f}")
    wrong = [r for r in rows if not (r["equal"] and r["equal_beside"])]
    print(f"{len(rows)} questions, {len(wrong)} with another answer than cold")
    for r in wrong[:20]:
        print("  ", {k: r[k] for k in ("length", "kind", "question", "asks", "equal", "equal_beside")})
    raise SystemExit(bool(wrong))


if __name__ == "__main__":
    main()
