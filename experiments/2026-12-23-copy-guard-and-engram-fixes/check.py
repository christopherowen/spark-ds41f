#!/usr/bin/env python3
"""Ask for long file edits, loops and planted codes, and check every answer.

    check.py URL [--model MODEL] [--repeats N]

- Edits: a one-line change near the top of a file, the rest copied. The answer must
  be the expected file, as plain text and as a tool argument. Files are about 1,700,
  4,900 and 11,000 tokens. The guard's limit is about 3,100 copied in a row.
- Loop: text that repeats itself every 1,066 tokens. The guard must still stop it.
- Codes: an access code early in a cold prompt of 3,000 to 32,000 tokens, alone and
  four different prompts at once.

One JSON line per case, then a summary. Exits 1 if anything is wrong.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import random
import sys
import urllib.request
import uuid

EXPERIMENTS = Path(__file__).resolve().parents[1]
CODES = ((3000, 1), (6000, 1), (9000, 1), (18000, 1), (32000, 1), (3000, 4), (7000, 4))


def load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


files = load("fixture", "2026-12-22-forward-prompt-copy/fixture.py")
notes = load("codes", "2026-12-22-engram-band-overwrite/check.py")


def post(url: str, body: dict) -> dict:
    body = {"temperature": 0, "chat_template_kwargs": {"thinking": False},
            "cache_salt": uuid.uuid4().hex, **body}
    request = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.load(response)
    choice = reply["choices"][0]
    return {"message": choice["message"], "finish": choice["finish_reason"],
            "tokens": reply["usage"]["completion_tokens"]}


def edit(url: str, model: str, rows: int, tool: bool) -> dict:
    source = files.fixture(rows)
    old, new = "HANDLING_FEE_CENTS = 175", "HANDLING_FEE_CENTS = 225"
    task = (f"Edit tariffs.py. Change the line {old} to {new}. Leave every other byte unchanged. "
            "Do not abbreviate or omit any code. ")
    body = {"model": model, "max_tokens": 16384}
    if tool:
        task += "Return the whole updated file with exactly one write_file call and no other text."
        body["tools"] = [{"type": "function", "function": {
            "name": "write_file", "description": "Write a complete file.",
            "parameters": {"type": "object", "required": ["path", "content"], "properties": {
                "path": {"type": "string"}, "content": {"type": "string"}}}}}]
    else:
        task += "Return only the whole updated file, without Markdown fences or explanation."
    body["messages"] = [{"role": "user", "content": f"{task}\n\n<file>\n{source}</file>\n"}]
    reply = post(url, body)
    text, error = reply["message"].get("content") or "", None
    if tool:
        try:
            call, = reply["message"].get("tool_calls") or []
            text = json.loads(call["function"]["arguments"])["content"]
        except (ValueError, KeyError, TypeError) as problem:
            text, error = "", f"{type(problem).__name__}: {problem}"
    # A reply may drop the file's last newline; that is not the guard's doing.
    ok = text.strip("\n") == source.replace(old, new).strip("\n") and reply["finish"] != "length"
    return {"case": "edit", "rows": rows, "tool": tool, "ok": ok, "finish": reply["finish"],
            "tokens": reply["tokens"], **({"error": error} if error else {})}


def loop(url: str, model: str) -> dict:
    body, _ = files.build("cycle", model)
    reply = post(url, body)
    return {"case": "loop", "ok": reply["finish"] == "length" and reply["tokens"] < body["max_tokens"],
            "finish": reply["finish"], "tokens": reply["tokens"]}


def early_code(lines: int, seed: int) -> tuple[str, str]:
    """The notes of the band-overwrite check, with the code on the third line."""
    prompt, code = notes.build_prompt(lines, seed)
    head, *rest = prompt.split("\n")
    planted = next(line for line in rest if code in line)
    rest.remove(planted)
    return "\n".join([head, *rest[:2], planted, *rest[2:]]), code


def codes(url: str, model: str, lines: int, together: int, rng: random.Random) -> dict:
    asked = [early_code(lines, rng.randrange(1 << 30)) for _ in range(together)]
    with ThreadPoolExecutor(together) as pool:
        replies = list(pool.map(lambda item: notes.ask(url, model, item[0]), asked))
    right = [code in reply["text"] for (_, code), reply in zip(asked, replies)]
    return {"case": "code", "prompt_tokens": replies[0]["prompt_tokens"], "together": together,
            "ok": all(right), "right": sum(right),
            "wrong": [reply["text"][:60] for reply, fine in zip(replies, right) if not fine]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    url = args.url.rstrip("/").removesuffix("/v1")

    results = []

    def record(result: dict) -> None:
        results.append(result)
        print(json.dumps(result), flush=True)

    for rows in (65, 217, 500):
        for tool in (False, True):
            record(edit(url, args.model, rows, tool))
    record(loop(url, args.model))
    size, rng = notes.lines_for(url, args.model), random.Random(1478)
    for _ in range(args.repeats):
        for tokens, together in CODES:
            record(codes(url, args.model, size(tokens), together, rng))

    failed = {case: sum(not r["ok"] for r in results if r["case"] == case) for case in ("edit", "loop", "code")}
    print(json.dumps({"summary": "long edits, loops and planted codes", "failed": failed, "cases": len(results)}))
    return int(any(failed.values()))


if __name__ == "__main__":
    sys.exit(main())
