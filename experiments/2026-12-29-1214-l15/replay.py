"""Replay synthetic 1214 continuation cases and write one JSON receipt per call."""

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CASES = json.loads(Path(__file__).with_name("cases.json").read_text())
codes = {24: "DAWN-135", 2200: "FOG-812", 4410: "DUSK-555"}
CASES["32k"]["messages"][0]["content"] = (
    "Return the three special codes in order, no explanation.\n"
    + "".join(
        f"Record {j:04d}: archived.\n"
        if j not in codes
        else f"Special code: {codes[j]}\n"
        for j in range(4500)
    )
    + "What are the three codes?"
)


def score(key, message):
    text = message.get("content")
    if key.startswith(("target", "control")) or key == "mixed":
        return bool(
            text
            and text.startswith({"target3": " have", "target4": " you"}.get(key, " I"))
        )
    if key == "tool":
        call = message["tool_calls"][0]["function"]
        return call["name"] == "lookup" and json.loads(call["arguments"]) == {
            "order": "A731"
        }
    if key == "json":
        return json.loads(text) == {"sum": 42}
    exact = {
        "code": "list(dict.fromkeys(xs))",
        "think": "1591",
        "32k": "DAWN-135, FOG-812, DUSK-555",
    }
    if key in exact:
        return text == exact[key]
    return bool(text and text.strip()) and not any(
        t in text for t in ("\n can", "###", "<ds_")
    )


def run(job):
    url, model, expected, key, single = job
    body = dict(CASES[key], model=model)
    if single:
        body["max_tokens"] = 1
    row = {"case": key, "model": model, "expected": expected, "ok": False}
    try:
        req = urllib.request.Request(
            url.rstrip("/") + "/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as response:
            result = json.load(response)
        row["response"] = result
        message = result["choices"][0]["message"]
        row["newline"] = (message.get("content") or "").startswith("\n")
        row["ok"] = result["model"] == expected and score(key, message)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        row["error"] = str(exc)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True, help="Backend URL including /v1")
    parser.add_argument("--models", nargs=2, required=True)
    parser.add_argument(
        "--gateway", nargs=3, metavar=("URL", "BASE_ALIAS", "WEIGHTLESS_ALIAS")
    )
    parser.add_argument(
        "--suite", choices=["prefix", "single", "full"], default="prefix"
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    full = args.suite == "full"
    if args.gateway and not full:
        parser.error("Gateway replay requires --suite full")

    def jobs():
        for i, model in enumerate(args.models):
            for key in CASES:
                if key == "mixed":
                    continue
                if key == "gateway":
                    if full and args.gateway:
                        yield args.gateway[0], args.gateway[i + 1], model, key, False
                elif full or key.startswith(("target", "control")):
                    yield args.api, model, model, key, args.suite == "single"
            if args.gateway:
                for key in ["target0", "json", "tool"]:
                    yield args.gateway[0], args.gateway[i + 1], model, key, False

    with open(args.out, "x") as f:

        def save(row):
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            print(
                row["model"],
                row["case"],
                row.get("newline"),
                row["ok"],
                row.get("error", ""),
            )

        for job in jobs():
            save(run(job))
        if full:
            with ThreadPoolExecutor(4) as pool:
                for row in pool.map(
                    run,
                    [
                        (args.api, m, m, "mixed", False)
                        for m in args.models + args.models[::-1]
                    ],
                ):
                    save(row)


if __name__ == "__main__":
    main()
