"""Collect an immutable set of synthetic temperature-one continuations for local replay."""
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hosted
from hosted import Invalid, cost, require
import rsi_register
from rsi_cases import OUTPUT, prompts

# Peak, no cache discounts. Do not retry failed calls or redraw outliers.
LIMIT = 900000  # 10^-7 USD units, $0.09
PLAN_DIGEST = "cd1173c5a3525d45e9e8777f90f3722b377e64db71b2cb4679759d0a7abab80d"


REGISTER_DIGEST = "5b0dd712ac71c66a0c9f0dbe1d08a1d993c78c3b21f83ddd7b793f9b7ad4aeb4"
REGISTER_LIMIT = 3500000  # $0.35 at off-peak rates
# Keep peak-rate integer units throughout. Off-peak rates are half price,
# so the register may consume twice its stated budget in those units.


def off_peak(now):
    # UTC, conservatively excluding the hour preceding the two peak windows.
    return now.weekday() >= 5 or now.hour >= 10 or now.hour == 4


def dump(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, sort_keys=True, allow_nan=False, separators=(",", ":"))
        file.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def plan(path):
    signature = sha(path)
    require(signature in (PLAN_DIGEST, REGISTER_DIGEST), "wrong prompt plan, use a pinned layout")
    long = signature == REGISTER_DIGEST
    manifest = read(path)
    items = list(rsi_register.prompts(manifest) if long else prompts(manifest))
    ceiling = sum(cost(n - OUTPUT, OUTPUT) for _, n, _ in items)
    require(ceiling <= (2 * REGISTER_LIMIT if long else LIMIT), "collection exceeds the price ceiling")
    return manifest, items, ceiling


def extract(key, band, reply):
    require(reply["model"] == hosted.REMOTE and len(reply["choices"]) == 1,
            f"{key}: wrong model or choice count")
    c, usage = reply["choices"][0], reply["usage"]
    n, m = usage["prompt_tokens"], usage["completion_tokens"]
    require(n == band - OUTPUT and type(m) is int and 0 < m <= OUTPUT
            and usage["total_tokens"] == n + m, f"{key}: expected {band - OUTPUT} input tokens, got {n}, output {m}")
    require(c["finish_reason"] in ("stop", "length") and not c["message"].get("reasoning_content")
            and not c["message"].get("tool_calls"), f"{key}: expected ordinary text")
    rows = c["logprobs"]["content"]
    require(0 < len(rows) <= m, f"{key}: missing scores")
    tokens = []
    for i, t in enumerate(rows):
        value = t["logprob"]
        data = bytes(t["bytes"]) if t.get("bytes") is not None else t["token"].encode()
        require(data and math.isfinite(value) and -9999 < value <= 0,
                f"{key} at {i}: invalid generated token or censored log probability")
        tokens.append([data.hex(), value])
    raw = b"".join(bytes.fromhex(r[0]) for r in tokens)
    visible = c["message"]["content"].encode()
    # A length-limited response may end partway through a multibyte character.
    require(raw == visible or (c["finish_reason"] == "length" and raw.decode("utf8", "replace").encode() == visible),
            f"{key}: generated token bytes do not match the answer")
    require(any(score < 0 for _, score in tokens), f"{key}: no informative scores")
    return dict(name=key, model=reply["model"], temperature=1, created=reply.get("created"),
                fingerprint=reply.get("system_fingerprint"), prompt_tokens=n, output_tokens=m,
                hits=usage.get("prompt_cache_hit_tokens"), finish=c["finish_reason"], tokens=tokens)


def collect(directory, layout, items, post):
    long = layout["schema"] == rsi_register.SCHEMA
    limit = 2 * REGISTER_LIMIT if long else LIMIT
    directory.mkdir(mode=0o700)
    spent = 0
    files = {}
    for key, band, prompt in items:
        path = directory / (key + ".json")
        if long:
            require(off_peak(datetime.datetime.now(datetime.timezone.utc)),
                    f"{key}: register requests require off-peak hours")
        require(spent + cost(band - OUTPUT, OUTPUT) <= limit, "collection would exceed budget")
        data = hosted.body(prompt, hosted.REMOTE)
        data.update(temperature=1, top_p=1, max_tokens=OUTPUT, top_logprobs=1)
        try:
            answer = post(data)
            # Save the selected token bytes and their original scores before proceeding.
            row = extract(key, band, answer)
        except Invalid:
            raise
        except Exception as exc:
            raise Invalid(f"{key}: {type(exc).__name__}, collection stopped") from exc
        row["prompt_sha256"] = layout["cases"][key]["sha256"]
        dump(path, row)
        files[key] = sha(path)
        spent += cost(row["prompt_tokens"], row["output_tokens"])
        print(key, len(row["tokens"]), row["finish"], f"USD before discounts {spent / (2e7 if long else 1e7):.7f}", flush=True)
    dump(directory / "manifest.json", dict(schema=layout["schema"], plan=REGISTER_DIGEST if long else PLAN_DIGEST, files=files,
         collected_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
         model=hosted.REMOTE, peak_cost_units=spent, temperature=1, thinking=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--collect", type=Path, help="make the paid requests into a new private directory")
    args = parser.parse_args()
    layout, items, ceiling = plan(args.plan)
    long = layout["schema"] == rsi_register.SCHEMA
    rate = "off-peak only" if long else "peak"
    print(f"{len(items)} requests, {rate} USD {ceiling / (2e7 if long else 1e7):.7f}", flush=True)
    if args.collect:
        collect(args.collect, layout, items, hosted.provider(timeout=900 if long else 60))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        reason = str(exc) if isinstance(exc, Invalid) else type(exc).__name__
        print(f"reference collection stopped: {reason}", file=sys.stderr)
        sys.exit(2)
