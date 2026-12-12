"""Bounded comparison against DeepSeek's hosted Flash model on public synthetic inputs.

Only the explicit 'hosted' command makes paid calls. It accepts no prompt
files, endpoint overrides or credentials on the command line.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import stat
import sys

REMOTE = "deepseek-flash"
LOCAL = "deepseek-v4.1-flash"
OUTPUT_LIMIT = 12
# USD * 10^7 at the 2026-12-12 peak, cache-miss rates. No cache discount.
# https://api-docs.deepseek.com/quick_start/pricing/
BUDGET = 50000  # $0.005 per full collection
PROMPT_ALLOWANCE = 256  # chat template allowance above the ASCII byte count
QUESTION = "Return only the result of 37 times 41."
CASES = (
    ("plain", QUESTION),
    ("reference39", "Reference 39. " + QUESTION),
    ("reference38", "Reference 38. " + QUESTION),
    ("reference40", "Reference 40. " + QUESTION),
    ("reference39_repeat", "Reference 39. " + QUESTION),
    ("over128", "z " * 160 + "\n" + QUESTION),
    ("over2560", "z " * 2600 + "\n" + QUESTION),
    ("over2560_repeat", "z " * 2600 + "\n" + QUESTION),
)


class Invalid(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Invalid(message)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def cost(prompt, completion):
    return 3 * prompt + 12 * completion


def allowance(prompt):
    return len(prompt.encode("ascii")) + PROMPT_ALLOWANCE


def body(prompt, model):
    data = dict(model=model, messages=[dict(role="user", content=prompt)],
                max_tokens=OUTPUT_LIMIT, temperature=0, logprobs=True, top_logprobs=5)
    if model == REMOTE:
        data["thinking"] = {"type": "disabled"}
    else:
        data["chat_template_kwargs"] = {"enable_thinking": False}
    return data


def provider(*, timeout=60):
    path = Path.home() / ".config/spark-ds41f/deepseek-api-key"
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "r", encoding="ascii") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
                and info.st_mode & 0o077 == 0, "use an owner-only key file (chmod 600)")
        key = stream.read(1025).strip()
    require(0 < len(key) <= 1024 and all(32 < ord(c) < 127 for c in key),
            "expected one non-empty API key")

    def post(data):
        # TLS with the standard trust store. No redirect, retry, proxy or debug log.
        conn = http.client.HTTPSConnection("api.deepseek.com", timeout=timeout)
        try:
            conn.request("POST", "/chat/completions", json.dumps(data),
                         {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status == 402:
                raise Invalid("DeepSeek HTTP 402, insufficient API balance, collection stopped")
            require(response.status == 200, f"DeepSeek HTTP {response.status}, collection stopped")
            return json.loads(response.read(131072))
        finally:
            conn.close()

    return post


def candidate(profile):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fidelity
    config = fidelity.configuration(profile)
    # Check live state before using the deployment's pinned Sonar transport.
    fidelity.live_post(profile)
    import study
    sonar = study.client()
    return lambda data: sonar._post(study.URL + "/v1/chat/completions", data, 90), config


def record(name, prompt, model, reply):
    require(reply["model"] == model and len(reply["choices"]) == 1,
            f"{name}: unexpected model or choice count")
    usage = reply["usage"]
    n, m = usage["prompt_tokens"], usage["completion_tokens"]
    require(type(n) is int and 0 < n <= allowance(prompt)
            and type(m) is int and 0 < m <= OUTPUT_LIMIT and usage["total_tokens"] == n + m,
            f"{name}: token usage outside the plan")
    choice = reply["choices"][0]
    message = choice["message"]
    require(choice["finish_reason"] == "stop" and not message.get("reasoning_content")
            and not message.get("reasoning") and not message.get("tool_calls"),
            f"{name}: expected a complete non-thinking answer")
    answer = message["content"]
    tokens = choice["logprobs"]["content"]
    # The local chat API scores the terminal EOS but omits it from text.
    # Compare visible tokens only. Keep the billed output count unchanged.
    if tokens and tokens[-1]["token"] == "<｜end▁of▁sentence｜>":
        tokens = tokens[:-1]
    require(tokens and "".join(t["token"] for t in tokens) == answer,
            f"{name}: missing or misaligned generated scores")
    rows = []
    for i, t in enumerate(tokens):
        lp = t["logprob"]
        require(math.isfinite(lp) and -9999 < lp <= 0, f"{name}: invalid score at {i}")
        # At temperature zero the hosted API can report a point mass with
        # -9999 for every alternative. Do not treat sentinels as real scores.
        top = {digest(item["token"]): item["logprob"] for item in t["top_logprobs"]
               if item["logprob"] != -9999}
        require(top and all(math.isfinite(v) and -9999 < v <= 0 for v in top.values()),
                f"{name}: invalid alternative scores at {i}")
        rows.append(dict(token=digest(t["token"]), lp=lp, top=top))
    return dict(name=name, input_sha256=digest(prompt), prompt_tokens=n, output_tokens=m,
                model=model, correct=answer.strip() == "1517", answer_sha256=digest(answer),
                rows=rows)


def collect(directory, model, post, config):
    directory.mkdir(mode=0o700)
    spent = 0
    for name, prompt in CASES:
        require(spent + cost(allowance(prompt), OUTPUT_LIMIT) <= BUDGET, "budget exhausted")
        try:
            data = record(name, prompt, model, post(body(prompt, model)))
        except Invalid as exc:
            if str(exc).startswith(name + ":"):
                raise
            raise Invalid(f"{name}: {exc}") from exc
        except Exception as exc:
            raise Invalid(f"{name}: {type(exc).__name__}, inspect connection or response schema") from exc
        spent += cost(data["prompt_tokens"], data["output_tokens"])
        with open(directory / (name + ".json"), "x") as stream:
            json.dump(data, stream, allow_nan=False)
        print(name, "correct", data["correct"], "tokens", data["prompt_tokens"],
              data["output_tokens"], flush=True)
    with open(directory / "run.json", "x") as stream:
        json.dump(dict(model=model, config=config, peak_cost_units=spent if model == REMOTE else 0),
                  stream)
    if model == REMOTE:
        print(f"USD at peak rates without cache discounts {spent / 1e7:.7f}")


def compare(left, right):
    local_errors, hosted_errors, differences = [], [], []
    for name, prompt in CASES:
        a, b = [json.loads((d / (name + ".json")).read_bytes()) for d in (left, right)]
        for row, model in ((a, LOCAL), (b, REMOTE)):
            require(row["name"] == name and row["model"] == model
                    and row["input_sha256"] == digest(prompt), f"{name}: mismatched run")
        aligned = a["prompt_tokens"] == b["prompt_tokens"]
        same = a["answer_sha256"] == b["answer_sha256"]
        deltas = []
        alternatives = []
        informative = any(t["lp"] < 0 for t in b["rows"])
        if aligned and informative:
            for x, y in zip(a["rows"], b["rows"]):
                # The distributions at the first differing choice still have
                # the same preceding output. Never compare beyond that point.
                alternatives.extend(abs(x["top"][k] - y["top"][k])
                                    for k in x["top"].keys() & y["top"].keys())
                if x["token"] != y["token"]:
                    break
                deltas.append(abs(x["lp"] - y["lp"]))
        identical = same and aligned and [t["token"] for t in a["rows"]] == [t["token"] for t in b["rows"]]
        if informative:
            identical &= a["rows"] == b["rows"]
        print(name, "local/hosted correct", a["correct"], b["correct"], "same answer", same,
              "same input length", aligned, "usable probabilities", informative, "common scored tokens", len(deltas),
              "peak difference", max(deltas, default=None), "common alternatives", len(alternatives),
              "peak alternative difference", max(alternatives, default=None))
        if not a["correct"]:
            local_errors.append(name)
        if not b["correct"]:
            hosted_errors.append(name)
        if not identical:
            differences.append(name)
    print("incorrect against 37 * 41", "local", local_errors, "hosted", hosted_errors)
    print("comparison differences", differences)
    # Retain the joint screen. Agreement alone never certifies either result.
    return int(bool(local_errors or hosted_errors or differences))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("plan")
    modes.add_parser("hosted").add_argument("output", type=Path)
    local = modes.add_parser("candidate")
    local.add_argument("profile", type=Path)
    local.add_argument("output", type=Path)
    check = modes.add_parser("compare")
    check.add_argument("candidate", type=Path)
    check.add_argument("hosted", type=Path)
    args = parser.parse_args()
    estimate = sum(cost(allowance(p), OUTPUT_LIMIT) for _, p in CASES)
    require(estimate <= BUDGET, "plan exceeds the per-run budget")
    if args.action == "plan":
        print(f"{len(CASES)} fixed requests, at most {len(CASES) * OUTPUT_LIMIT} output tokens, "
              f"estimated USD at peak rates with input allowance {estimate / 1e7:.7f}")
    elif args.action == "compare":
        return compare(args.candidate, args.hosted)
    elif args.action == "candidate":
        post, config = candidate(args.profile)
        collect(args.output, LOCAL, post, config)
    else:
        collect(args.output, REMOTE, provider(), {})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        # Never include the request, HTTP headers, raw reply or key in an error.
        detail = str(exc) if isinstance(exc, Invalid) else type(exc).__name__
        print(f"hosted comparison stopped: {detail}", file=sys.stderr)
        sys.exit(2)
