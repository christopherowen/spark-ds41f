"""Replay the reported requests against a private, reserved test endpoint."""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "deepseek-v4.1-flash"
ALIASES = [MODEL, MODEL + "-weightless", MODEL + "-looping"]
CITY = {"type": "function", "function": {
    "name": "lookup_city", "description": "Look up the current local weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}
LOAN = (
    "An equipment and build-out loan of $850,000 at 7.25% APR, compounded and paid "
    "monthly, fully amortizes over 10 years with level payments. Compute the monthly "
    "payment, the remaining principal balance immediately after the 36th payment, "
    "and total interest paid in the first 36 payments.\n\nEnd with 'ANSWERS' then "
    "lines 'PAYMENT: <$>', 'BALANCE_36: <$>', 'INTEREST_36: <$>' (cents)."
)


def request(label, payload, api="chat/completions"):
    out = args.output / (label + ".json")
    if out.exists():
        raise FileExistsError(out)
    req = urllib.request.Request(args.url + "/v1/" + api, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=1200) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        (args.output / (label + ".error")).write_bytes(error.read())
        raise
    with out.open("x") as f:
        json.dump(data, f)
    usage = data["usage"]
    if api == "messages":
        print(label, data["stop_reason"], usage["output_tokens"], flush=True)
        return data
    choice = data["choices"][0]
    message = choice["message"]
    print(label, choice["finish_reason"], usage["completion_tokens"],
          "reasoning", (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
          "content", len(message.get("content") or ""),
          "tools", len(message.get("tool_calls") or []),
          "elapsed", round(time.monotonic() - start, 2), flush=True)
    return data


def chat(text, model=MODEL, limit=700, **kwargs):
    return dict(model=model, messages=[dict(role="user", content=text)],
                temperature=0, max_tokens=limit, **kwargs)


def tools():
    for model in ALIASES[:2]:
        for effort, forced in [("max", False), ("high", False), ("max", True)]:
            label = f"{model}-{effort}-{'named' if forced else 'auto'}"
            choice = {"type": "function", "function": {"name": "lookup_city"}} if forced else "auto"
            result = request(label, chat("请用 lookup_city 工具查询上海当前天气。", model,
                             reasoning_effort=effort, tool_choice=choice, tools=[CITY],
                             return_token_ids=True, logprobs=True, top_logprobs=0))
            calls = result["choices"][0]["message"].get("tool_calls") or []
            ok = len(calls) == 1 and calls[0]["function"]["name"] == "lookup_city"
            if ok:
                ok = json.loads(calls[0]["function"]["arguments"]).get("city") == "上海"
            print(label, "valid_city", ok, flush=True)


def budgets():
    for limit in [0, 50, 100]:
        response = request(f"budget-{limit}", chat("Calculate 37 times 41. Give just the number.",
                reasoning_effort="high", thinking_token_budget=limit))
        message = response["choices"][0]["message"]
        print("budget", limit, "reasoning chars", len(message.get("reasoning") or ""),
              "answer present", "1517" in (message.get("content") or ""))
    request("repeat", chat("Repeat the string qwx qwx qwx continuously 200 times.",
            limit=300, chat_template_kwargs={"enable_thinking": False},
            repetition_detection={"max_pattern_size": 24, "min_pattern_size": 2, "min_count": 3}))


def mixed():
    def run(i, label, barrier=None):
        data = chat("List the cubes of 1 through 30 in ascending order.", ALIASES[i],
                    96, chat_template_kwargs={"enable_thinking": False}, return_token_ids=True)
        if barrier is not None:
            barrier.wait(timeout=10)
        choice = request(label, data)["choices"][0]
        ids = choice.get("token_ids")
        if not ids:
            raise ValueError("no native IDs")
        return hashlib.sha256(json.dumps(ids).encode()).hexdigest()

    with urllib.request.urlopen(args.url + "/v1/models") as response:
        ids = {x["id"] for x in json.load(response)["data"]}
    print("available", sorted(ids), flush=True)
    present = [i for i, name in enumerate(ALIASES) if name in ids]
    refs = {i: run(i, f"alone-{i}") for i in present}
    with concurrent.futures.ThreadPoolExecutor(len(present)) as pool:
        for step in (0, 1):
            barrier = threading.Barrier(len(present))
            jobs = {i: pool.submit(run, i, f"mixed-{step}-{i}", barrier) for i in present}
            print("mixed parity", {i: job.result() == refs[i] for i, job in jobs.items()}, flush=True)
    print("after parity", {i: run(i, f"after-{i}") == refs[i] for i in present[:2]}, flush=True)


def loan():
    result = request("loan", chat(LOAN, limit=32768, reasoning_effort="low"))
    text = (result["choices"][0]["message"].get("content") or "").replace(",", "")
    values = re.findall(r"(?:PAYMENT|BALANCE_36|INTEREST_36):\s*\$?\s*(\d+\.\d+)", text)
    print("loan values", values, "correct", values == ["9979.09", "655863.79", "165110.97"])


def report(label, result, fixture):
    choice = result["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "submit_result":
        print(label, "missing or wrong tool", flush=True)
        return
    try:
        submitted = json.loads(calls[0]["function"]["arguments"])
    except (ValueError, TypeError):
        print(label, "invalid arguments", flush=True)
        return
    target = fixture["target"]
    rule = fixture["transformation"]
    if rule == "reverse_words":
        wanted = " ".join(w[::-1] for w in target["payload"].split())
    elif rule == "remove_vowels":
        wanted = re.sub("[aeiou]", "", target["payload"], flags=re.I)
    else:
        raise ValueError(rule)
    got = submitted.get("text") or ""
    words, output = wanted.split(), got.split()
    matched = sum((collections.Counter(words) & collections.Counter(output)).values())
    source = target["payload"].split()
    previous_rule = sum(a == re.sub("[aeiou]", "", b, flags=re.I)
                        for a, b in zip(output, source))
    correct = sum(a == b for a, b in zip(output, words))
    identity = all(submitted.get(k) == target[k] for k in ("id", "revision"))
    print(label, "identity", identity, "key", submitted.get("key") == fixture["submit_key"],
          "word overlap", matched, "/", max(1, len(words), len(output)),
          "ordered", correct, "remove_vowels", previous_rule, "returned", len(output),
          "exact", got == wanted, "prompt", result["usage"]["prompt_tokens"], flush=True)


def compare(first, second):
    a, b = [item["choices"][0] for item in (first, second)]
    x, y = a["token_ids"], b["token_ids"]
    shared = next((i for i, (l, r) in enumerate(zip(x, y)) if l != r), min(len(x), len(y)))
    print("shared prefix", shared, "lengths", len(x), len(y), "identical", x == y)
    # Tool parsers may omit logprobs. Only compare aligned rows with identical histories.
    la, lb = [(choice.get("logprobs") or {}).get("content") or [] for choice in (a, b)]
    if not la or len(la) != len(x) or len(lb) != len(y):
        print("no aligned logprobs")
        return
    delta = [abs(l["logprob"] - r["logprob"]) for l, r in zip(la[:shared], lb[:shared])]
    print("max shared logprob delta", max(delta, default=None))
    if shared < min(len(x), len(y)):
        for log in (la, lb):
            top = log[shared].get("top_logprobs") or []
            if len(top) > 1:
                print("first differing position", shared, "top-two gap",
                      top[0]["logprob"] - top[1]["logprob"])


def ripal():
    raw = json.loads(args.raw.read_text())
    events = raw["runs"]["c=1"]["lanes"][0]["telemetry"]["run"]
    fixture = next(e["fixture"] for e in events if e["type"] == "task_start" and e["task"] == 16)
    original = next(e["body"] for e in events if e["type"] == "response"
                    and ((e.get("body") or {}).get("usage") or {}).get("prompt_tokens") == 104367)
    report("r12-original", original, fixture)
    body = json.loads(args.body.read_text())
    body.pop("stream_options", None)
    body.update(stream=False, return_token_ids=True, logprobs=True, top_logprobs=5)
    if args.reminder:
        # Separate prompt control. Only the instruction changes between the two reminders.
        for label, note in (("neutral", "Complete the current task using the requested rule."),
                            ("reminder", fixture["instructions"])):
            messages = body["messages"] + [dict(role="user", content=note)]
            data = request(label, dict(body, messages=messages, temperature=0, top_p=1, seed=1))
            report(label, data, fixture)
        return
    for temp, p, seeds in [(0, 1, [1]), (1, 1, [1, 2, 3]), (1, .95, [1, 2, 3])]:
        for seed in seeds:
            label = f"ripal-{temp}-{p}-{seed}"
            data = request(label, dict(body, temperature=temp, top_p=p, seed=seed))
            report(label, data, fixture)
            if args.reference and temp == 0:
                compare(json.loads((args.reference / (label + ".json")).read_text()), data)


if __name__ == "__main__":
    cases = {f.__name__: f for f in (tools, budgets, mixed, loan, ripal)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=cases)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--body", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reminder", action="store_true")
    args = parser.parse_args()
    if args.case == "ripal" and not (args.raw and args.body):
        parser.error("ripal requires --raw and --body")
    args.output.mkdir(parents=True, exist_ok=True)
    cases[args.case]()
