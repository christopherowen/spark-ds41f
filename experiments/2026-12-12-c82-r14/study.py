"""Paired functional probes. Run on the head in a reserved window. Keep raw data private."""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

ROOT = Path.cwd()
MODEL = "deepseek-v4.1-flash"
ALIASES = [MODEL, MODEL + "-weightless", MODEL + "-looping"]
URL = "http://127.0.0.1:8000"
GPQA = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"
RIPAL = "c4e8465abc8f7ae7d795cb06e4cea9119e31b2a43613ddb4d027d6cf6e4ce78a"
LENGTHS = {1: 76880, 4: 82493, 8: 89831, 9: 91533, 12: 97143, 13: 98831, 16: 104367}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    with path.open("x") as handle:
        json.dump(obj, handle, ensure_ascii=False)


def client():
    pin = "d430736ed3af6821bf131b711add441b155a8d68"
    path = ROOT / ".work" / "sonar" / pin
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    if git("rev-parse", "HEAD") != pin or git("status", "--porcelain"):
        raise ValueError("need clean pinned Sonar checkout")
    sys.path.insert(0, str(path))
    from sonar import behaviour
    if not Path(behaviour.__file__).resolve().is_relative_to(path.resolve()):
        raise RuntimeError("wrong Sonar module")
    return behaviour


def call(sonar, out, name, body):
    path = out / (name + ".json")
    if path.exists():
        raise FileExistsError(path)
    response = sonar._post(URL + "/v1/chat/completions", body, 1200)
    write(path, response)
    return response


def cases(data):
    path = data / "gpqa.csv"
    if digest(path.read_bytes()) != GPQA:
        raise ValueError("unexpected GPQA source")
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["High-level domain"] == "Physics"]
    def key(r):
        return digest(("1209/" + r["Question"]).encode())
    if len(rows) != 86 or len(set(map(key, rows))) != len(rows):
        raise ValueError("unexpected physics pool")
    for row in sorted(rows, key=key)[:43]:
        identity = key(row)
        names = ["Correct Answer"] + [f"Incorrect Answer {i}" for i in range(1, 4)]
        names.sort(key=lambda name: digest((identity + "/" + name).encode()))
        options = [letter + ". " + row[name] for letter, name in zip("ABCD", names)]
        prompt = "\n".join([row["Question"], *options, "Reply with only the correct letter A, B, C or D."])
        body = dict(model=MODEL, messages=[dict(role="user", content=prompt)],
                    temperature=1.0, top_p=1.0, seed=int(identity[:7], 16),
                    reasoning_effort="high", thinking_token_budget=1024, max_tokens=1280)
        yield identity, body, "ABCD"[names.index("Correct Answer")]


def letter(text):
    text = (text or "").strip().replace("*", "").replace("$", "")
    match = re.fullmatch(r"(?:[Aa]nswer\s*:?\s*)?(?:\\boxed\{([A-D])\}|\(([A-D])\)|([A-D]))[.)]?", text)
    return next((x for x in match.groups() if x), None) if match else None


def gpqa(sonar, data, out):
    items = list(cases(data))
    def one(case):
        key, body, correct = case
        reply = call(sonar, out, "q-" + key, body)
        choice = reply["choices"][0]
        msg = choice["message"]
        answer = letter(msg.get("content"))
        usage = reply["usage"]
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        return dict(id=key, seed=body["seed"], payload=digest(json.dumps(body).encode()),
                    answer=answer, correct=answer == correct, finish=choice["finish_reason"],
                    tokens=usage["completion_tokens"], reasoning=reasoning)
    scores = sonar._in_parallel(items, one, 8)
    write(out / "scores.json", scores)
    print("scored", len(scores), "correct", sum(s["correct"] for s in scores),
          "unparsed", sum(s["answer"] is None for s in scores),
          "finish", dict(collections.Counter(s["finish"] for s in scores)),
          "tokens", sum(s["tokens"] for s in scores),
          "reasoning", sum(s["reasoning"] or 0 for s in scores),
          "missing reasoning counts", sum(s["reasoning"] is None for s in scores))


def paired(data, labels):
    a, b = [read(data / name / "scores.json") for name in labels]
    if len(a) != 43 or [r["payload"] for r in a] != [r["payload"] for r in b]:
        raise ValueError("unmatched runs")
    wins = sum(not x["correct"] and y["correct"] for x, y in zip(a, b))
    losses = sum(x["correct"] and not y["correct"] for x, y in zip(a, b))
    n = wins + losses
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    print("paired", len(a), "gains", wins, "losses", losses, "exact two-sided p", round(p, 4),
          "changed answers", sum(x["answer"] != y["answer"] for x, y in zip(a, b)))


def fixtures(data):
    raw = ROOT / "results/private/realmark/ripal-c82-r12/r12-t0-t0.json"
    if digest(raw.read_bytes()) != RIPAL:
        raise ValueError("wrong telemetry")
    events = read(raw)["runs"]["c=1"]["lanes"][0]["telemetry"]["run"]
    by_task = {}
    for event in events:
        if event["type"] == "task_start":
            task = event["task"]
            fixture = event["fixture"]
        elif event["type"] == "response":
            length = (event.get("body") or {}).get("usage", {}).get("prompt_tokens")
            if length in LENGTHS.values():
                if LENGTHS[task] != length or task in by_task:
                    raise ValueError("ambiguous request")
                by_task[task] = fixture
    for task, length in LENGTHS.items():
        body = read(data / f"{length}.json")
        body.pop("stream_options", None)
        body.update(stream=False, return_token_ids=True, logprobs=True, top_logprobs=5,
                    temperature=0, top_p=1, seed=1)
        yield task, length, by_task[task], body


def ced(sonar, data, out):
    for task, length, fixture, body in fixtures(data):
        name = f"ced-{task}"
        result = call(sonar, out, name, body)
        if result["usage"]["prompt_tokens"] != length:
            raise ValueError("tokenization changed")
        canary.report(name, result, fixture)
        ref = data / "base" / (name + ".json")
        if out.name != "base" and ref.exists():
            canary.compare(read(ref), result)


def loan(sonar, data, out):
    body = canary.chat(canary.LOAN, limit=32768, reasoning_effort="low",
                       return_token_ids=True, logprobs=True, top_logprobs=2,
                       repetition_detection=dict(min_count=12, min_pattern_size=5,
                                                 max_pattern_size=64))
    result = call(sonar, out, "loan", body)
    choice = result["choices"][0]
    reasoning = choice["message"].get("reasoning") or ""
    text = (choice["message"].get("content") or "").replace(",", "")
    values = re.findall(r"(?:PAYMENT|BALANCE_36|INTEREST_36):\s*\$?\s*(\d+\.\d+)", text)
    print("tokens", result["usage"]["completion_tokens"], "finish", choice["finish_reason"],
          "stop", choice.get("stop_reason"), "reasoning", digest(reasoning.encode()),
          "values correct", values == ["9979.09", "655863.79", "165110.97"])
    if out.name != "base":
        canary.compare(read(data / "base/loan.json"), result)


def wide(sonar, data, out):
    def one(i):
        # Distinct prefixes prevent deduplication by prefix caching.
        body = canary.chat(f"Reference {i}. Return only the result of 37 times 41.",
                           limit=32, return_token_ids=True,
                           chat_template_kwargs={"enable_thinking": False})
        choice = call(sonar, out, f"wide-{i}", body)["choices"][0]
        return (choice["message"].get("content") or "").strip() == "1517"
    scores = sonar._in_parallel(list(range(60)), one, 60)
    print("wide responses", len(scores), "exact answers", sum(scores))
    if not all(scores):
        raise SystemExit(1)


def thinking(sonar, data, out):
    # Independent sampled reasoning after the greedy mixed/alone comparisons.
    # This can expose a malformed response. It cannot certify reasoning quality.
    def one(i):
        x, y = 31 + (i % 13), 17 + (i % 11)
        prompt = f"Calculate {x} times {y}. Return only the integer."
        body = canary.chat(prompt, ALIASES[i % 3], limit=640, reasoning_effort="low",
                           thinking_token_budget=512, seed=i + 1209)
        body.update(temperature=1.0, top_p=1.0)
        choice = call(sonar, out, f"sample-{i}", body)["choices"][0]
        msg = choice["message"]
        reason = msg.get("reasoning") or ""
        content = (msg.get("content") or "").strip()
        return dict(alias=i % 3, empty=not content, correct=content == str(x * y),
                    finish=choice["finish_reason"], reasoning_chars=len(reason),
                    replacement="\ufffd" in reason + content,
                    non_latin=bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff]", reason)),
                    repeated=bool(re.search(r"(.{5,64})\1{8}", reason, re.S)))
    rows = sonar._in_parallel(list(range(48)), one, 6)
    write(out / "reasoning-check.json", rows)
    for i, alias in enumerate(ALIASES):
        group = [r for r in rows if r["alias"] == i]
        print("thinking", alias, len(group),
              {key: sum(r[key] for r in group)
               for key in ("correct", "empty", "replacement", "non_latin", "repeated")},
              dict(collections.Counter(r["finish"] for r in group)))


def soak(sonar, data, out):
    # Alternate mixed waves with graph-eligible waves. Retain every response.
    with urllib.request.urlopen(URL + "/v1/models", timeout=10) as response:
        models = {item["id"] for item in json.load(response)["data"]}
    if not models.issuperset(ALIASES):
        raise ValueError("missing model")
    prompts = [
        ("Return only the integer result of 37 * 41.", "1517"),
        ("请只输出汉字上海，不要标点，不要解释。", "上海"),
        ("Copy the following words exactly. No quotes or explanation.\n"
         "amber birch coral drift ember fern glass harbor indigo juniper kite lunar",
         "amber birch coral drift ember fern glass harbor indigo juniper kite lunar"),
    ]
    def one(item):
        i, j, label = item
        prompt, wanted = prompts[j]
        body = canary.chat(prompt, ALIASES[i], limit=64,
                           chat_template_kwargs={"enable_thinking": False}, return_token_ids=True)
        r = call(sonar, out, label, body)["choices"][0]
        text = (r["message"].get("content") or "").strip()
        ids = r.get("token_ids") or []
        return (i, j), (text == wanted and r["finish_reason"] == "stop" and bool(ids),
                        digest(json.dumps(ids).encode()))
    refs = dict(one((i, j, f"alone-{i}-{j}")) for i in range(3) for j in range(3))
    errors = changes = count = wave = 0
    start = time.monotonic()
    while time.monotonic() - start < 300 or wave < 6:
        jobs = [(i, (wave // 2) % 3, f"wave-{wave}-{i}") for i in range(3 - wave % 2)]
        for key, result in sonar._in_parallel(jobs, one, len(jobs)):
            count += 1
            errors += not result[0]
            changes += result[1] != refs[key][1]
        wave += 1
        if wave % 30 == 0:
            print("waves", wave, "responses", count, "errors", errors, "changed", changes)
        time.sleep(0.25)
    print("reference failures", sum(not x[0] for x in refs.values()), "waves", wave,
          "responses", count, "errors", errors, "changed IDs", changes)
    if errors or changes or not all(x[0] for x in refs.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["check", "gpqa", "ced", "loan", "soak", "paired", "wide", "thinking"])
    parser.add_argument("records", type=Path)
    parser.add_argument("label", nargs="?", default="base")
    parser.add_argument("second", nargs="?", default="tau0")
    args = parser.parse_args()
    if args.case == "paired":
        paired(args.records, (args.label, args.second))
    elif args.case == "check":
        client()
        items = list(cases(args.records))
        print("cases", len(items), "identity", digest(json.dumps(items).encode()))
        print("fixtures", [n for _, n, _, _ in fixtures(args.records)])
    else:
        sys.path.insert(0, str(ROOT / "experiments/2026-12-12-c82-quality"))
        import canary
        output = args.records / args.label
        output.mkdir(parents=True, exist_ok=True)
        run = {"gpqa": gpqa, "ced": ced, "loan": loan, "soak": soak,
               "wide": wide, "thinking": thinking}[args.case]
        run(client(), args.records, output)
