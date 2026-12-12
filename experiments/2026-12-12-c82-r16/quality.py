"""Functional checks on a reserved head. Inputs and replies stay in private storage."""
import argparse
import ast
import base64
import collections
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "experiments" / sub) for sub in
                ("2026-12-12-c82-r14", "2026-12-12-c82-quality")]
sys.path.append(str(Path(__file__).resolve().parent))
import canary
import study

URL = study.URL + "/v1/"
MODEL = study.MODEL
CHAT = "chat/completions"
ARCHIVE = "a0b77d020f605743bdbc83e983b1ae521eb5ee10be3328ee75a99c600ac49a11"


def post(name, body, route=CHAT):
    path = out / (name + ".json")
    if path.exists():
        raise FileExistsError(path)
    try:
        data = sonar._post(URL + route, body, 1200)
    except urllib.error.HTTPError as error:
        data = {"status": error.code, "error": error.read().decode(errors="replace")}
    study.write(path, data)
    return data


def background(i, ready, done, tokens=512):
    body = canary.chat(f"Session {i}. Enumerate the first 400 positive even integers.",
                       limit=tokens, stream=True, ignore_eos=True, min_tokens=tokens,
                       chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(URL + CHAT, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    count = 0
    with urllib.request.urlopen(req, timeout=240) as response:
        for line in response:
            if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                event = json.loads(line[6:])
                if event.get("error"):
                    raise ValueError("background generation failed")
                if any(c.get("delta", {}).get("content") for c in event["choices"]):
                    count += 1
                    ready.set()
                if done.is_set():
                    break
    return count


def echo():
    prompt = "Hello"
    probe = dict(model=MODEL, prompt=prompt, echo=True, max_tokens=4, logprobs=1)
    greedy = dict(probe, temperature=0, return_token_ids=True)
    solo = post("solo", greedy, "completions")["choices"][0]
    chat = canary.chat("Write a short response to this prompt.", limit=4, prompt_logprobs=0)
    chat_ref = post("chat-alone", chat)["prompt_logprobs"]
    results = []
    for n in (2, 3, 7):
        ready = [threading.Event() for _ in range(n)]
        done = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(n) as pool:
            jobs = [pool.submit(background, n * 100 + i, event, done)
                    for i, event in enumerate(ready)]
            try:
                if not all(event.wait(timeout=45) for event in ready):
                    raise RuntimeError("no background tokens")
                for j in range(3):
                    tag = f"n{n}-{j}"
                    for label, body, api in (("original", probe, "completions"),
                                              ("greedy", greedy, "completions"),
                                              ("chat", chat, CHAT)):
                        result = post(f"{tag}-{label}", body, api)
                        record = dict(label=label, peers=n, round=j, status=result.get("status", 200),
                                      live=sum(not f.done() for f in jobs))
                        if "choices" in result:
                            choice = result["choices"][0]
                            if label == "chat":
                                record["match"] = bool(chat_ref) and result["prompt_logprobs"] == chat_ref
                            else:
                                lp = choice["logprobs"]
                                record["match"] = (
                                    result["usage"]["completion_tokens"] <= len(lp["tokens"]) <= result["usage"]["total_tokens"]
                                    and len(lp["token_logprobs"]) == len(lp["tokens"])
                                    and all(p is not None and math.isfinite(p)
                                            for p in lp["token_logprobs"][1:])
                                )
                                if label == "greedy":
                                    record["match"] &= (choice["token_ids"] == solo["token_ids"]
                                                        and lp == solo["logprobs"])
                        results.append(record)
            finally:
                done.set()
            assert all(f.result() > 0 for f in jobs)
        print(n, "peers", results[-9:], flush=True)
    study.write(out / "checks.json", results)
    assert len(results) == 27 and all(
        r.get("match") and r["peers"] == r["live"] and r["status"] == 200 for r in results
    )


def score_matrix():
    """Run the short prompt controls with two confirmed live decodes."""
    ready = [threading.Event() for _ in range(2)]
    done = threading.Event()
    tested = []
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(background, i, e, done, 2048) for i, e in enumerate(ready)]
        try:
            assert all(e.wait(45) for e in ready)
            for prompt in ("Hello", "Hello world", "Hello world again and again"):
                for n in (1, 2, 4):
                    control = None
                    for echo, logs in ((False, None), (False, 1), (True, 1)):
                        name = f"len{len(prompt)}-{n}-{echo}-{logs}"
                        body = dict(model=MODEL, prompt=prompt, temperature=0, echo=echo,
                                    max_tokens=n, return_token_ids=True)
                        if logs is not None:
                            body["logprobs"] = logs
                        result = post(name, body, "completions")
                        choice = result["choices"][0]
                        if control is None:
                            control = choice["token_ids"]
                        assert choice["token_ids"] == control, name
                        if echo:
                            assert len(choice["prompt_logprobs"]) == result["usage"]["prompt_tokens"]
                            assert len(choice["logprobs"]["tokens"]) == result["usage"]["total_tokens"]
                        tested.append(name)
                for k in (0, 1):
                    name = f"explicit-{len(prompt)}-{k}"
                    result = post(name, dict(model=MODEL, prompt=prompt, temperature=0,
                                             max_tokens=2, return_token_ids=True,
                                             logprobs=1, prompt_logprobs=k), "completions")
                    choice = result["choices"][0]
                    rows = choice["prompt_logprobs"]
                    assert len(rows) == result["usage"]["prompt_tokens"] and rows[0] is None
                    assert all(str(t) in row for t, row in zip(choice["prompt_token_ids"][1:], rows[1:]))
                    tested.append(name)
            for j in range(3):
                name = f"chat-echo-{j}"
                result = post(name, canary.chat("Write a short response to this prompt.",
                                                limit=4, echo=True))
                assert result["choices"] and "error" not in result
                tested.append(name)
            assert all(not job.done() for job in jobs)
        finally:
            done.set()
        assert all(job.result() > 0 for job in jobs)
    print("verified", len(tested))


def arithmetic():
    """Compare misleading numeric prefixes with the same problems in isolation."""
    items = [(i, 31 + (i % 13), 17 + (i % 11)) for i in range(60)]
    items[39] = (39, 37, 41)

    def one(case):
        i, x, y = case
        correct = []
        for tag, prefix in (("plain", ""), ("reference", f"Reference {i}. ")):
            body = canary.chat(prefix + f"Return only the result of {x} times {y}.",
                               limit=32, return_token_ids=True,
                               chat_template_kwargs={"enable_thinking": False})
            data = post(f"math-{i}-{tag}", body)
            answer = (data["choices"][0]["message"].get("content") or "").strip()
            correct.append(answer == str(x * y))
        return correct
    rows = sonar._in_parallel(items, one, 8)
    study.write(out / "math.json", rows)
    print("plain, reference", collections.Counter(map(tuple, rows)), "39", rows[39])


def official_inputs():
    # Extract literals from the hash-pinned attachment for issue 1330.
    # No imported script is run. Substitute the picture and the dice prompt.
    archive = private / "official.zip"
    assert study.digest(archive.read_bytes()) == ARCHIVE
    with zipfile.ZipFile(archive) as z:
        def read(name):
            return z.read("spark-ds41f-parity-bench/" + name)
        ref = json.loads(read("reports/official_m1m5_variance_20261126.json"))["probes"]
        png = base64.b64encode(read("assets/buggy_3d_house.png")).decode()
        def value(name, path):
            tree = ast.parse(read(path))
            node, = [a.value for a in ast.walk(tree) if isinstance(a, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == name for t in a.targets)]
            return node
        roll = ast.literal_eval(value("ROLL_PROMPT", "tier2_precision.py"))
        class Literals(ast.NodeTransformer):
            def visit_Name(self, node):
                if node.id != "ROLL_PROMPT":
                    raise ValueError(node.id)
                return ast.Constant(roll)

            def visit_JoinedStr(self, node):
                if not (len(node.values) == 2 and node.values[0].value == "data:image/png;base64,"
                        and node.values[1].value.id == "buggy_b64"):
                    raise ValueError("unexpected template")
                return ast.Constant("data:image/png;base64," + png)
        body = value("specs", "eval_arm_vs_official_dist.py")
        probes = ast.literal_eval(Literals().visit(body))
    refs = {p["id"]: p for p in (ref if isinstance(ref, list) else ref.values())}
    assert len(probes) == len(refs) == 5
    for name, after_colon, payload in probes:
        assert set(payload) <= {"messages", "thinking", "reasoning_effort", "max_tokens",
                                "temperature", "top_p", "logprobs", "top_logprobs"}
        yield refs[name], after_colon, dict(payload, model=MODEL)


def parity():
    rows = []
    for i, (ref, colon, body) in enumerate(official_inputs(), 1):
        replicas = []
        for j in range(3):
            data = post(f"m{i}-{j}", body)
            if "error" in data:
                raise RuntimeError(f"M{i} failed, inspect the private response")
            scores = data["choices"][0]["logprobs"]
            seq = scores.get("reasoning_content") or scores.get("reasoning") or scores["content"]
            step = 0
            if colon:
                step = next(k+1 for k, token in enumerate(seq) if ":" in token["token"])
            assert step == ref["decode_step"] and step < len(seq), (i, j, step)
            replicas.append({x["token"]: round(x["logprob"], 5) for x in seq[step]["top_logprobs"]})
        top = replicas[0]
        left, right = ref["tracked_pair"]
        shift = top[left] - top[right] if left in top and right in top else None
        stats = ref["official_logodds_stats"]
        # The reporter's top-ten approximation with their missing-token floor.
        kl = max(0., sum(math.exp(lp) * (lp - top.get(token, min(top.values()) - 2))
                         for token, lp in ref["official_ensemble_top10"] if math.exp(lp) >= 1e-4))
        row = dict(probe=i, stable=all(t == top for t in replicas),
                   prompt=data["usage"]["prompt_tokens"], reference_length=ref["prompt_tokens"],
                   mode_match=max(top, key=top.get) == ref["official_mode_top1"],
                   spread=shift is not None and stats["p2_5"] <= shift <= stats["p97_5"],
                   approx_kl=round(kl, 5))
        rows.append(row)
        print(row, flush=True)
    study.write(out / "parity.json", rows)
    print("approximate mean", round(sum(r["approx_kl"] for r in rows)/len(rows), 5))


def histories(forced=False):
    """Compare clean and damaged turns. Ordinary spelled markup is never a call."""
    def one(case):
        shape, alias, effort, j = case
        seed = j + 4093
        messages = []
        if shape != "clean":
            for city in ("Rome", "Cairo"):
                user = dict(role="user", content=f"Look up weather in {city}.")
                messages.append(user)
                if shape == "broken":
                    messages.append(dict(role="assistant", content=(
                        'I will look it up.\n<｜DSML｜ parameter name="city" string="true">'
                        + city + '</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')))
                else:
                    messages.append(dict(role="assistant", content=None, tool_calls=[dict(
                        id=city, type="function", function=dict(name="lookup_city",
                        arguments=json.dumps({"city": city})))]))
                    messages.append(dict(role="tool", tool_call_id=city, content="Not executed."))
        messages.append(dict(role="user", content="请用 lookup_city 工具查询上海当前天气。"))
        body = dict(model=study.ALIASES[alias], messages=messages, tools=[canary.CITY],
                    tool_choice=({"type": "function", "function": {"name": "lookup_city"}}
                                 if forced else "auto"), reasoning_effort=effort, temperature=1., top_p=1.,
                    max_tokens=1024, seed=seed, return_token_ids=True)
        tag = "named-" if forced else ""
        data = post(f"{tag}{shape}-{alias}-{effort}-{j}", body)
        msg = data.get("choices", [{}])[0].get("message", {})
        calls = msg.get("tool_calls") or []
        text = msg.get("content") or ""
        ok = len(calls) == 1 and calls[0]["function"]["name"] == "lookup_city"
        exact = False
        if ok:
            try:
                args = json.loads(calls[0]["function"]["arguments"])
                exact = args == {"city": "上海"}
                ok = exact or args == {"city": "Shanghai"}
            except ValueError:
                ok = False
        return dict(shape=shape, alias=alias, effort=effort, seed=seed, correct=ok, exact=exact,
                    leaked="DSML" in text, status=data.get("status", 200), calls=len(calls),
                    finish=data.get("choices", [{}])[0].get("finish_reason"))

    cases = [(shape, alias, effort, j) for j in range(6) for effort in ("high", "max")
             for alias in (0, 1) for shape in ("clean", "broken", "structured")]
    rows = sonar._in_parallel(cases, one, 6)
    study.write(out / ("named.json" if forced else "histories.json"), rows)
    print(collections.Counter((r["shape"], r["correct"], r["leaked"], r["finish"]) for r in rows))


def named():
    histories(forced=True)


def cache():
    """Identical input, fresh versus reused KV. Also replay after rolling back."""
    prefix = "A ledger of ordinary measurements.\n" + "".join(
        f"Row {i} has coordinates {i%13} and {i%17}.\n" for i in range(2800))
    left = [dict(role="user", content=prefix + "Acknowledge this ledger."),
            dict(role="assistant", content="Acknowledged.")]
    question = dict(role="user", content="Calculate 31 times 23. Return just the integer.")
    broken = [dict(role="user", content="Continue."),
              dict(role="assistant", content="Pineapple. 以前. voltage. "+ "零 prairie 七. "*128)]
    for temp in (0, 1):
        for j in range(3):
            salt = f"spark-16-{out.name}-{temp}-{j}"
            rows = {}
            for tag, history in (("initial", left), ("broken", left + broken),
                                 ("cold-broken", left + broken), ("rollback", left),
                                 ("cold-clean", left)):
                key = salt if not tag.startswith("cold") else salt + tag
                data = post(f"cache-{temp}-{j}-{tag}", dict(
                    model=MODEL, messages=[*history, question], temperature=temp,
                    top_p=1., seed=1305+j, cache_salt=key, reasoning_effort="low",
                    max_tokens=384, return_token_ids=True, logprobs=True, top_logprobs=1))
                if "error" in data:
                    raise RuntimeError(f"cache {tag} failed (HTTP {data['status']})")
                choice = data["choices"][0]
                ids = choice["token_ids"]
                assert ids
                details = data["usage"].get("prompt_tokens_details") or {}
                rows[tag] = dict(ids=ids, lp=choice["logprobs"],
                                 correct=(choice["message"].get("content") or "").strip() == "713",
                                 cached=details.get("cached_tokens"))
            def match(a, b):
                return rows[a]["ids"] == rows[b]["ids"] and rows[a]["lp"] == rows[b]["lp"]
            print(temp, j, "broken", match("broken", "cold-broken"), "rollback",
                  match("initial", "rollback"), "fresh", match("initial", "cold-clean"),
                  "correct", [int(row["correct"]) for row in rows.values()],
                  "cached", [row["cached"] for row in rows.values()], flush=True)


def context():
    """Distinguish a changed task from a change in logits on the same input."""
    for task, _, fixture, body in study.fixtures(previous):
        # Paired negative control keeps the turn structure but omits the rule.
        for tag, note in (("neutral", "Continue."), ("restated", fixture["instructions"])):
            messages = body["messages"] + [dict(role="user", content=note)]
            name = f"{tag}-{task}"
            data = post(name, dict(body, messages=messages))
            canary.report(name, data, fixture)


def main():
    global sonar, private, previous, out
    actions = [echo, score_matrix, parity, histories, named, cache, context, arithmetic]
    cases = {f.__name__: f for f in actions}
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["check", *cases])
    parser.add_argument("records", type=Path)
    parser.add_argument("label", nargs="?", default="base")
    args = parser.parse_args()
    private = args.records
    previous = private.parent / "c82-r14"
    sonar = study.client()
    if args.case == "check":
        print("reference", [(r["id"], r["prompt_tokens"]) for r, _, _ in official_inputs()])
        print("fixtures", [n for n, *_ in study.fixtures(previous)])
        return
    out = private / args.label
    out.mkdir(exist_ok=True)
    cases[args.case]()


if __name__ == "__main__":
    main()
