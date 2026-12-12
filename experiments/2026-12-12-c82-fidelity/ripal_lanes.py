"""Rescore or replay all 48 final RIPAL tool calls on their archived histories.

Sonar runs one request per lane at a time. Never feed an assessed answer back
into the following prompt. This is a fixed-history diagnostic, not RealMark.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
from fidelity import require
import replay

RULES = ("remove_vowels", "invert_case", "pig_latin", "reverse_words")
LEVELS = (1, 2, 4)


def transform(payload, rule):
    functions = dict(remove_vowels=lambda w: "".join(c for c in w if c not in "aeiouAEIOU"),
                     invert_case=str.swapcase, pig_latin=lambda w: w[1:] + w[0] + "ay",
                     reverse_words=lambda w: w[::-1])
    return " ".join(functions[rule](word) for word in payload.split())


def grade(choice, fixture):
    calls = choice["message"].get("tool_calls") or []
    if (choice["finish_reason"] != "tool_calls" or len(calls) != 1
            or calls[0]["function"]["name"] != "submit_result"):
        return dict(correct=False, error="wrong_tool")
    try:
        submitted = json.loads(calls[0]["function"]["arguments"])
    except (ValueError, TypeError):
        return dict(correct=False, error="invalid_arguments")
    target = fixture["target"]
    if (type(submitted) is not dict or set(submitted) != {"id", "key", "revision", "text"}
            or type(submitted["revision"]) is not int or type(submitted["text"]) is not str
            or submitted["key"] != fixture["submit_key"]
            or any(submitted[k] != target[k] for k in ("id", "revision"))):
        return dict(correct=False, error="wrong_record_or_fields")
    expected = transform(target["payload"], fixture["transformation"])
    text = submitted["text"]
    # Folding only diagnoses casing. Exact equality still determines the grade.
    return dict(correct=text == expected, edits=replay.distance(expected.split(), text.split()),
                folded_exact=text.casefold() == expected.casefold(),
                folded_edits=replay.distance(expected.casefold().split(), text.casefold().split()))


def lane_cases(lane, tools, level, number):
    messages = []
    pending = {}
    finished = set()
    for phase in ("warmup", "run"):
        for e in lane["telemetry"].get(phase) or []:
            kind = e["type"]
            if kind == "session_start":
                incoming = e["messages"]
                if e.get("continued"):
                    messages.extend(incoming)
                else:
                    messages = incoming[:1] + list(e.get("history") or []) + incoming[1:]
            elif kind == "messages":
                messages.extend(e["messages"])
            elif kind == "task_start":
                task, fixture = e["task"], e["fixture"]
            elif kind == "request":
                require(e.get("context_messages") in (None, len(messages)), "message count changed")
                if phase == "run":
                    pending[e["request_id"]] = (messages.copy(), e["params"])
            elif kind == "response" and phase == "run":
                reply = e["body"]
                choice, = reply["choices"]
                history, params = pending.pop(e["request_id"])
                calls = choice["message"].get("tool_calls") or []
                if not any(item["function"]["name"] == "submit_result" for item in calls):
                    continue
                require(task not in finished, "more than one submission")
                finished.add(task)
                name = f"c{level}-l{number}-t{task}"
                body = dict(max_tokens=params.get("max_tokens", 2048),
                            chat_template_kwargs=params.get("chat_template_kwargs"),
                            temperature=0, top_p=1, seed=1, model=fidelity.MODEL,
                            messages=history, tools=tools, tool_choice="auto",
                            parallel_tool_calls=False, stream=False, return_token_ids=True,
                            logprobs=True, top_logprobs=5)
                yield name, body, fixture, reply
    require(not pending and finished == set(range(1, 1 + 16 // level)), "incomplete lane")


def archive(path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == replay.RIPAL, "wrong telemetry")
    source = json.loads(raw)
    tools = source["config"]["protocol"]["tools"]
    result = {}
    for c in LEVELS:
        lanes = source["runs"][f"c={c}"]["lanes"]
        require(len(lanes) == c, f"wrong lane count at {c}")
        result[c] = [list(lane_cases(lane, tools, c, i)) for i, lane in enumerate(lanes, 1)]
        rules = [item[2]["transformation"] for lane in result[c] for item in lane]
        require(all(rules.count(rule) == 4 for rule in RULES), f"wrong rule counts at {c}")
    return result


def summarize(rows):
    invalid = [k for k, v in rows.items() if "error" in v]
    return dict(exact=sum(v["correct"] for v in rows.values()), count=len(rows), invalid=invalid,
                edits=None if invalid else sum(v["edits"] for v in rows.values()),
                folded_exact=sum(v.get("folded_exact", False) for v in rows.values()),
                folded_edits=None if invalid else sum(v["folded_edits"] for v in rows.values()))


def collect(cases, profile, folder):
    config = fidelity.configuration(profile)
    fidelity.live_post(profile)
    import study
    sonar = study.client()
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    fidelity.save(folder / "config.json", config)

    def serve(case):
        key, body, fixture, original = case
        reply = study.call(sonar, folder, key, body)
        require(reply["usage"]["prompt_tokens"] == original["usage"]["prompt_tokens"],
                f"{key} prompt length changed")
        print(key, grade(reply["choices"][0], fixture), flush=True)

    for level, lanes in cases.items():
        with ThreadPoolExecutor(max_workers=level) as pool:
            for group in zip(*lanes, strict=True):
                list(pool.map(serve, group))


def assess(cases, folder=None):
    rows = {}
    for level, lanes in cases.items():
        for lane in lanes:
            for key, _, fixture, original in lane:
                reply = original if folder is None else fidelity.read(folder / (key + ".json"))
                choice, = reply["choices"]
                row = grade(choice, fixture)
                row.update(level=level, rule=fixture["transformation"])
                if folder is not None:
                    prompt = reply["prompt_token_ids"]
                    sha = fidelity.digest(prompt)
                    require(reply["model"] == fidelity.MODEL and
                            len(prompt) == reply["usage"]["prompt_tokens"]
                            == original["usage"]["prompt_tokens"], f"{key} changed prompt")
                    name = "ced-" + key.split("-t")[1]
                    if level == 1 and name in replay.PROMPTS:
                        require(sha == replay.PROMPTS[name], f"{key} pinned history changed")
                    ids = choice["token_ids"]
                    scores = choice["logprobs"]["content"]
                    require(len(ids) == len(scores) == reply["usage"]["completion_tokens"] > 0
                            and all(r["logprob"] == max(t["logprob"] for t in r["top_logprobs"])
                                    for r in scores), f"{key} invalid greedy reply")
                    row.update(prompt=sha, output=fidelity.digest(ids))
                rows[key] = row
    return rows


def compare(before, after):
    require(set(before) == set(after) and len(after) == 48, "missing or extra tasks")
    for k, v in before.items():
        require(all(v[f] == after[k][f] for f in ("prompt", "rule", "level")),
                f"{k} changed history")
    return dict(fixed=[k for k, v in before.items() if not v["correct"] and after[k]["correct"]],
                lost=[k for k, v in before.items() if v["correct"] and not after[k]["correct"]],
                changed=sum(v["output"] != after[k]["output"] for k, v in before.items()))


def outside_screen(rows):
    used = {"c1-l1-t" + k[4:] for k in replay.PROMPTS if k.startswith("ced-")}
    require(len(used) == 7 and used <= rows.keys() and len(rows) == 48, "incomplete RIPAL panel")
    return summarize({k: v for k, v in rows.items() if k not in used})


def persistent(cases, folders):
    """Count source positions that both runs miss on every optimal alignment."""
    from ripal_stable import stable

    by_rule = {rule: dict(unavoidable=0, same_substitution=0, always_deleted=0) for rule in RULES}
    for lanes in cases.values():
        for lane in lanes:
            for key, _, fixture, _ in lane:
                rule = fixture["transformation"]
                target = transform(fixture["target"]["payload"], rule).split()
                actual = []
                for folder in folders:
                    choice, = fidelity.read(folder / (key + ".json"))["choices"]
                    call, = choice["message"]["tool_calls"]
                    actual.append(json.loads(call["function"]["arguments"])["text"].split())
                for field, sites in stable(target, actual).items():
                    by_rule[rule][field] += len(sites)
    return by_rule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    if (args.profile or args.control) and not args.folder:
        parser.error("--folder required for served runs and comparisons")
    os.umask(0o077)
    cases = archive(args.telemetry)
    if args.profile:
        collect(cases, args.profile, args.folder)
    rows = assess(cases, args.folder)
    print("all", summarize(rows))
    for field, groups in (("level", LEVELS), ("rule", RULES)):
        for group in groups:
            print(group, summarize({k: v for k, v in rows.items() if v[field] == group}))
    if args.control:
        baseline, trial = [fidelity.read(folder / "config.json")
                           for folder in (args.control, args.folder)]
        for field in ("image", "prompt_replay_tokens", "max_model_len", "commit"):
            require(baseline[field] == trial[field], f"lane replay changed {field}")
        control = assess(cases, args.control)
        print("paired", compare(control, rows))
        print("other 41", outside_screen(control), outside_screen(rows))
        if all("error" not in v for group in (control, rows) for v in group.values()):
            delta = [v["edits"] - rows[k]["edits"] for k, v in control.items()]
            print("fewer, more, equal edits", sum(d > 0 for d in delta),
                  sum(d < 0 for d in delta), delta.count(0))
            print("shared errors by rule", persistent(cases, [args.control, args.folder]))
    return int(any(not row["correct"] for row in rows.values()))


if __name__ == "__main__":
    sys.exit(main())
