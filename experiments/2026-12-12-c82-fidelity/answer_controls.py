"""Local-only controls for the arithmetic, transformation and register investigations."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answer_key as key
import fidelity
import hosted
from hosted import Invalid, require
import replay
from rsi_cases import tokenizer_bytes
from rsi_score import predict


def arithmetic(profile, out):
    fidelity.configuration(profile)
    post = fidelity.live_post(profile)
    import study
    sonar = study.client()
    records = {}
    for name, text in hosted.CASES:
        if name not in ("plain", "reference38", "reference39", "reference40"):
            continue
        data = hosted.body(text, hosted.LOCAL)
        data.update(seed=0, return_token_ids=True)
        reply = sonar._post(study.URL + "/v1/chat/completions", data, 90)
        record = hosted.record(name, text, hosted.LOCAL, reply)
        ids = reply["prompt_token_ids"]
        actual = reply["choices"][0]["token_ids"][0]
        winner, lp, _ = predict(name, ids, [actual], post)
        require(winner == actual, f"{name}: first token changed on replay")
        records[name] = dict(prompt=ids, answer=record["answer_sha256"], correct=record["correct"],
                             winner=actual, lp=lp[actual])
        print(name, len(ids), record["correct"], fidelity.digest(ids), lp[actual], flush=True)
    fidelity.save(out, records)
    return int(any(not row["correct"] for row in records.values()))


def first_error(name, ids, got, expected):
    pos = next((i for i, (x, y) in enumerate(zip(got, expected)) if x != y), None)
    matches = [i for i in range(len(ids)) if ids[i:i + len(got)] == got]
    require(pos is not None and len(matches) == 1,
            f"{name}: cannot identify a unique differing token inside the submitted text")
    return dict(offset=matches[0] + pos, expected=expected[pos], actual=got[pos])


def prepare(tokenizer, telemetry, captured, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(tokenizer_bytes(tokenizer).decode())

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    raw = telemetry.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == replay.RIPAL, "unexpected RIPAL source")
    events = json.loads(raw)["runs"]["c=1"]["lanes"][0]["telemetry"]["run"]
    fixtures = {f"ced-{e['task']}": e["fixture"] for e in events if e["type"] == "task_start"}
    targets = {}
    for name in replay.PROMPTS:
        if name == "loan":
            continue
        choice = replay.capture(captured, name)
        fixture = fixtures[name]
        result = replay.outcome(choice, fixture)
        require("error" not in result, f"{name}: malformed submission, inspect the tool result separately")
        if result["correct"]:
            continue
        submitted = json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"])["text"]
        expected, _ = replay.transformation_targets(fixture)
        row = first_error(name, choice["token_ids"], encode(submitted), encode(expected))
        row["lp"] = choice["logprobs"]["content"][row["offset"]]["logprob"]
        targets[name] = row
        print(name, "first differing token", row["offset"])
    fidelity.save(out, targets)
    return 0


def rescore(targets, captured, profile, out):
    cfg = fidelity.configuration(profile)
    post = fidelity.live_post(profile)
    items = {}
    for name, row in fidelity.read(targets).items():
        choice = replay.capture(captured, name)
        ids = fidelity.read(captured / (name + ".json"))["prompt_token_ids"]
        offset = row["offset"]
        require(0 <= offset < len(choice["token_ids"])
                and row["expected"] != row["actual"] == choice["token_ids"][offset]
                and row["lp"] == choice["logprobs"]["content"][offset]["logprob"],
                f"{name} at {offset}: wrong generation or token alignment")
        prefix = ids + choice["token_ids"][:offset]
        winner, lp, hit = predict(name, prefix, [row["actual"], row["expected"]], post)
        entry = dict(position=len(prefix), digest=fidelity.digest(prefix), same_winner=winner == row["actual"],
                     correct=winner == row["expected"], winner_delta=lp[row["actual"]] - row["lp"],
                     target_gap=lp[row["expected"]] - lp[winner], cached=hit)
        print(name, entry["position"], entry["same_winner"], entry["winner_delta"], entry["target_gap"])
        items[name] = entry
    require(items, "no failed tool positions to rescore")
    fidelity.save(out, dict(**cfg, items=items))
    return int(any(not item["correct"] for item in items.values()))


def histories(packet, sampled, measured, profile, out):
    """Use the archived suffix as input only. Repair one preceding assignment per step."""
    require(key.sha(packet / "manifest.json") == key.PACKET, "wrong answer packet")
    manifest = fidelity.read(packet / "manifest.json")
    letters = manifest["letters"]
    cfg = fidelity.configuration(profile)
    post = fidelity.live_post(profile)
    cases = {}
    for size, index in (key.FOCUS, (1048576, 2)):
        if size > cfg["max_model_len"]:
            continue
        filename = f"{size}.json"
        require(key.sha(packet / filename) == manifest["files"][str(size)], f"{size}: wrong input")
        data = fidelity.read(packet / filename)
        truth = data["suffix"][:index * 5 + 3]
        sample = fidelity.read(sampled / "long" / filename)["ids"][:len(truth)]
        diff = [i for i, (a, b) in enumerate(zip(truth, sample, strict=True)) if a != b]
        require(diff and all(i % 5 == 3 and sample[i] in letters.values() for i in diff),
                f"{size}: expected aligned assignment differences")
        prompt = data["prompt"]
        row = data["rows"][index]
        observed = {}

        def score(label, ids):
            r = key.measure(f"{size}-{label}", ids, row, letters, post)
            print(size, label, r["position"], r["correct"], math.exp(r["target_lp"]), r["margin"], flush=True)
            observed[label] = r
            return r

        original = score("original", prompt + sample)
        prior = fidelity.read(sampled / "long-direct.json")[str(size)]
        require(original["letters"] == prior["letters"], f"{size}: original scores changed")
        for i in diff:
            sample[i] = truth[i]
            last = score(f"fix-{i // 5}", prompt + sample)
        correct = fidelity.read(measured / filename)["checks"][index]
        require(key.same_prediction(last, correct), f"{size}: repaired history differs from clean control")
        # A separate sensitivity measurement. Never use this score in the original grade.
        x = len(prompt) - 132
        y = x + 4 * index
        require(prompt[x:x + 2] == data["suffix"][1:3] and prompt[y:y + 2] == truth[-2:],
                f"{size}: unexpected query token layout")
        swapped = prompt.copy()
        swapped[x:x + 2], swapped[y:y + 2] = prompt[y:y + 2], prompt[x:x + 2]
        score("first", swapped + truth[-3:])
        cases[str(size)] = observed
    fidelity.save(out, dict(**cfg, cases=cases))
    return int(any(not case["original"]["correct"] for case in cases.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for action, fields in ((arithmetic, "profile out"), (prepare, "tokenizer telemetry captured out"),
                           (rescore, "targets captured profile out"),
                           (histories, "packet sampled measured profile out")):
        command = modes.add_parser(action.__name__)
        command.set_defaults(action=action)
        for field in fields.split():
            command.add_argument(field, type=Path)
    args = vars(parser.parse_args())
    require(not args["out"].exists(), "choose a fresh result path")
    action = args.pop("action")
    return action(**args)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main())
    except Exception as exc:
        reason = str(exc) if isinstance(exc, (Invalid, fidelity.InvalidProbe, OSError)) else type(exc).__name__
        if isinstance(exc, ModuleNotFoundError):
            reason = f"missing module {exc.name}"
        print(f"answer control {sys.argv[1]} stopped: {reason}", file=sys.stderr)
        sys.exit(2)
