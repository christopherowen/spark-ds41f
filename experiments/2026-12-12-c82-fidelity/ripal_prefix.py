"""Do persistent errors survive correcting every preceding output word?

Prepare from the stock call and the verified grid. The server sees only a
prefix. No logit processor, response constraint or hosted answer is involved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
from fidelity import require
import replay
import ripal_stable
from rsi_cases import tokenizer_bytes

RUNS = "000c 001a 010a 011a 100a 101a 110a 111a".split()


def span(words, position, encode):
    """Return only the preceding words, and the next complete word including its leading space."""
    require(0 < position < len(words) - 1, "need an interior word")
    prefix = encode(" ".join(words[:position]))
    target = encode(" ".join(words[:position + 1]))
    complete = encode(" ".join(words))
    require(prefix == target[:len(prefix)] and target == complete[:len(target)]
            and len(prefix) < len(target), f"ambiguous token split at word {position}")
    return prefix, target[len(prefix):]


def prepare(tokenizer, telemetry, directory):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(tokenizer_bytes(tokenizer).decode())

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    sites = ripal_stable.report(telemetry, directory, RUNS)
    events = fidelity.read(telemetry)["runs"]["c=1"]["lanes"][0]["telemetry"]["run"]
    fixtures = {f"ced-{e['task']}": e["fixture"] for e in events if e["type"] == "task_start"}
    packets = {}
    for key, record in sites.items():
        if not record["unavoidable"]:
            continue
        path = directory / RUNS[0]
        c = replay.capture(path, key)
        ids = c["token_ids"]
        text = json.loads(c["message"]["tool_calls"][0]["function"]["arguments"])["text"]
        generated = encode(text)
        start, = [j for j in range(len(ids)) if ids[j:j + len(generated)] == generated]
        expected = replay.transformation_targets(fixtures[key])[0].split()
        got = text.split()
        require(len(expected) == len(got) == 256 and text == " ".join(got)
                and sum(a != b for a, b in zip(expected, got)) == replay.distance(expected, got),
                f"{key}: positional control invalid")
        cases = {}
        for i in record["unavoidable"]:
            original, wrong = span(got, i, encode)
            correct, wanted = span(expected, i, encode)
            require(wrong != wanted and generated[:len(original)] == original,
                    f"{key}/{i}: not a mismatch")
            n = max(len(wrong), len(wanted)) + 1
            cases[str(i)] = dict(observed=original, repaired=correct, wanted=wanted,
                                 word=expected[i], cap=n,
                                 continuation=generated[len(original):len(original) + n])
        packets[key] = dict(header=ids[:start], cases=cases)
    require(sum(len(x["cases"]) for x in packets.values()) == 15, "changed persistent-error set")
    return packets


def probe(post, prefix, case):
    reply = post(dict(model=fidelity.MODEL, prompt=prefix, add_special_tokens=False,
                      seed=0, temperature=0, return_token_ids=True, max_tokens=case["cap"]))
    c, = reply["choices"]
    ids = c["token_ids"]
    require(reply["model"] == fidelity.MODEL and c["prompt_token_ids"] == prefix
            and reply["usage"]["prompt_tokens"] == len(prefix)
            and len(ids) == reply["usage"]["completion_tokens"]
            and 0 < len(ids) <= case["cap"], "incorrect history or completion length")
    exact = c["text"].startswith(" " + case["word"] + " ")
    return dict(correct=exact, token_match=ids[:len(case["wanted"])] == case["wanted"],
                repeated=ids == case["continuation"], generated=fidelity.digest(ids),
                prefix=fidelity.digest(prefix), n=len(prefix))


def served(profile, directory, packet, digest):
    raw = packet.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "changed word probe packet")
    cfg = fidelity.configuration(profile)
    post = fidelity.live_post(profile)
    result = {}
    for key, row in json.loads(raw).items():
        prompt = fidelity.read(directory / RUNS[0] / (key + ".json"))["prompt_token_ids"]
        require(fidelity.digest(prompt) == replay.PROMPTS[key], f"{key}: changed input")
        for i, case in row["cases"].items():
            pair = {name: probe(post, prompt + row["header"] + case[name], case)
                    for name in ("observed", "repaired")}
            result[key + "/" + i] = pair
            print(key, i, *(pair[name]["correct"] for name in pair), flush=True)
    require(len(result) == 15, "incomplete run")
    return dict(**cfg, packet=digest, rows=result)


def audit(stock, trial):
    require(stock["packet"] == trial["packet"] and stock["rows"].keys() == trial["rows"].keys()
            and len(stock["rows"]) == 15, "unpaired positions")
    for field in ("image", "prompt_replay_tokens", "max_model_len", "commit"):
        require(stock[field] == trial[field], f"word probe changed {field}")
    for key, ctl in stock["rows"].items():
        for side in ("observed", "repaired"):
            require(ctl[side]["prefix"] == trial["rows"][key][side]["prefix"],
                    f"{key}/{side}: changed input")
    for name, run in (("stock", stock), ("trial", trial)):
        rows = run["rows"]
        print(name, "equal histories", sum(v["observed"]["prefix"] == v["repaired"]["prefix"]
                                           for v in rows.values()))
        for side in ("observed", "repaired"):
            print(name, side, "correct", [k for k, v in rows.items() if v[side]["correct"]],
                  "token matches", sum(v[side]["token_match"] for v in rows.values()),
                  "repeats stock", sum(v[side]["repeated"] for v in rows.values()))
    print("changed stock continuations", [k for k, v in stock["rows"].items()
                                         if not v["observed"]["repeated"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for name, fields in (("prepare", "tokenizer telemetry directory out"),
                         ("served", "profile directory packet out"),
                         ("compare", "stock trial")):
        p = subs.add_parser(name)
        for arg in fields.split():
            p.add_argument(arg, type=Path)
        if name == "served":
            p.add_argument("digest")
    args = parser.parse_args()
    if args.mode == "compare":
        audit(fidelity.read(args.stock), fidelity.read(args.trial))
        return 0
    if args.mode == "prepare":
        fidelity.save(args.out, prepare(args.tokenizer, args.telemetry, args.directory))
        print(hashlib.sha256(args.out.read_bytes()).hexdigest())
        return 0
    data = served(args.profile, args.directory, args.packet, args.digest)
    fidelity.save(args.out, data)
    return int(any(not row["repaired"]["correct"] for row in data["rows"].values()))


if __name__ == "__main__":
    sys.exit(main())
