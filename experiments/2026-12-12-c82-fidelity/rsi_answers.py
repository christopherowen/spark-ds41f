"""Audit generated temperature-zero register answers, without a probability request."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
from hosted import Invalid, LOCAL, digest, require
from rsi_cases import OUTPUT, tokenizer_bytes
import rsi_greedy as greedy
from rsi_long import grade
from rsi_reference import REGISTER_DIGEST, dump, read, sha
from rsi_register import entry, lookup
from rsi_score import byte_ids

PARAMS = dict(model=LOCAL, temperature=0, seed=0, max_tokens=OUTPUT,
              return_token_ids=True, chat_template_kwargs={"enable_thinking": False})


def extract(item, reply):
    choice, = reply["choices"]
    message, usage, prompt_ids = choice["message"], reply["usage"], reply["prompt_token_ids"]
    answer, ids = message["content"], choice["token_ids"]
    require(reply["model"] == LOCAL and choice["finish_reason"] in ("stop", "length")
            and isinstance(answer, str) and not message.get("tool_calls") and not message.get("reasoning_content")
            and len(prompt_ids) == usage["prompt_tokens"] == item["prompt_tokens"]
            and digest(",".join(map(str, prompt_ids))) == item["ids_sha256"],
            "unexpected model, prompt or completion type")
    require(0 < len(ids) == usage["completion_tokens"] <= OUTPUT, "incomplete local output token IDs")
    return dict(answer=answer, token_ids=ids, finish=choice["finish_reason"],
                prompt_sha256=item["sha256"], input_sha256=item["ids_sha256"],
                answer_sha256=digest(answer), grade=grade(item["count"], answer))


def capture(profile, out):
    layout, items, _ = greedy.register()
    cfg = fidelity.configuration(profile)
    require(max(b for _, b, _ in items) <= cfg["max_model_len"], "need the full 1M context profile")
    fidelity.live_post(profile)
    import study
    sonar = study.client()
    out.mkdir(mode=0o700)
    files = {}
    for key, _, prompt in items:
        reply = sonar._post(study.URL + "/v1/chat/completions",
                            dict(**PARAMS, messages=[dict(role="user", content=prompt)]), 900)
        row = extract(layout["cases"][key], reply)
        path = out / (key + ".json")
        dump(path, row)
        files[key] = sha(path)
        print(key, len(row["token_ids"]), "generated tokens,", row["grade"]["correct"], "correct", flush=True)
    dump(out / "manifest.json", dict(**cfg, files=files, settings=PARAMS, plan=REGISTER_DIGEST,
                                     revision=fidelity.REVISION))


def verify(row, item, table):
    ids, text = row["token_ids"], row["answer"]
    require(row["input_sha256"] == item["ids_sha256"] and row["prompt_sha256"] == item["sha256"]
            and row["answer_sha256"] == digest(text) and row["grade"] == grade(item["count"], text),
            "local history, answer or grade changed")
    require(0 < len(ids) <= OUTPUT and all(type(t) is int and t in table for t in ids)
            and b"".join(table[t] for t in ids) == text.encode(), "token IDs do not decode to local answer")


def rows(count, answers):
    expected = [entry(i) for i in lookup(count)[:25]]
    lines = [text.splitlines() for text in answers]
    for i, wanted in enumerate(expected):
        yield dict(expected=wanted, actual=[a[i] if i < len(a) else None for a in lines])


def report(out, tokenizer, hosted, local):
    greedy.report(hosted, local)  # Verify both hosted files and both original local runs.
    layout, items, _ = greedy.register()
    info = read(out / "manifest.json")
    require(info["plan"] == REGISTER_DIGEST and info["settings"] == PARAMS
            and set(info["files"]) == set(layout["cases"]), "changed capture settings or missing length")
    inverse = byte_ids(json.loads(tokenizer_bytes(tokenizer))["model"]["vocab"])
    table = {token: data for data, token in inverse.items()}
    for path in (local / "long", local / "long-repeat"):
        old = read(path / "summary.json")
        for field in ("revision", "image", "profile_sha256", "prompt_replay_tokens", "max_model_len"):
            require(info[field] == old[field], f"{path.name}: changed {field}")
    changed = []
    total = [0, 0, 0]
    for key, _, _ in items:
        path = out / (key + ".json")
        require(sha(path) == info["files"][key], f"{key}: local evidence changed")
        row, item = read(path), layout["cases"][key]
        verify(row, item, table)
        for folder in ("long", "long-repeat"):
            previous = read(local / folder / path.name)
            if (previous["answer_sha256"], previous["greedy"]) != (row["answer_sha256"], row["grade"]):
                changed.append((key, folder))
        answers = [row["answer"]] + [read(hosted / run / path.name)["answer"] for run in greedy.PASSES]
        records = list(rows(item["count"], answers))
        for record in records:
            for i, line in enumerate(record["actual"]):
                total[i] += line == record["expected"]
        print(key, "expected / local / hosted first / hosted repeat")
        for record in records:
            if any(line != record["expected"] for line in record["actual"]):
                print(record["expected"], *record["actual"])
    print("correct of 150", total, "local mismatches vs original captures", changed)
    return int(bool(changed) or min(total) != 150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for mode, fields in (("capture", ("profile", "out")),
                         ("report", ("out", "tokenizer", "hosted", "local"))):
        command = modes.add_parser(mode)
        for field in fields:
            command.add_argument(field, type=Path)
    args = vars(parser.parse_args())
    return {"capture": capture, "report": report}[args.pop("action")](**args)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main())
    except (Invalid, fidelity.InvalidProbe, OSError, TypeError, KeyError, ValueError) as exc:
        print(f"register answers stopped: {exc}", file=sys.stderr)
        sys.exit(2)
