"""Cross-check greedy register generation, teacher forcing and a direct score at each miss.

Use the unchanged local chat requests. No provider samples, prompts from
files, network other than the pinned local measurement client, or retries.
"""
import argparse
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answer_key as key
import fidelity
from hosted import Invalid, LOCAL, digest, require
from rsi_cases import OUTPUT
from rsi_long import grade, suffix
from rsi_reference import dump, plan, read, sha
from rsi_score import predict


def mistakes(name, stored, ids, missed):
    """For each incorrect record, find its first wrong token, including wrong IDs."""
    failures = {}
    for i, row in enumerate(stored["rows"]):
        start = 5 * i
        for off in range(start, start + 5):
            if ids[off] != stored["suffix"][off]:
                failures[i] = off
                break
    require(list(failures) == missed,
            f"{name}: line and token differences disagree, check answer format and token boundaries")
    return failures


def probe(name, text, count, packet, prior, chat, post):
    prompt, want = packet["prompt"], packet["suffix"]
    n = len(prompt)
    reply = chat(dict(model=LOCAL, messages=[dict(role="user", content=text)], temperature=0,
                      seed=0, max_tokens=OUTPUT, return_token_ids=True,
                      chat_template_kwargs={"enable_thinking": False}, logprobs=True, top_logprobs=2))
    choice = reply["choices"][0]
    ids = choice["token_ids"]
    rows = choice["logprobs"]["content"]
    answer = choice["message"]["content"]
    require(reply["model"] == LOCAL and len(reply["choices"]) == 1
            and choice["finish_reason"] == "length" and reply["prompt_token_ids"] == prompt
            and reply["usage"]["prompt_tokens"] == n
            and reply["usage"]["completion_tokens"] == len(rows) == len(ids) == OUTPUT,
            f"{name}: incomplete chat history or wrong model")
    greedy = grade(count, answer)
    require(digest(answer) == prior["answer_sha256"] and greedy == prior["greedy"],
            f"{name}: generated answer differs from recorded chat, inspect before drawing conclusions")
    scores = [r["logprob"] for r in rows]
    for i, row in enumerate(rows):
        require(math.isfinite(scores[i]) and -9999 < scores[i] <= 0
                and scores[i] == max(t["logprob"] for t in row["top_logprobs"]),
                f"{name} at {n + i}: greedy output below best score")
    failed = mistakes(name, packet, ids, greedy["missed"])
    del reply
    print(name, "same answer", len(failed), "misses", flush=True)
    # First direct generation. Each call ends before the error and has
    # precisely the earlier generated tokens, including any earlier mistakes.
    direct = []
    for index, off in failed.items():
        prefix = prompt + ids[:off]
        actual, expected = ids[off], want[off]
        winner, lp, cached = predict(f"{name} row {index}", prefix, [actual, expected], post)
        direct.append(dict(index=index, position=len(prefix), history=fidelity.digest(prefix),
                           same_winner=winner == actual, correct=winner == expected, cached=cached,
                           score_delta=lp[actual] - scores[off], target_gap=lp[expected] - lp[winner]))
    # Teacher force the actual answer, including all 128 generated tokens.
    other = suffix(name, prompt + ids, n, post)
    delta = [y - x for x, y in zip(scores, other, strict=True)]
    print(name, "changes", sum(not x["same_winner"] for x in direct),
          "direct max delta", max((abs(x["score_delta"]) for x in direct), default=0),
          "teacher max delta", max(map(abs, delta)), flush=True)
    return dict(answer_sha256=digest(answer), generated=fidelity.digest(ids),
                greedy=greedy, scores=scores, teacher_delta=delta, direct=direct)


def served(folder, profile, recorded, out):
    require(sha(folder / "manifest.json") == key.PACKET, "unexpected answer packet")
    manifest = read(folder / "manifest.json")
    cfg = fidelity.configuration(profile)
    prior = read(recorded / "summary.json")
    require(cfg["profile_sha256"] == prior["profile_sha256"] and not out.exists(),
            "need the same profile and a fresh result directory")
    layout, items, _ = plan(Path(__file__).with_name("rsi_register_layout.json"))
    post = fidelity.live_post(profile)
    import study
    sonar = study.client()

    def chat(data):
        return sonar._post(study.URL + "/v1/chat/completions", data, 900)

    out.mkdir(mode=0o700)
    summary = {}
    for name, size, text in items:
        if size > cfg["max_model_len"]:
            continue
        path = folder / f"{name}.json"
        require(sha(path) == manifest["files"][name], f"{name}: changed answer packet")
        old = read(recorded / path.name)
        require(old["input_sha256"] == layout["cases"][name]["ids_sha256"],
                f"{name}: different chat input")
        result = probe(name, text, layout["cases"][name]["count"], read(path), old, chat, post)
        dump(out / path.name, result)
        direct = result["direct"]
        summary[name] = dict(misses=len(direct), changed=sum(not row["same_winner"] for row in direct),
                             direct_drift=sum(row["score_delta"] != 0 for row in direct),
                             teacher_drift=sum(x != 0 for x in result["teacher_delta"]))
    require(set(summary) == set(prior["bands"]), "incomplete sweep")
    dump(out / "summary.json", dict(**cfg, samples=key.PACKET, bands=summary))
    return int(any(any(row.values()) for row in summary.values()))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "profile", "recorded", "out"):
        parser.add_argument(name, type=Path)
    try:
        sys.exit(served(**vars(parser.parse_args())))
    except Exception as exc:
        reason = str(exc) if isinstance(exc, (Invalid, fidelity.InvalidProbe, OSError)) else type(exc).__name__
        print(f"register replay stopped: {reason}", file=sys.stderr)
        sys.exit(2)
