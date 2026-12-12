"""Score saved register continuations and measure lookup accuracy through the final position."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
from hosted import Invalid, LOCAL, REMOTE, digest, require
from rsi_cases import OUTPUT, tokenizer_bytes
from rsi_reference import REGISTER_DIGEST, dump, plan, read, sha
from rsi_register import LENGTHS, SCHEMA, entry, lookup
from rsi_score import byte_ids, k3, predict, query, targets


def grade(count, answer):
    """The first 25 complete lines fit in 128 tokens. No partial-row credit."""
    expected = [entry(i) for i in lookup(count)[:25]]
    lines = answer.splitlines()
    matched = [i < len(lines) and lines[i] == want for i, want in enumerate(expected)]
    return dict(correct=sum(matched), total=len(expected), middle=matched[0],
                early=matched[1], late=matched[2],
                missed=[i for i, ok in enumerate(matched) if not ok])


def suffix(key, ids, n, post):
    # Scoring the final token as the completion keeps a context of exactly
    # max_model_len legal. Earlier rows need only their own target score.
    target = ids[-1]
    result = post(dict(model=LOCAL, prompt=ids[:-1], return_token_ids=True,
                       return_tokens_as_token_ids=True, add_special_tokens=False,
                       temperature=0, seed=0, max_tokens=1, prompt_logprobs=0,
                       logprobs=1, logprob_token_ids=[target]))
    require(result["model"] == LOCAL and len(result["choices"]) == 1
            and result["usage"]["prompt_tokens"] == len(ids) - 1
            and result["usage"]["completion_tokens"] == 1, f"{key}: wrong score lengths")
    choice = result["choices"][0]
    rows = choice["prompt_logprobs"]
    require(choice["prompt_token_ids"] == ids[:-1] and len(rows) == len(ids) - 1
            and rows[0] is None and choice["finish_reason"] in ("stop", "length"),
            f"{key}: prompt or score alignment changed")
    scores = []
    for pos in range(n, len(ids) - 1):
        field = str(ids[pos])
        require(rows[pos] and field in rows[pos], f"{key} at {pos}: missing target score")
        scores.append(rows[pos][field]["logprob"])
    final = choice["logprobs"]["top_logprobs"][0]
    require(f"token_id:{target}" in final, f"{key}: missing final score")
    scores.append(final[f"token_id:{target}"])
    require(len(scores) == len(ids) - n and all(math.isfinite(x) and -9999 < x <= 0 for x in scores),
            f"{key}: invalid or incomplete scores")
    return scores


def load(folder, tokenizer):
    layout, items, _ = plan(Path(__file__).with_name("rsi_register_layout.json"))
    manifest = read(folder / "manifest.json")
    require(manifest["schema"] == SCHEMA and manifest["plan"] == REGISTER_DIGEST
            and manifest["model"] == REMOTE and manifest["temperature"] == 1
            and manifest["thinking"] is False
            and set(manifest["files"]) == set(layout["cases"]), "invalid register manifest")
    table = byte_ids(json.loads(tokenizer_bytes(tokenizer))["model"]["vocab"])
    samples = []
    for key, band, prompt in items:
        path = folder / (key + ".json")
        item = layout["cases"][key]
        require(sha(path) == manifest["files"][key], f"{key}: reference checksum changed")
        row = read(path)
        require(row["name"] == key and row["model"] == REMOTE and row["temperature"] == 1
                and row["prompt_tokens"] == band - OUTPUT and row["prompt_sha256"] == digest(prompt),
                f"{key}: wrong model or input")
        ids, scores = targets(row, table)
        require(len(ids) == OUTPUT, f"{key}: incomplete continuation, cannot score final position")
        answer = b"".join(bytes.fromhex(t) for t, _ in row["tokens"]).decode()
        samples.append((key, band, prompt, item, ids, scores, grade(item["count"], answer)))
    return samples


def served(folder, tokenizer, profile, output):
    batch = load(folder, tokenizer)
    cfg = fidelity.configuration(profile)
    post = fidelity.live_post(profile)
    import study
    sonar = study.client()
    output.mkdir(mode=0o700)
    summary = {}
    for key, band, prompt, item, target, reference, official in batch:
        if band > cfg["max_model_len"]:
            continue
        n = band - OUTPUT
        print(key, "lookup", flush=True)
        reply = sonar._post(study.URL + "/v1/chat/completions", dict(
            model=LOCAL, messages=[dict(role="user", content=prompt)], temperature=0,
            seed=0, max_tokens=OUTPUT, return_token_ids=True,
            chat_template_kwargs={"enable_thinking": False}), 900)
        ids = reply["prompt_token_ids"]
        require(reply["model"] == LOCAL and len(reply["choices"]) == 1
                and reply["choices"][0]["finish_reason"] in ("stop", "length")
                and len(ids) == reply["usage"]["prompt_tokens"] == n
                and digest(",".join(map(str, ids))) == item["ids_sha256"],
                f"{key}: prompt IDs, template, or length changed")
        answer = reply["choices"][0]["message"]["content"]
        candidate = grade(item["count"], answer)
        del reply
        print(key, "scoring", flush=True)
        actual = suffix(key, ids + target, n, post)
        values = [k3(r, a) for r, a in zip(reference, actual, strict=True)]
        stats = dict(tokens=len(values), last_position=band - 1, mean_k3=math.fsum(values) / len(values),
                     worst_position=n + values.index(max(values)), worst_k3=max(values),
                     greedy=candidate, sampled=official)
        dump(output / (key + ".json"), dict(**stats, actual=actual, ids=target, reference=reference,
                                             answer_sha256=digest(answer), input_sha256=item["ids_sha256"]))
        summary[key] = stats
        print(key, "mean k3", stats["mean_k3"], "correct of 25, local greedy and hosted sample",
              candidate["correct"], official["correct"], flush=True)
    require(set(summary) == {str(n) for n in LENGTHS if n <= cfg["max_model_len"]},
            "missing context length")
    dump(output / "summary.json", dict(**cfg, revision=fidelity.REVISION,
                                       reference=sha(folder / "manifest.json"), bands=summary))
    return int(any(row["greedy"]["missed"] for row in summary.values()))


def direct(key, row, ids, sample, count, table, post):
    """Check the worst score using just the preceding tokens. At a known
    letter, request all four alternatives to separate accuracy from drift.
    """
    position = row["worst_position"]
    offset = position - (int(key) - OUTPUT)
    target = ids[position]
    prior = b"".join(bytes.fromhex(t) for t, _ in sample["tokens"][:offset]).split(b"\n")
    index = len(prior) - 1
    letter_ids = {}
    expected = None
    if index < 25:
        want = entry(lookup(count)[index])
        if prior[-1] == want[:-2].encode() and bytes.fromhex(sample["tokens"][offset][0]) in (
                b"=A", b"=B", b"=C", b"=D"):
            letter_ids = {c: table[("=" + c).encode()] for c in "ABCD"}
            expected = want[-1]
    requested = list(letter_ids.values()) or [target]
    winner, scores, cached = predict(key, ids[:position], requested, post)
    return dict(position=position, target_delta=scores[target] - row["actual"][offset],
                cached=cached, winner=winner, expected=expected,
                correct=None if expected is None else winner == letter_ids[expected],
                letters={c: scores[t] for c, t in letter_ids.items()})


def verify(folder, tokenizer, profile, recorded, output):
    batch = load(folder, tokenizer)
    cfg = fidelity.configuration(profile)
    prior = read(recorded / "summary.json")
    require(not output.exists() and prior["reference"] == sha(folder / "manifest.json")
            and prior["profile_sha256"] == cfg["profile_sha256"],
            "need a fresh result path and matching reference and deployment")
    table = byte_ids(json.loads(tokenizer_bytes(tokenizer))["model"]["vocab"])
    post = fidelity.live_post(profile)
    import study
    sonar = study.client()

    def chat(data):
        return sonar._post(study.URL + "/v1/chat/completions", data, 900)

    checked = {}
    for key, band, prompt, item, target, reference, _ in batch:
        if band > cfg["max_model_len"]:
            continue
        row = read(recorded / (key + ".json"))
        require(row["ids"] == target and row["reference"] == reference
                and row["input_sha256"] == item["ids_sha256"]
                and band - OUTPUT <= row["worst_position"] < band,
                f"{key}: different recorded history")
        ids = query(key, prompt, band - OUTPUT, item["ids_sha256"], target, chat)
        sample = read(folder / (key + ".json"))
        checked[key] = direct(key, row, ids, sample, item["count"], table, post)
        print(key, checked[key], flush=True)
    require(checked and set(checked) == set(prior["bands"]), "incomplete register checks")
    dump(output, checked)
    return int(any(r["target_delta"] or r["correct"] is False for r in checked.values()))


def compare(first, second):
    a, b = [read(d / "summary.json") for d in (first, second)]
    require(not first.samefile(second) and a["reference"] == b["reference"]
            and a["revision"] == b["revision"] == fidelity.REVISION
            and set(a["bands"]) == set(b["bands"])
            == {str(n) for n in LENGTHS if n <= a["max_model_len"]}, "expected matching complete runs")
    changed = {}
    for key in a["bands"]:
        x, y = [read(d / (key + ".json")) for d in (first, second)]
        require(all(x[k] == y[k] for k in ("input_sha256", "ids", "reference"))
                and len(x["actual"]) == len(y["actual"]) == OUTPUT, f"{key}: unmatched history")
        diff = [int(key) - OUTPUT + pos for pos, (s, t) in enumerate(zip(x["actual"], y["actual"])) if s != t]
        if diff or x["answer_sha256"] != y["answer_sha256"]:
            changed[key] = dict(positions=diff, answer=x["answer_sha256"] != y["answer_sha256"])
    print(json.dumps(dict(tokens=OUTPUT * len(a["bands"]), changed=changed)))
    return int(bool(changed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for name, fields in (("check", ("reference", "tokenizer")),
                         ("served", ("reference", "tokenizer", "profile", "output")),
                         ("verify", ("reference", "tokenizer", "profile", "recorded", "output")),
                         ("compare", ("first", "second"))):
        command = modes.add_parser(name)
        for field in fields:
            command.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.action == "check":
        print("validated lengths", [x[1] for x in load(args.reference, args.tokenizer)])
        return 0
    if args.action == "verify":
        return verify(args.reference, args.tokenizer, args.profile, args.recorded, args.output)
    if args.action == "compare":
        return compare(args.first, args.second)
    return served(args.reference, args.tokenizer, args.profile, args.output)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        why = str(exc) if isinstance(exc, (Invalid, fidelity.InvalidProbe)) else type(exc).__name__
        print(f"register check stopped: {why}", file=sys.stderr)
        sys.exit(2)
