"""Replay a saved synthetic Flash sample on the local deployment. Never calls DeepSeek."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
from hosted import Invalid, LOCAL, REMOTE, body, digest, require
from rsi_cases import BANDS, CHAT_PREFIX, CHAT_SUFFIX, OUTPUT, SCHEMA, tokenizer_bytes
from rsi_reference import PLAN_DIGEST, dump, plan, read, sha

# Historical RSI band thresholds shown for orientation. These synthetic
# sequences use API suffixes and a different checkpoint from the Apple task.
BARS = {512: .121, 2048: .103, 8192: .120, 20480: .090}


def byte_ids(vocab):
    """Invert ByteLevel BPE one token at a time. Never re-tokenize the answer."""
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    rest = [i for i in range(256) if i not in visible]
    decode = {chr(i): i for i in visible}
    decode.update({chr(256 + j): i for j, i in enumerate(rest)})
    return {bytes(decode[c] for c in word): token for word, token in vocab.items()
            if token >= 3 and all(c in decode for c in word)}


def targets(row, table):
    ids, values = [], []
    for i, (hex_bytes, value) in enumerate(row["tokens"]):
        t = table.get(bytes.fromhex(hex_bytes))
        require(t is not None, f"{row['name']} at {i}: token bytes absent from pinned vocabulary")
        require(math.isfinite(value) and -9999 < value <= 0, f"{row['name']} at {i}: invalid reference")
        ids.append(t)
        values.append(value)
    require(0 < len(ids) <= OUTPUT and any(x < 0 for x in values),
            f"{row['name']}: no usable temperature-one scores")
    return ids, values


def bundle(folder, table):
    layout, items, _ = plan(Path(__file__).with_name("rsi_layout.json"))
    manifest = read(folder / "manifest.json")
    require(manifest["schema"] == SCHEMA and manifest["plan"] == PLAN_DIGEST
            and manifest["model"] == REMOTE and manifest["temperature"] == 1
            and manifest["thinking"] is False
            and set(manifest["files"]) == set(layout["cases"]), "incomplete or incompatible reference")
    result = {}
    for key, band, prompt in items:
        path = folder / (key + ".json")
        require(sha(path) == manifest["files"][key], f"{key}: reference checksum changed")
        row = read(path)
        require(row["name"] == key and row["model"] == REMOTE and row["temperature"] == 1
                and row["prompt_tokens"] == band - OUTPUT and row["prompt_sha256"] == digest(prompt),
                f"{key}: prompt or model mismatch")
        ids, scores = targets(row, table)
        result[key] = (band, prompt, layout["cases"][key]["ids_sha256"], ids, scores)
    return result


def query(key, text, n, expected, target_ids, chat):
    data = body(text, LOCAL)
    data.update(return_token_ids=True, max_tokens=1)
    del data["logprobs"], data["top_logprobs"]
    reply = chat(data)
    ids = reply["prompt_token_ids"]
    require(reply["model"] == LOCAL and len(ids) == reply["usage"]["prompt_tokens"] == n
            and ids[:2] == CHAT_PREFIX and ids[-2:] == CHAT_SUFFIX
            and digest(",".join(map(str, ids))) == expected,
            f"{key}: different local chat template, tokenizer or input count")
    return ids + target_ids


def score(key, ids, n, post):
    response = post(dict(model=LOCAL, prompt=ids, add_special_tokens=False,
                         return_token_ids=True, temperature=0, seed=0, max_tokens=1,
                         prompt_logprobs=2))
    choice = response["choices"][0]
    require(response["model"] == LOCAL and len(response["choices"]) == 1
            and choice["prompt_token_ids"] == ids and response["usage"]["prompt_tokens"] == len(ids)
            and choice["finish_reason"] in ("stop", "length"), f"{key}: incomplete response")
    # Row i is the probability of token i given exactly the input through i-1.
    # This includes the first generated token, and excludes the extra bonus.
    return [fidelity.completion_score(key, ids, response, position=i) for i in range(n, len(ids))]


def k3(reference, candidate):
    delta = reference - candidate
    require(math.isfinite(delta) and delta < 710, "non-finite or overflowing log-ratio")
    return math.expm1(delta) - delta


def predict(key, prefix, requested, post):
    position = len(prefix)
    rep = post(dict(model=LOCAL, prompt=prefix, add_special_tokens=False,
                    return_token_ids=True, return_tokens_as_token_ids=True, seed=0, temperature=0,
                    logprobs=4, logprob_token_ids=requested, max_tokens=1))
    choice = rep["choices"][0]
    require(rep["model"] == LOCAL and len(rep["choices"]) == 1
            and choice["prompt_token_ids"] == prefix
            and rep["usage"]["prompt_tokens"] == position and len(choice["token_ids"]) == 1,
            f"{key} at {position}: wrong continuation or history")
    winner = choice["token_ids"][0]
    top = choice["logprobs"]["top_logprobs"][0]
    require(all(f"token_id:{t}" in top for t in (*requested, winner)),
            f"{key} at {position}: missing target or winner score")
    scores = {t: top[f"token_id:{t}"] for t in (*requested, winner)}
    require(all(math.isfinite(x) and -9999 < x <= 0 for x in scores.values())
            and max(scores.values()) == scores[winner], f"{key} at {position}: invalid scores")
    cached = (rep["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    return winner, scores, cached


def direct(key, row, ids, post):
    """Rescore the worst position using generation with no target or suffix supplied."""
    position = row["worst_position"]
    target = ids[position]
    winner, scores, _ = predict(key, ids[:position], [target], post)
    start = row["band"] - OUTPUT
    teacher = row["actual"][position - start]
    result = dict(position=position, winner_changed=winner != teacher["top_id"],
                  target_delta=scores[target] - teacher["target_lp"],
                  winner_delta=scores[winner] - teacher["top_lp"])
    require(all(math.isfinite(x) for x in result.values()), f"{key}: nonfinite continuation")
    return result


def verify(folder, tokenizer, profile, recorded, output):
    batch = bundle(folder, byte_ids(json.loads(tokenizer_bytes(tokenizer))["model"]["vocab"]))
    cfg = fidelity.configuration(profile)
    prior = read(recorded / "summary.json")
    require(not output.exists() and prior["reference"] == sha(folder / "manifest.json")
            and prior["profile_sha256"] == cfg["profile_sha256"],
            "need a fresh result path and matching reference and deployment")
    post = fidelity.live_post(profile)
    import study
    sonar = study.client()

    def chat(data):
        return sonar._post(study.URL + "/v1/chat/completions", data, 180)

    checked = {}
    for key, (band, prompt, expected, target_ids, reference) in batch.items():
        row = read(recorded / (key + ".json"))
        require(row["ids"] == target_ids and row["reference"] == reference
                and row["input_sha256"] == expected and row["band"] == band
                and band - OUTPUT <= row["worst_position"] < band - OUTPUT + len(target_ids),
                f"{key}: different recorded history")
        ids = query(key, prompt, band - OUTPUT, expected, target_ids, chat)
        checked[key] = direct(key, row, ids, post)
        print(key, checked[key], flush=True)
    dump(output, checked)
    return int(any(r["winner_changed"] or r["target_delta"] or r["winner_delta"]
                   for r in checked.values()))


def summary(records):
    bands = {}
    for width in BANDS:
        rows = [r for r in records.values() if r["band"] == width]
        require(len(rows) == 8, f"{width}: need all eight sequences")
        median = statistics.median(r["mean_k3"] for r in rows)
        bands[str(width)] = dict(sequences=len(rows), tokens=sum(len(r["ids"]) for r in rows),
                                 median_k3=median, historical_bar=BARS[width],
                                 within_bar=median <= BARS[width],
                                 worst=max(r["mean_k3"] for r in rows))
    return bands


def run(folder, tokenizer, profile, output):
    require(not output.exists(), f"{output}: choose a fresh private output directory")
    raw = json.loads(tokenizer_bytes(tokenizer))
    require(raw["decoder"]["type"] == "ByteLevel", "wrong byte decoder")
    batch = bundle(folder, byte_ids(raw["model"]["vocab"]))
    cfg = fidelity.configuration(profile)
    post = fidelity.live_post(profile)
    import study
    sonar = study.client()

    def chat(data):
        return sonar._post(study.URL + "/v1/chat/completions", data, 180)

    output.mkdir(mode=0o700)
    records = {}
    for key, (band, prompt, expected, target_ids, reference) in batch.items():
        n = band - OUTPUT
        ids = query(key, prompt, n, expected, target_ids, chat)
        actual = score(key, ids, n, post)
        values = [k3(r, a["target_lp"]) for r, a in zip(reference, actual, strict=True)]
        stats = dict(band=band, ids=target_ids, reference=reference, actual=actual,
                     input_sha256=expected, mean_k3=statistics.mean(values),
                     worst_position=n + values.index(max(values)), worst_k3=max(values))
        dump(output / (key + ".json"), stats)
        records[key] = stats
        print(key, len(actual), "mean k3", stats["mean_k3"], flush=True)
    bands = summary(records)
    dump(output / "summary.json", dict(**cfg, reference=sha(folder / "manifest.json"),
                                       revision=fidelity.REVISION, bands=bands))
    print(json.dumps(bands, sort_keys=True))
    return int(any(not row["within_bar"] for row in bands.values()))


def compare(first, second):
    a, b = [read(d / "summary.json") for d in (first, second)]
    require(not first.samefile(second) and a["reference"] == b["reference"]
            and a["revision"] == b["revision"] == fidelity.REVISION, "expected separate runs on the same reference")
    _, items, _ = plan(Path(__file__).with_name("rsi_layout.json"))
    differences = {}
    total = 0
    for key, band, _ in items:
        x, y = [read(d / (key + ".json")) for d in (first, second)]
        require(x["band"] == y["band"] == band and all(
            x[k] == y[k] for k in ("input_sha256", "ids", "reference")
        ) and len(x["actual"]) == len(y["actual"]) == len(x["ids"]) > 0, f"{key}: unmatched history")
        total += len(x["ids"])
        changed = [i for i, pair in enumerate(zip(x["actual"], y["actual"])) if pair[0] != pair[1]]
        if changed:
            differences[key] = dict(count=len(changed), first=band - OUTPUT + changed[0])
    print(json.dumps(dict(tokens=total, changed=differences)))
    return int(bool(differences))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    c = modes.add_parser("compare")
    c.add_argument("first", type=Path)
    c.add_argument("second", type=Path)
    s = modes.add_parser("served")
    for key in ("reference", "tokenizer", "profile", "output"):
        s.add_argument(key, type=Path)
    v = modes.add_parser("verify")
    for key in ("reference", "tokenizer", "profile", "recorded", "output"):
        v.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        return verify(args.reference, args.tokenizer, args.profile, args.recorded, args.output)
    if args.action == "compare":
        return compare(args.first, args.second)
    return run(args.reference, args.tokenizer, args.profile, args.output)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        why = str(exc) if isinstance(exc, (Invalid, fidelity.InvalidProbe)) else type(exc).__name__
        print(f"fidelity run stopped: {why}", file=sys.stderr)
        sys.exit(2)
