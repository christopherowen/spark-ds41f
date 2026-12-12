"""Fixed-position comparisons on the 1017 checkpoint. Private inputs stay off Git."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
MODEL = "deepseek-v4.1-flash"
# Zero-based target position and SHA-256 of compact JSON IDs through that token.
# Only the inputs come from RSI. Its reference scores used an earlier model.
SITES = {
    "code-20480-0": (1340, "82eeae932258ee4afce47f9c030be17baa3aacdd34e6a7905274d1847342f1c0"),
    "math-8192-0": (6222, "7b9ea88cc85f4b35dc78ffe87efd1c007ae8d12905523c012db37574ddf181e6"),
    "code-8192-1": (7197, "bdca1776404fb19df7e7c6c5c47703e9760ae0f215d8a358425464e770252b97"),
    "loan-11": (144, "9fe6e26386c46d9569302be6af095096cbdb811e95120d335c130e86eabcf02c"),
    "loan-51": (184, "769a47b495275d55bc8e7de2066df506adb08e263fac25e4f3917ac087b9904a"),
    "loan-15977": (16110, "ba1e3b15c4e09103b22a00d9f4d000398a079a25f1060a5af7694603afaf6c42"),
}


class InvalidProbe(ValueError):
    """A validation failure whose message contains no private data."""


def require(ok, message):
    if not ok:
        raise InvalidProbe(message)


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    # This file may contain private token IDs. Never replace a recorded run.
    with open(path, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def validate(cases):
    require(set(cases) == set(SITES), "missing or unexpected probe")
    for name, (position, sha) in SITES.items():
        ids = cases[name]
        require(len(ids) == position + 1 and digest(ids) == sha, f"{name}: token history changed")
    return cases


def prepare(rsi, loan):
    seqs = read(rsi)["sequences"]
    source = {s["id"]: s["token_ids"] for s in seqs}
    require(len(source) == len(seqs), "duplicate RSI sequence")
    data = read(loan)
    require(data["model"] == MODEL and len(data["choices"]) == 1, "wrong loan response")
    ids = data["prompt_token_ids"] + data["choices"][0]["token_ids"]
    return validate({name: (ids if name.startswith("loan-") else source[name])[:pos + 1]
                     for name, (pos, _) in SITES.items()})


def score(row, label):
    for key in ("target_lp", "top_lp", "second_lp"):
        lp = row[key]
        require(type(lp) in (float, int) and math.isfinite(lp) and lp <= 0,
                f"{label}: invalid {key}")
    require(type(row["top_id"]) is int and 0 <= row["top_id"] < 129280,
            f"{label}: invalid top token")
    require(row["top_lp"] >= max(row["second_lp"], row["target_lp"]),
            f"{label}: inconsistent log probabilities")
    return row


def completion_score(name, ids, result):
    require(result["model"] == MODEL and len(result["choices"]) == 1, f"{name}: wrong response")
    c = result["choices"][0]
    require(c["prompt_token_ids"] == ids and result["usage"]["prompt_tokens"] == len(ids),
            f"{name}: server changed input tokens")
    rows = c["prompt_logprobs"]
    require(len(rows) == len(ids) and rows[0] is None, f"{name}: misaligned prompt scores")
    # Row i is the probability of token i given tokens [:i]. Never use the sampled bonus.
    last = rows[-1]
    require(str(ids[-1]) in last and len(last) >= 2, f"{name}: expected target and top two")
    # A two-entry row can contain only the winner and a low-ranked target.
    # Require explicit ranks instead of interpreting that as a top-two margin.
    ranked = {entry["rank"]: (int(token), entry["logprob"]) for token, entry in last.items()}
    require(len(ranked) == len(last) and 1 in ranked and 2 in ranked,
            f"{name}: prompt scores missing distinct ranks 1 and 2")
    return score(dict(target_lp=last[str(ids[-1])]["logprob"], top_id=ranked[1][0],
                      top_lp=ranked[1][1], second_lp=ranked[2][1]), name)


def capture(cases, source, evaluate):
    validate(cases)
    rows = {}
    for name, (position, sha) in SITES.items():
        ids = cases[name]
        row = score(evaluate(name, ids), name)
        require(row["target_lp"] == row["top_lp"] if row["top_id"] == ids[-1]
                else row["target_lp"] <= row["second_lp"], f"{name}: target/top mismatch")
        rows[name] = dict(position=position, digest=sha, **row)
    return dict(revision=REVISION, source=source, rows=rows)


def served(cases, profile):
    # Live measurements are explicit and use the same Sonar pin as the original replay.
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "experiments/2026-12-12-c82-r14")]
    from spark_ds41f.config import cluster_recipe, read_cluster
    import study
    cfg = read_cluster(str(profile))
    snapshot = cluster_recipe.model_snapshot(cfg)
    require(Path(snapshot).name == REVISION, "serving checkpoint differs from 1017")
    subprocess.run(["bin/spark", "--cluster-config", str(profile), "doctor", "--live"],
                   check=True, stdout=sys.stderr)
    sonar = study.client()

    def evaluate(name, ids):
        body = dict(model=MODEL, prompt=ids, add_special_tokens=False, return_token_ids=True,
                    prompt_logprobs=2, max_tokens=1, temperature=0, seed=0)
        return completion_score(name, ids, sonar._post(study.URL + "/v1/completions", body, 900))

    record = capture(cases, "served", evaluate)
    record["image"] = cfg["container"]["image"]
    # Several diagnostic overlays use one image. Preserve the resolved recipe
    # identity without including any site settings in the report.
    record["profile_sha256"] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    record["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    return record


def compare(reference, candidate):
    for record, source in ((reference, "deepseek"), (candidate, "served")):
        require(record["revision"] == REVISION and record["source"] == source,
                f"expected {source} scores for 1017")
        require(set(record["rows"]) == set(SITES), f"{source}: incomplete or unexpected probes")
    summary = {}
    for name, (pos, sha) in SITES.items():
        a, b = [score(record["rows"][name], name) for record in (reference, candidate)]
        for row in (a, b):
            require((row["position"], row["digest"]) == (pos, sha), f"{name}: mismatched position or input")
        summary[name] = dict(position=pos, top_changed=a["top_id"] != b["top_id"],
                             target_logprob_delta=b["target_lp"] - a["target_lp"],
                             reference_gap=a["top_lp"] - a["second_lp"],
                             candidate_gap=b["top_lp"] - b["second_lp"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for command, fields in (("prepare", ("rsi", "loan", "output")),
                            ("served", ("cases", "profile", "output")),
                            ("compare", ("reference", "candidate"))):
        command_parser = sub.add_parser(command)
        for field in fields:
            command_parser.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        result = compare(read(args.reference), read(args.candidate))
        print(json.dumps(result, allow_nan=False, indent=2))
        return int(any(row["top_changed"] for row in result.values()))
    require(not args.output.exists(), "choose a new output file")
    data = (prepare(args.rsi, args.loan) if args.action == "prepare"
            else served(validate(read(args.cases)), args.profile))
    save(args.output, data)
    print(f"{args.action}: {len(SITES)} probes, revision {REVISION[:8]}")
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, IndexError, OSError, subprocess.CalledProcessError) as exc:
        # Keep payloads and private tokens out of diagnostics.
        why = str(exc) if isinstance(exc, InvalidProbe) else type(exc).__name__
        print(f"fidelity check failed: {why}", file=sys.stderr)
        sys.exit(2)
