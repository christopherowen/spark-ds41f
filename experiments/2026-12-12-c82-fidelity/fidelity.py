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
BOUNDARIES = (32768, 65536, 131072, 262144, 524288, 1048576)
# Zero-based target position and SHA-256 of compact JSON IDs through that token.
# Only the inputs come from RSI. Its reference scores used an earlier model.
SITES = {
    "code-20480-0": (1340, "82eeae932258ee4afce47f9c030be17baa3aacdd34e6a7905274d1847342f1c0"),
    "math-8192-0": (6222, "7b9ea88cc85f4b35dc78ffe87efd1c007ae8d12905523c012db37574ddf181e6"),
    "code-8192-1": (7197, "bdca1776404fb19df7e7c6c5c47703e9760ae0f215d8a358425464e770252b97"),
    "loan-11": (144, "9fe6e26386c46d9569302be6af095096cbdb811e95120d335c130e86eabcf02c"),
    "loan-51": (184, "769a47b495275d55bc8e7de2066df506adb08e263fac25e4f3917ac087b9904a"),
    "loan-15977": (16110, "ba1e3b15c4e09103b22a00d9f4d000398a079a25f1060a5af7694603afaf6c42"),
    # Query row p-1 sees p input tokens. Layer 20 compresses 1:1, earlier
    # indexers 2:1. After 2048 complete blocks of eight, pin the newest.
    "code-20480-0@512": (512, "5b681365c7ac8a9811d7a2954a9d5df5311163ba7b87501b29e1345b16b01747"),
    "code-20480-0@513": (513, "518980a0f17068af12337fe49a3f9591abd5960aecfee058d89fedecb6b3f1bb"),
    "code-20480-0@1025": (1025, "fc15327edd686d9357b42701d9850ceea3176754e175e9fe724ad0fd909b923f"),
    "code-20480-0@1026": (1026, "96993ee01ea6ad0e081fe25ade9ec7a6c1951985d579b9e711c35c703333c568"),
    "code-20480-0@16384": (16384, "3cd219a68f2bf21d7ba97738ff66c88c0a411bd32a3f79202033c3aab36c39cd"),
    "code-20480-0@16385": (16385, "22638f209567686bce4a8909b09ef6ff8cfd3a56c6189e3751fcf8ed34b187d7"),
    "code-20480-0@16392": (16392, "366c5e7ade2f91f1db2f55d5f7bb9b6377a17700d7603fcea2db2a322b120caa"),
    "code-20480-0@16393": (16393, "b6cba39a851b367f4048d86422d428b4840dd9cece0173fa3a2e331db01d91ec"),
}


class InvalidProbe(ValueError):
    """A validation failure whose message contains no private data."""


def require(ok, message):
    if not ok:
        raise InvalidProbe(message)


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def lengths(limit):
    """Visible tokens either side of each power of two, reserving one output."""
    require(limit in (262144, 1048576), f"unqualified context limit {limit}")
    return [n + offset for n in BOUNDARIES
            for offset in (-1, 0, 1) if n + offset < limit]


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
    return validate({name: (ids if name.startswith("loan-") else source[name.partition("@")[0]])[:pos + 1]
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


def completion_score(name, ids, result, *, position=None):
    require(result["model"] == MODEL and len(result["choices"]) == 1, f"{name}: wrong response")
    c = result["choices"][0]
    require(c["prompt_token_ids"] == ids and result["usage"]["prompt_tokens"] == len(ids),
            f"{name}: server changed input tokens")
    rows = c["prompt_logprobs"]
    require(len(rows) == len(ids) and rows[0] is None, f"{name}: misaligned prompt scores")
    # Row i is the probability of token i given tokens [:i]. Never use the sampled bonus.
    pos = len(ids) - 1 if position is None else position
    require(0 < pos < len(ids), f"{name}: score position outside prompt")
    row = rows[pos]
    require(isinstance(row, dict) and str(ids[pos]) in row and len(row) >= 2,
            f"{name} position {pos}: expected target and top two")
    # A two-entry row can contain only the winner and a low-ranked target.
    # Require explicit ranks instead of interpreting that as a top-two margin.
    ranked = {entry["rank"]: (int(token), entry["logprob"]) for token, entry in row.items()}
    require(len(ranked) == len(row) and 1 in ranked and 2 in ranked,
            f"{name}: prompt scores missing distinct ranks 1 and 2")
    result = score(dict(target_lp=row[str(ids[pos])]["logprob"], top_id=ranked[1][0],
                        top_lp=ranked[1][1], second_lp=ranked[2][1]), name)
    require(result["top_id"] == ids[pos] or result["target_lp"] <= result["second_lp"],
            f"{name}: inconsistent target rank at {pos}")
    return result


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


def position_checks(name, ids, post):
    """Repeat an identical history, vary its length, then vary only unseen tokens."""
    pos = len(ids) - 1

    def request(prompt, **kwargs):
        return post(dict(model=MODEL, prompt=prompt, add_special_tokens=False,
                         return_token_ids=True, max_tokens=1, temperature=0, seed=0, **kwargs))

    def teacher(prompt):
        result = request(prompt, prompt_logprobs=2)
        return completion_score(name, prompt, result, position=pos)

    first = teacher(ids)
    # A normal completion ends the prompt one token earlier. Compare against
    # the leading ID, which need not be the teacher-forced target itself.
    result = request(ids[:-1])
    require(result["model"] == MODEL and len(result["choices"]) == 1
            and result["usage"]["prompt_tokens"] == pos, f"{name}: wrong completion")
    choice = result["choices"][0]
    require(choice["prompt_token_ids"] == ids[:-1] and len(choice["token_ids"]) == 1,
            f"{name}: wrong greedy prefix or generated length")
    # Two equal-length continuations. Cover both sides of a partial
    # eight-position block and more than a single 32-position score tile.
    extended = teacher(ids + [32] * 33)
    alternate = teacher(ids + [99] * 33)
    repeat = teacher(ids)

    def changes(a, b):
        delta = max(abs(a[k] - b[k]) for k in ("top_lp", "second_lp", "target_lp"))
        return dict(top_changed=a["top_id"] != b["top_id"], max_abs_delta=delta)

    return first, dict(
        greedy_changed=choice["token_ids"][0] != first["top_id"],
        repeat=changes(first, repeat),
        longer=changes(first, extended),
        suffix=changes(extended, alternate),
    )


def changed(checks):
    require(isinstance(checks, dict), "invalid served controls")
    drift = checks.get("greedy_changed")
    require(type(drift) is bool, "missing or invalid greedy check")
    for kind in ("repeat", "longer", "suffix"):
        row = checks.get(kind, {})
        require(isinstance(row, dict), f"invalid {kind} check")
        delta = row.get("max_abs_delta")
        require(type(row.get("top_changed")) is bool and type(delta) in (float, int)
                and math.isfinite(delta) and delta >= 0, f"invalid {kind} check")
        drift = drift or row["top_changed"] or delta != 0
    return drift


def configuration(profile):
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "experiments/2026-12-12-c82-r14")]
    from spark_ds41f.config import cluster_recipe, read_cluster, topology
    # A site can override the candidate's replay length. Record the same
    # value the launcher uses even when running an offline plan.
    cfg = cluster_recipe.with_site_settings(
        read_cluster(str(profile)), cluster_recipe.site_settings(root))
    replay = cfg.get("environment", {}).get(
        cluster_recipe.PROMPT_REPLAY_ENV, str(cluster_recipe.CED_REPLAY_WINDOW_MIN))
    problem = cluster_recipe.ced_replay_window_problem(replay)
    if problem:
        raise InvalidProbe(f"{profile}: {problem}")
    snapshot = cluster_recipe.model_snapshot(cfg)
    require(Path(snapshot).name == REVISION, "serving checkpoint differs from 1017")
    return dict(image=cfg["container"]["image"], prompt_replay_tokens=int(replay),
                max_model_len=int(topology.argument(cfg, "--max-model-len")),
                profile_sha256=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip())


def live_post(profile):
    # Live measurements use the same Sonar pin as the original replay.
    import study
    subprocess.run(["bin/spark", "--cluster-config", str(profile), "doctor", "--live"],
                   check=True, stdout=sys.stderr)
    sonar = study.client()
    return lambda body: sonar._post(study.URL + "/v1/completions", body, 900)


def capture_served(cases, post):
    controls = {}

    def evaluate(name, ids):
        row, controls[name] = position_checks(name, ids, post)
        return row

    record = capture(cases, "served", evaluate)
    record["controls"] = controls
    return record


def served(cases, profile):
    metadata = configuration(profile)
    record = capture_served(cases, live_post(profile))
    record.update(metadata)
    return record


def compare(reference, candidate):
    for record, source in ((reference, "deepseek"), (candidate, "served")):
        require(record["revision"] == REVISION and record["source"] == source,
                f"expected {source} scores for 1017")
        require(set(record["rows"]) == set(SITES), f"{source}: incomplete or unexpected probes")
    require(set(candidate.get("controls", {})) == set(SITES), "incomplete served controls")
    summary = {}
    for name, (pos, sha) in SITES.items():
        a, b = [score(record["rows"][name], name) for record in (reference, candidate)]
        for row in (a, b):
            require((row["position"], row["digest"]) == (pos, sha), f"{name}: mismatched position or input")
        summary[name] = dict(position=pos, top_changed=a["top_id"] != b["top_id"],
                             controls_changed=changed(candidate["controls"][name]),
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
        return int(any(row["top_changed"] or row["controls_changed"] for row in result.values()))
    require(not args.output.exists(), "choose a new output file")
    data = (prepare(args.rsi, args.loan) if args.action == "prepare"
            else served(validate(read(args.cases)), args.profile))
    save(args.output, data)
    print(f"{args.action}: {len(SITES)} probes, revision {REVISION[:8]}")
    if args.action == "served":
        print(json.dumps(data["controls"], allow_nan=False, indent=2))
        return int(any(changed(check) for check in data["controls"].values()))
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
