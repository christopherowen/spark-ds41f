"""Check exact replay within and across two boots using private client records."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity as f
from path_sweep import SIZES
from repeat_prefill import SIZE


def metadata(folder):
    run = f.read(folder / "run.json")
    return {k: run[k] for k in ("commit", "image", "profile_sha256", "max_model_len",
                                "prompt_replay_tokens")}


def compare(code, boots):
    """Validate histories and compare raw rows, including all warm cache hits."""
    f.require(len(boots) == 2, "expected two boots")
    for left, right in zip(*boots):
        f.require(not left.samefile(right), f"same run supplied twice for {left.name}")
    config = metadata(boots[0][0])
    reserve = config["prompt_replay_tokens"]
    f.require(type(reserve) is int and reserve > 0, "missing prompt replay length")
    f.require(SIZE in SIZES and len(code) >= max(SIZES), "incomplete comparison packet")
    reference = {}
    report = dict(positions=0, trials=0, hits=[], different_history=0, mismatches=0, first=[])

    def check(n, step, row, tag, digest):
        f.score(row, tag)
        f.require(row["top_lp"] == row["target_lp"], f"{tag} at {n}+{step}: inconsistent greedy score")
        history, expected = reference.setdefault((n, step), (digest, row))
        if digest != history:
            # An earlier greedy choice already diverged. Later rows no longer
            # score the same history and cannot establish another fault.
            report["different_history"] += 1
            return
        if expected != row:
            report["mismatches"] += 1
            if len(report["first"]) < 8:
                report["first"].append(dict(source=tag, length=n, step=step,
                                            fields=sorted(k for k in expected if expected[k] != row.get(k))))

    for boot, (paths, cold) in enumerate(boots, start=1):
        for folder in (paths, cold):
            f.require(metadata(folder) == config, f"{folder.name}: different build, profile or replay")
        hits = 0
        for n in SIZES:
            records = f.read(paths / f"{n}.json")
            f.require(len(records) == 4, f"{paths.name} at {n}: expected four positions")
            prompt = code[:n]
            for i, record in enumerate(records):
                label = f"boot {boot} at {n}+{i}"
                f.require(record["digest"] == f.digest(prompt), f"{label}: different input history")
                check(n, i, record["step"], f"{paths.name}/step", record["digest"])
                for phase in ("cold", "replay"):
                    entry = record[phase]
                    cached = entry["cached"]
                    f.require(type(cached) is int and 0 <= cached < len(prompt)
                              and (phase == "replay" or not cached) and len(entry["rows"]) == 1,
                              f"{label}/{phase}: invalid cache or output count")
                    if cached:
                        hits += 1
                        f.require(len(prompt) - cached >= reserve,
                                  f"{label}: hit {cached} leaves {len(prompt) - cached} tokens, need {reserve}")
                    check(n, i, entry["rows"][0], f"{paths.name}/{phase}", record["digest"])
                prompt = [*prompt, record["step"]["top_id"]]
                report["positions"] += 1
        f.require(hits, f"{paths.name}: no warm prefix hit")
        report["hits"].append(hits)
        run = f.read(cold / "run.json")
        f.require(run["digest"] == f.digest(code[:SIZE]) and run["trials"] >= 2,
                  f"{cold.name}: wrong repeat prompt or incomplete trial count")
        for trial in range(1, run["trials"] + 1):
            entry = f.read(cold / f"{trial}.json")
            tag = f"{cold.name}/{trial}"
            f.require(entry["cached"] == 0 and len(entry["rows"]) == 4,
                      f"{tag}: expected a cold four-token request")
            prompt = code[:SIZE]
            for i, row in enumerate(entry["rows"]):
                check(SIZE, i, row, tag, f.digest(prompt))
                prompt = [*prompt, row["top_id"]]
            report["trials"] += 1
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "paths_a", "cold_a", "paths_b", "cold_b"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    code = f.validate(f.read(args.cases))["code-20480-0@16393"]
    report = compare(code, [(args.paths_a, args.cold_a), (args.paths_b, args.cold_b)])
    print(json.dumps(report, sort_keys=True))
    return int(bool(report["mismatches"] or report["different_history"]))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        why = str(exc) if isinstance(exc, f.InvalidProbe) else type(exc).__name__
        print(f"replay comparison failed: {why}", file=sys.stderr)
        sys.exit(2)
