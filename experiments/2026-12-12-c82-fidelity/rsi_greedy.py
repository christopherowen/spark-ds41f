"""Paired temperature-zero register collection. Only 'collect' makes paid calls."""
import argparse
import datetime
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hosted
from hosted import Invalid, digest, require
from rsi_cases import OUTPUT
from rsi_long import grade
from rsi_reference import REGISTER_DIGEST, dump, off_peak, plan, read, sha

PASSES = ("first", "repeat")
LIMIT = 12_420_000  # 10^-7 USD at peak rates, $0.621 at off-peak rates
SETTINGS = dict(model=hosted.REMOTE, temperature=0, top_p=1, max_tokens=OUTPUT,
                thinking={"type": "disabled"}, logprobs=False)


def now():
    return datetime.datetime.now(datetime.timezone.utc)


def register():
    layout, items, ceiling = plan(Path(__file__).with_name("rsi_register_layout.json"))
    require(len(items) == 6 and len(PASSES) * ceiling <= LIMIT, "unexpected register cost or length")
    return layout, items, ceiling


def extract(key, item, reply):
    require(reply["model"] == hosted.REMOTE and len(reply["choices"]) == 1, f"{key}: wrong model or choices")
    choice, usage = reply["choices"][0], reply["usage"]
    message = choice["message"]
    answer = message["content"]
    n, m = usage["prompt_tokens"], usage["completion_tokens"]
    hits = usage["prompt_cache_hit_tokens"]
    require(n == item["prompt_tokens"] and type(m) is int and 0 < m <= OUTPUT
            and usage["total_tokens"] == n + m and type(hits) is int and 0 <= hits <= n
            and usage["prompt_cache_miss_tokens"] == n - hits,
            f"{key}: expected {item['prompt_tokens']} input tokens, got {n}, output {m}, hits {hits}")
    require(choice["finish_reason"] in ("stop", "length") and isinstance(answer, str)
            and not message.get("reasoning_content") and not message.get("tool_calls"),
            f"{key}: expected a plain response")
    return dict(prompt_sha256=item["sha256"], settings=SETTINGS, answer=answer,
                answer_sha256=digest(answer), grade=grade(item["count"], answer),
                prompt_tokens=n, output_tokens=m, hits=hits, finish=choice["finish_reason"],
                created=reply.get("created"), fingerprint=reply.get("system_fingerprint"))


def estimate(row):
    # Billionths of a dollar. Cache miss, hit, output at off-peak rates.
    return (row["prompt_tokens"] - row["hits"]) * 150 + row["hits"] * 3 + row["output_tokens"] * 600


def collect(directory, post):
    layout, items, _ = register()
    directory.mkdir(mode=0o700)
    files = {}
    reserved = spent = 0
    for run in PASSES:
        folder = directory / run
        folder.mkdir(mode=0o700)
        for key, band, prompt in items:
            reserved += hosted.cost(band - OUTPUT, OUTPUT)
            require(reserved <= LIMIT and off_peak(now()), f"{run} {key}: outside budget or off-peak window")
            try:
                reply = post(dict(**SETTINGS, messages=[dict(role="user", content=prompt)]))
                row = extract(key, layout["cases"][key], reply)
            except Invalid as exc:
                raise Invalid(f"{run} {key}: {exc}") from exc
            except Exception as exc:
                raise Invalid(f"{run} {key}: {type(exc).__name__}, stopped without retry") from exc
            path = folder / f"{key}.json"
            dump(path, row)
            files[f"{run}/{key}.json"] = sha(path)
            spent += estimate(row)
            print(run, key, "correct", row["grade"]["correct"], "hits", row["hits"],
                  "cumulative estimated USD", f"{spent / 1e9:.9f}", flush=True)
    dump(directory / "manifest.json", dict(plan=REGISTER_DIGEST, settings=SETTINGS, files=files,
         collected_utc=now().isoformat(), estimated_billionths=spent))


# Use the two recorded draws, never a new collection in place of a failed repeat.
MANIFEST = "4aedc278b625b24c957dd2b46e64a0b79acce0e44989b6a38393558e24e6bf1a"


def compare(rows):
    a, b = rows
    a_lines, b_lines = (row["answer"].splitlines()[:25] for row in rows)
    changes = [i for i in range(25) if a_lines[i:i+1] != b_lines[i:i+1]]
    flipped = sorted(set(a["grade"]["missed"]) ^ set(b["grade"]["missed"]))
    return dict(same=a["answer"] == b["answer"], changed=changes, grade_changes=flipped,
                same_backend_id=bool(a["fingerprint"]) and a["fingerprint"] == b["fingerprint"])


def report(folder, local):
    """Audit the original answers without a key, inference server or provider access."""
    from rsi_benchmark import MANIFESTS

    layout, items, _ = register()
    require(sha(folder / "manifest.json") == MANIFEST, "expected the two frozen hosted passes")
    manifest = read(folder / "manifest.json")
    paths = {f"{run}/{key}.json" for run in PASSES for key, _, _ in items}
    require(manifest["plan"] == REGISTER_DIGEST and manifest["settings"] == SETTINGS
            and set(manifest["files"]) == paths, "incorrect hosted settings or missing requests")
    first, repeat = (local / key for key in ("long", "long-repeat"))
    require(not first.samefile(repeat), "two distinct local passes required")
    summaries = [read(path / "summary.json") for path in (first, repeat)]
    require(all(s["reference"] == MANIFESTS["register"] for s in summaries)
            and all(summaries[0][k] == summaries[1][k] for k in ("revision", "profile_sha256", "image"))
            and all(set(s["bands"]) == set(layout["cases"]) for s in summaries),
            "expected complete matching local register runs")
    totals = [0, 0, 0]
    changed = flips = unstable = local_changes = cost = 0
    for key, _, _ in items:
        item = layout["cases"][key]
        remote = []
        for run in PASSES:
            name = f"{run}/{key}.json"
            path = folder / name
            require(sha(path) == manifest["files"][name], f"{name}: hosted evidence changed")
            row = read(path)
            require(row["settings"] == SETTINGS and row["prompt_sha256"] == item["sha256"]
                    and row["prompt_tokens"] == item["prompt_tokens"]
                    and digest(row["answer"]) == row["answer_sha256"]
                    and grade(item["count"], row["answer"]) == row["grade"],
                    f"{name}: input, settings, answer or grade changed")
            cost += estimate(row)
            remote.append(row)
        runs = [read(path / f"{key}.json") for path in (first, repeat)]
        for row, summary in zip(runs, summaries, strict=True):
            result = row["greedy"]
            require(row["input_sha256"] == item["ids_sha256"] and result == summary["bands"][key]["greedy"]
                    and result["total"] == 25 and result["correct"] == 25 - len(result["missed"])
                    and result["missed"] == sorted(set(result["missed"]) & set(range(25))),
                    f"{key}: local prompt or grades inconsistent")
        local_changed = any(runs[0][k] != runs[1][k] for k in ("answer_sha256", "greedy"))
        local_changes += local_changed
        check = compare(remote)
        changed += len(check["changed"])
        flips += len(check["grade_changes"])
        unstable += not check["same"]
        grades = [runs[0]["greedy"]] + [row["grade"] for row in remote]
        correct = [v["correct"] for v in grades]
        totals = [a + b for a, b in zip(totals, correct, strict=True)]
        print(key, "local first, hosted first, hosted repeat", correct,
              "local repeat", runs[1]["greedy"]["correct"], "local changed", local_changed,
              "both missed with local", [len(set(v["missed"]) & set(grades[0]["missed"])) for v in grades[1:]],
              "hosted", check)
    require(cost == manifest["estimated_billionths"], "inconsistent cost")
    print("local first, hosted first, hosted repeat", totals, "of 150. Local changed responses", local_changes,
          "hosted changed responses", unstable, "changed lines", changed, "grade flips", flips,
          "estimated USD", f"{cost / 1e9:.9f}")
    # Reproducibility and correctness are independent. Retain every failure.
    return int(bool(local_changes or unstable or min(totals) < 150))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("plan")
    modes.add_parser("collect").add_argument("out", type=Path)
    offline = modes.add_parser("report")
    offline.add_argument("folder", type=Path)
    offline.add_argument("local", type=Path)
    args = parser.parse_args()
    if args.action == "report":
        return report(args.folder, args.local)
    _, items, ceiling = register()
    print(len(PASSES) * len(items), "requests, off-peak no-cache USD", len(PASSES) * ceiling / 2e7, flush=True)
    if args.action == "collect":
        collect(args.out, hosted.provider(timeout=900))


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main())
    except Exception as exc:
        why = str(exc) if isinstance(exc, (Invalid, OSError)) else type(exc).__name__
        print(f"greedy register stopped: {why}", file=sys.stderr)
        sys.exit(2)
