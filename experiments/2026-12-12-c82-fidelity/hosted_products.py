"""Cross-check all 72 public arithmetic prompts at temperature zero, without using API replies as labels."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hosted
from hosted import Invalid, digest, require
import native_answers as answers
from rsi_reference import dump, off_peak, read, sha

LIMIT = 40000  # peak units, $0.002 off-peak
PASSES = ("first", "repeat")
SETTINGS = dict(model=hosted.REMOTE, temperature=0, top_p=1, max_tokens=hosted.OUTPUT_LIMIT,
                thinking={"type": "disabled"}, logprobs=False)


def plan():
    rows = list(answers.questions())
    # One plain 15-token request and eight 19-token requests per operand pair.
    require(answers.fidelity.digest(rows) == "cf1445de30fc3a3b69350a4662bbcfc7a003e82ab1c3ef686f65b0ffbf5ea752",
            "public prompt list changed")
    ceiling = sum(hosted.cost((15 if d is None else 19) + 16, hosted.OUTPUT_LIMIT)
                  for _, _, d, _ in rows) * len(PASSES)
    require(len(rows) == 72 and ceiling <= LIMIT, "wrong study size or cost")
    return rows, ceiling


def extract(i, spec, reply):
    a, b, d, text = spec
    n = 15 if d is None else 19
    require(reply["model"] == hosted.REMOTE and len(reply["choices"]) == 1, f"case {i}: changed model or choices")
    choice, usage = reply["choices"][0], reply["usage"]
    m = usage["completion_tokens"]
    require(usage["prompt_tokens"] == n and usage["total_tokens"] == n + m
            and 0 < m <= hosted.OUTPUT_LIMIT, f"case {i}: expected {n} prompt tokens, got {usage['prompt_tokens']}")
    message, stop = choice["message"], choice["finish_reason"]
    answer = message["content"]
    require(stop in ("stop", "length") and not message.get("reasoning_content") and isinstance(answer, str),
            f"case {i}: unexpected completion")
    return dict(prompt=digest(text), prompt_tokens=n, output_tokens=m, text=answer,
                hits=usage["prompt_cache_hit_tokens"], created=reply.get("created"),
                fingerprint=reply["system_fingerprint"], **answers.grade(a, b, d, answer, stop == "stop"))


def collect(folder, post):
    rows, _ = plan()
    folder.mkdir(mode=0o700)
    files = {}
    spent = 0
    for run in PASSES:
        target = folder / run
        target.mkdir(mode=0o700)
        correct = 0
        for i, spec in enumerate(rows):
            require(off_peak(datetime.now(timezone.utc)), f"{run} {i}: off-peak only")
            try:
                reply = post(dict(SETTINGS, messages=[dict(role="user", content=spec[3])]))
                row = extract(i, spec, reply)
            except Invalid as exc:
                raise Invalid(f"{run} {i}: {exc}") from exc
            except Exception as exc:
                raise Invalid(f"{run} {i}: {type(exc).__name__}, stopped without retry") from exc
            path = target / f"{i}.json"
            dump(path, row)
            files[f"{run}/{i}.json"] = sha(path)
            correct += row["correct"]
            spent += (row["prompt_tokens"] - row["hits"]) * 150 + row["hits"] * 3 + row["output_tokens"] * 600
            if (i + 1) % 9 == 0:
                print(run, i + 1, "correct", correct, "estimated USD", f"{spent / 1e9:.9f}", flush=True)
    dump(folder / "manifest.json", dict(files=files, settings=SETTINGS, estimated_billionths=spent))


MANIFEST = "30da7aeb9502860e195e595a4ef37f43d30628b5ebf87197873e854db1015662"


def shared_error(a, b, others, product):
    """Require the very same wrong integer, not just a pair of failed grades."""
    text = a["text"]
    return (a["stopped"] and b["stopped"] and text == b["text"] and
            text.isascii() and text.isdecimal() and int(text) != product and
            all(r["answer"] == digest(text) and r.get("stopped", True) for r in others))


def compare_controls(directory, cases, recorded, runs):
    paths = [directory / f"arithmetic-{name}.json" for name in ("standard", "consistent")]
    require(sha(paths[0]) == answers.BASELINE
            and sha(paths[1]) == "1d8d9b47a04a1f920523119d250f704784d677e60b8e1f77e5703eab43fef68f",
            "expected the pinned standard and wide TP4 results")
    standard, wide = [read(path)["rows"] for path in paths]
    for name, results in (("standard", standard), ("wide", wide)):
        answers.matched(runs["native"], results)
        print(name, "correct product with extra sentence", answers.sentences(results))
    for name, results in zip(PASSES, recorded, strict=True):
        print(name, "correct product with extra sentence", answers.sentences(results))
    shared, shared_solo, fixed_grid, fixed_service = [], [], [], []
    for i, (a, b, _, _) in enumerate(cases):
        first, second = [group[i] for group in recorded]
        if shared_error(first, second, [standard[i]], a * b):
            shared.append(i)
            if shared_error(first, second, [runs["native"][i]], a * b):
                shared_solo.append(i)
            if runs["111"][i]["correct"]:
                fixed_grid.append(i)
            if wide[i]["correct"]:
                fixed_service.append(i)
    print("both hosted and standard TP4 emitted the same wrong integer", shared)
    print("same wrong integer also on solo checkpoint", shared_solo)
    print("shared integer errors corrected by 111", fixed_grid, "by wide TP4", fixed_service)


def report(folder, grid_path, controls):
    import native_grid
    cases, _ = plan()
    require(sha(folder / "manifest.json") == MANIFEST, "expected the frozen pair of 72-question runs")
    manifest = read(folder / "manifest.json")
    require(manifest["settings"] == SETTINGS and len(manifest["files"]) == len(PASSES) * len(cases),
            "incorrect request settings or run count")
    require(sha(grid_path) == "795d02c164a6e89cd0e979e8c069f09ff64db440de01884a1d1a38b2d10be2cc",
            "expected the calibrated 1017 grid")
    runs = native_grid.read(grid_path)["runs"]
    require(set(runs) == set(native_grid.ARMS), "incomplete local grid")
    recorded = []
    for run in PASSES:
        rows = []
        for i, (a, b, d, text) in enumerate(cases):
            key = f"{run}/{i}.json"
            path = folder / key
            require(sha(path) == manifest["files"][key], f"{key}: response changed")
            row = read(path)
            grade = answers.grade(a, b, d, row["text"], row["stopped"])
            require(row["prompt"] == digest(text) and row["prompt_tokens"] == (15 if d is None else 19)
                    and all(row[k] == v for k, v in grade.items()), f"{key}: inconsistent grade or prompt")
            rows.append(row)
        recorded.append(rows)
        print(run, "correct", sum(r["correct"] for r in rows), "distractor", sum(r["distractor"] for r in rows),
              "unfinished", sum(not r["stopped"] for r in rows))
    print("changed answers", [i for i, (x, y) in enumerate(zip(*recorded, strict=True))
                              if x["answer"] != y["answer"]])
    print("changed grades", [i for i, (x, y) in enumerate(zip(*recorded, strict=True))
                             if x["correct"] != y["correct"]])
    never = [i for i in range(len(cases)) if all(not runs[arm][i]["correct"] for arm in native_grid.GRID)]
    shared = [i for i in never if all(not group[i]["correct"] for group in recorded)]
    print("missed in all split settings", never, "also in both hosted runs", shared)
    compare_controls(controls, cases, recorded, runs)
    print("estimated USD", manifest["estimated_billionths"] / 1e9)
    return int(any(not row["correct"] for rows in recorded for row in rows)
               or any(a["answer"] != b["answer"] for a, b in zip(*recorded, strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("plan")
    modes.add_parser("collect").add_argument("out", type=Path)
    offline = modes.add_parser("report")
    offline.add_argument("folder", type=Path)
    offline.add_argument("grid", type=Path)
    offline.add_argument("controls", type=Path)
    args = parser.parse_args()
    if args.action == "report":
        return report(args.folder, args.grid, args.controls)
    rows, cost = plan()
    print(len(PASSES) * len(rows), "off-peak USD ceiling", cost / 2e7, flush=True)
    if args.action == "collect":
        collect(args.out, hosted.provider())


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main())
    except Exception as exc:
        why = str(exc) if isinstance(exc, (Invalid, OSError)) else type(exc).__name__
        print(f"arithmetic control stopped: {why}", file=sys.stderr)
        sys.exit(2)
