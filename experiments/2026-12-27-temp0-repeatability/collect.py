#!/usr/bin/env python3
"""collect.py OUT_DIR RESULTS.json: one entry per boot from its marks and result files (run.sh writes them)."""
import json, pathlib, re, sys

out, runs = pathlib.Path(sys.argv[1]), []
for marks in sorted(out.glob("*-marks*.txt")):
    tag = marks.name.split("-marks")[0]
    text = marks.read_text().splitlines()
    run = dict(label=tag, marks=f"runs/{marks.name}", steps={})
    stopped = [line for line in text if "stopped by hand" in line]
    if stopped: run["stopped"] = stopped[0]
    hashed = out / f"{tag}-hash.txt"
    if hashed.exists():
        found = re.findall(r"^(\w+) different by the benchmark's hash: (\d+) by the text: (\d+)", hashed.read_text(), re.M)
        run["benchmark_hash"] = dict(file=f"runs/{hashed.name}", **{q: dict(different_by_hash=int(h), different_by_text=int(t)) for q, h, t in found})
    for step in ("solo1", "fresh", "mixed1", "solo2", "served", "mixed2", "check"):
        file = out / f"{tag}-{step}.txt"
        if not file.exists(): continue
        body = file.read_text().strip().splitlines()
        entry = dict(file=f"runs/{file.name}")
        try: entry |= json.loads(body[-1])
        except (IndexError, ValueError): entry["incomplete"] = True
        # Wrong answers to prompts that got more than one answer in this step: the fault, without the steady near ties.
        entry["wrong_and_varying"] = sum(int(m[2]) for line in body if (m := re.search(r"\{([^{}]*)\} wrong (\d+)/\d+", line)) and "," in m[1])
        if isinstance(entry.get("wrong"), dict): entry["check_wrong"] = sum(entry.pop("wrong").values()); del entry["wrong_and_varying"]
        speeds = {m[1]: float(m[2]) for line in body if (m := re.match(r"(\S+-c\d) .* ([\d.]+) tok/s", line))}
        if speeds: entry["tok_s"] = speeds
        run["steps"][step] = entry
    run["answers"] = sum(s.get("answers", 0) for s in run["steps"].values())
    run["unlike"] = sum(s.get("unlike", 0) for s in run["steps"].values())
    run["wrong"] = sum(s.get("wrong", 0) for s in run["steps"].values())
    run["wrong_and_varying"] = sum(s.get("wrong_and_varying", 0) for s in run["steps"].values())
    if "check_wrong" in run["steps"].get("check", {}): run["check_wrong"] = run["steps"]["check"]["check_wrong"]
    runs.append(run)
    print(f"{tag:24} answers {run['answers']:4} unlike {run['unlike']:3} wrong {run['wrong']:3} wrong and varying {run['wrong_and_varying']:3} check {run.get('check_wrong', '-')}", *(f"{k}:{s.get('unlike', '-')}" for k, s in run["steps"].items()),
          run["steps"].get("solo2", {}).get("tok_s", ""), run.get("stopped", ""))
json.dump(dict(status="complete", runs=runs), open(sys.argv[2], "w"), indent=1)
