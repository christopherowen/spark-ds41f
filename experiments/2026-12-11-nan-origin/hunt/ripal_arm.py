#!/usr/bin/env python3
"""RealMark RIPAL against the live engine, as the 2026-12-09 site report ran it.

    ripal_arm.py HEAD_URL --ripal PATH --out-dir DIR --label LABEL [--temperature T]
                 [--lanes N ...] [--task-schedule C:TASKS ...]

Runs RealMark's ripal.py (git bf2ea3a; its blob is checked first) at seed 42 with its
default schedule (C=1/2/4 at 16/8/4 tasks a lane, 2 warmup tasks, 40K-word history,
max_tokens 2048, no-think system prompt, tool choice auto) and thinking off through the
chat template, the report's settings. RIPAL sends no temperature unless --temperature is
given, so the recipe's default (1.0, top-p 1.0) applies.

The engine's /metrics are saved before and after the run. Prints RIPAL's plain log, then
one JSON line with a "summary" key: each level's score and aggregate decode tok/s, the
corruption findings and the deltas of the speculative-decoding counters.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

RIPAL_GIT_BLOB = "4c90d925e38d44a2c1385db7b7e8da9fb67a3491"  # kindlingai/realmark bf2ea3a:ripal.py
MODEL = "deepseek-v4.1-flash"
EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
COUNTERS = ("vllm:spec_decode", "vllm:generation_tokens", "vllm:prompt_tokens", "vllm:num_preemptions",
            "vllm:request_success", "vllm:prefix_cache")


def git_blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def scrape(url: str) -> str:
    with urllib.request.urlopen(url + "/metrics", timeout=30) as response:
        return response.read().decode()


def counters(text: str) -> dict[str, float]:
    values = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(COUNTERS):
            continue
        name, _, value = line.rpartition(" ")
        try:
            values[name] = float(value)
        except ValueError:
            pass
    return values


def ripal_summary(ripal: Path, results: Path) -> dict:
    spec = importlib.util.spec_from_file_location("ripal", ripal)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.report_from_telemetry(json.loads(results.read_text()))
    levels = {}
    for level, summary in report.get("summaries", {}).items():
        phases = summary.get("phase_averages", {})
        levels[level] = {
            "score": summary.get("score"),
            "decode_tok_s": phases.get("aggregate_decode_tokens_per_second"),
            "decode_tok_s_per_stream": phases.get("decode_tokens_per_second"),
            "prefill_tok_s": phases.get("aggregate_prefill_tokens_per_second"),
            **{key: summary.get(key) for key in ("task_accuracy", "edit_quality", "passed_tasks", "failed_tasks",
                                                 "planned_tasks", "response_failures", "peak_context_tokens_per_lane",
                                                 "think_share")},
        }
    diagnostics = report.get("diagnostics")
    notes = diagnostics.get("notes", []) if isinstance(diagnostics, dict) else diagnostics or []
    texts = [note.get("text", "") for note in notes if isinstance(note, dict)]
    corruption = [text for text in texts if "major word corruption" in text]
    flagged = sum(len(re.findall(r"expected-word overlap", text)) for text in corruption)
    return {"levels": levels, "geometric_mean_score": report.get("geometric_mean_score"),
            "corruption_flags": flagged, "notes": texts, "suite_complete": report.get("suite_complete")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("url")
    parser.add_argument("--ripal", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--lanes", nargs="+", help="RIPAL's --lanes (default: its own, 1 2 4)")
    parser.add_argument("--task-schedule", nargs="+", help="RIPAL's --task-schedule (default: its own)")
    args = parser.parse_args()

    ripal = Path(args.ripal).expanduser()
    blob = git_blob(ripal)
    if blob != RIPAL_GIT_BLOB:
        print(f"{ripal}: git blob {blob}, expected {RIPAL_GIT_BLOB} (realmark bf2ea3a)", flush=True)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.label + ("" if args.temperature is None else f"-t{args.temperature:g}")
    results = out_dir / f"{stem}.json"
    url = args.url.rstrip("/")

    before = scrape(url)
    (out_dir / f"{stem}.metrics-before.txt").write_text(before)
    command = [sys.executable, "-I", str(ripal), "--base-url", url + "/v1", "--model", MODEL, "--seed", "42",
               "--extra-body", json.dumps(EXTRA_BODY), "--ui", "plain", "--color", "never",
               "--output", str(results)]
    if args.temperature is not None:
        command += ["--temperature", f"{args.temperature:g}"]
    if args.lanes:
        command += ["--lanes", *args.lanes]
    if args.task_schedule:
        command += ["--task-schedule", *args.task_schedule]
    print("$ " + " ".join(command), flush=True)
    code = subprocess.run(command, stdout=sys.stdout, stderr=subprocess.STDOUT).returncode
    try:
        after = scrape(url)
    except OSError as error:  # the engine died during the run: keep RIPAL's results
        after, deltas = None, None
        print(f"final /metrics scrape failed: {error}", flush=True)
    else:
        (out_dir / f"{stem}.metrics-after.txt").write_text(after)
        start, end = counters(before), counters(after)
        deltas = {name: end[name] - start.get(name, 0.0) for name in sorted(end) if end[name] != start.get(name, 0.0)}
    summary = {"label": stem, "ripal_exit": code, "results": str(results),
               "temperature": args.temperature, "counter_deltas": deltas,
               "engine_alive_after": after is not None}
    if results.exists():
        summary.update(ripal_summary(ripal, results))
    print(json.dumps({"summary": summary}), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
