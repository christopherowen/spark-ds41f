#!/usr/bin/env python3
"""Run the TP8 dispatch screen once, on an idle head. Pass URL and a new output directory."""
import argparse
import json
import os
import random
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from spark_ds41f import sonar as pinned  # noqa: E402


def run(url, out):
    # Use the release pin directly, without deployment-specific suite extensions.
    os.environ.pop(pinned.OVERRIDE_ENV, None)
    os.environ.pop("SONAR_SCHEMA_ALIASES", None)
    os.environ["SONAR_STREAM_COLLECTOR"] = "current"
    if pinned.pin(pinned.LOCK)["revision"] != "d430736ed3af6821bf131b711add441b155a8d68":
        raise SystemExit("This screen expects the Sonar pin in the 1209 release.")
    sys.path.insert(0, str(pinned.checkout()))
    from sonar import prom, prompts
    from sonar.__main__ import main

    out.mkdir(mode=0o700)
    common = [url, "--model", "deepseek-v4.1-flash", "--extra-body", pinned.REASONING_OFF_JSON]
    for name, flags in (("det", []), ("greedy", ["--no-logprobs"])):
        path = out / (name + ".jsonl")
        with path.open("x") as stream, redirect_stdout(stream):
            status = main(["determinism", *common, "--tokens", "192", "--wide",
                           "--long-lines", "700", *flags])
        *scenarios, result = map(json.loads, path.read_text().splitlines())
        assert status == 0 and result["identical"] and result["logprobs"] == (name == "det")
        assert sum(len(s["requests"]) for s in scenarios) == 57
        if not flags:
            assert all(r["logprobs_equal"] is True for s in scenarios for r in s["requests"])

    def idle():
        sample = prom.scrape(url, prom.VLLM)
        assert sample["requests_running"] == sample["requests_waiting"] == 0
        return sample

    def measure(name, command, count, tokens, *args):
        path = out / (name + ".json")
        assert not path.exists()
        before = idle()
        try:
            status = main([command, *common, "--label", "native", "--output", str(path), *args])
            assert status == 0
        except AttributeError as exc:
            # This pin calls .get("mean") on a float after writing the burst JSON.
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            if not (command == "run" and frame.name == "command_run" and frame.lineno in (94, 95, 97)
                    and str(exc) == "'float' object has no attribute 'get'" and path.is_file()):
                raise
        after = idle()
        delta = {k: after[k] - before[k] for k in before.keys() & after.keys()}
        (out / (name + ".counters.json")).write_text(json.dumps(delta) + "\n")
        assert delta["requests_finished"] == count and delta["generation_tokens"] == tokens
        assert delta["prefix_cache_hits"] == delta["preemptions"] == 0
        return json.loads(path.read_text())

    for i, (code, prose) in enumerate(zip((6, 11, 23), (0, 3, 33))):
        for group, n, seed in (("c1-code", 1, code), ("c1-prose", 1, prose), ("c32", 32, 702 + i)):
            data = measure(f"{group}-{i+1}", "run", n, 128 * n, "--mode", "burst",
                           "--concurrency", str(n), "--max-tokens", "128", "--seed", str(seed))
            req = data["summary"]["requests"]
            assert req["sent"] == n and req["failed"] == req["foreign"] == req["rejected"] == 0
            table = data["request_table"]
            rows = [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]
            expected = prompts.load("default").copy()
            random.Random(seed).shuffle(expected)
            assert [r["prompt"] for r in rows] == [p["id"] for p in expected[:n]]
            assert all(not r["error"] and r["completion_tokens"] == 128 for r in rows)
            assert max(r["sent"] for r in rows) < min(r["end"] for r in rows)

    data = measure("prefill", "prefill", 4, 4, "--sizes", "16384,32768", "--repeats", "2")
    assert [s["size"] for s in data["samples"]] == [16384, 32768] * 2
    assert all(not s["error"] and s["tps"] > 0 for s in data["samples"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.url, args.out)
