"""Fixed single-request comparison using the pinned Sonar sampler."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from spark_ds41f import sonar  # noqa: E402

URL = "http://127.0.0.1:8000"
DIGEST = "db9431191f3907a9c6359e4c96c9781c69d8d49c9522dc813ec8d94541e17d72"


def workload(data):
    for text in data["warm"]:
        yield "warm", [text]
    for width in ("one",):
        for prose, code in zip(data[width + "_prose"], data[width + "_code"], strict=True):
            for label, item in (("prose", prose), ("code", code)):
                yield f"{width}-{label}", [item] if width == "one" else item


def collect(prompts: Path, output: Path):
    raw = prompts.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unexpected workload")
    schedule = list(workload(json.loads(raw)))
    if [len(texts) for name, texts in schedule] != [1] * 22:
        raise ValueError("expected 22 single-request prompts")
    pin = sonar.revision()
    if not pin["pinned"] or pin["dirty"]:
        raise ValueError("expected a clean pinned Sonar checkout")
    matrix = sonar.module("matrix")
    model = sonar.module("streams").model_id(URL)
    sampler = matrix.Sampler(URL)
    records, groups = [], []
    report = dict(sonar=pin, model=model, prompts=DIGEST, records=records, batches=groups)
    with output.open("x") as stream:
        json.dump(report, stream)
    for i, (name, texts) in enumerate(schedule, 1):
        payloads = [("/v1/chat/completions", dict(
            model=model, messages=[dict(role="user", content=text)],
            max_tokens=256, temperature=0, ignore_eos=True, cache_salt=uuid.uuid4().hex,
            skip_special_tokens=False, chat_template_kwargs=dict(thinking=False, enable_thinking=False),
        )) for text in texts]
        time.sleep(2.5)  # Sampler.wait_idle adds a further half second.
        sample = sampler.run(f"{name}-{i}", payloads, keep_content=True, retries=0)
        results = sample.pop("requests")
        errors = []
        if len(results) != len(texts):
            errors.append("unexpected response count")
        for result in results:
            answer = result.pop("content", "")
            result.update(group=name, batch=i, text_sha256=hashlib.sha256(answer.encode()).hexdigest())
            records.append(result)
            if (not result["ok"] or result["completion_tokens"] != 256 or result["reasoning_chars"]
                    or not answer or not result["first_s"] or result["last_s"] <= result["first_s"]):
                errors.append(f"request {len(records)} failed in {name}")
        if sampler.foreign or sampler.discarded:
            errors.append("foreign or discarded requests")
        if errors:
            sample.update(group=name, batch=i, failures=errors)
            groups.append(sample)
            output.with_suffix(".failed.json").write_text(json.dumps(report, indent=2) + "\n")
            raise RuntimeError(f"batch {i}: {errors}")
        sample.update(group=name, batch=i, last_s=max(r["last_s"] for r in results),
                      initial_s=min(r["first_s"] for r in results),
                      decode_tps=matrix.decode_window_tps(results))
        groups.append(sample)
        tmp = output.with_suffix(".part")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(output)
        print(i, name, sample["last_s"], sample["decode_tps"], flush=True)
    if len(records) != 22:
        raise RuntimeError("incomplete prompt set")
    print("ok", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.prompts, args.output)
