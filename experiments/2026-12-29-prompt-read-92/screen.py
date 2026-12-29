"""Time one fixed TP1 prompt sequence with the deployment's pinned Sonar."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from spark_ds41f import sonar  # noqa: E402

URL = "http://127.0.0.1:8000"
PROMPTS = "db9431191f3907a9c6359e4c96c9781c69d8d49c9522dc813ec8d94541e17d72"
DISK = Path("/sys/class/block/nvme0n1/stat")


def workload(data: dict):
    """Keep lengths and order fixed across boots, including decode after prefill."""
    for text in data["warm"][:2]:
        yield "warm", text, 256
    for size, limit in ((8000, 1), (32000, 3), (120000, 2)):
        docs = [record["prompt"] for record in data["long"] if record["size"] == size]
        if len(docs) < limit:
            raise ValueError(f"expected {limit} documents at {size}")
        for text in docs[:limit]:
            yield f"long-{size // 1000}k", text, 128
    yield "one-prose", data["one_prose"][0], 256
    yield "one-code", data["one_code"][0], 256


def watch(stop: threading.Event, samples: list):
    while not stop.is_set():
        # Linux reports these counters in 512-byte sectors, including on a 4K drive.
        sectors = int(DISK.read_text().split()[2])
        samples.append((time.perf_counter(), sectors * 512))
        stop.wait(0.1)


def run(args) -> None:
    raw = args.prompts.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROMPTS:
        raise ValueError("unexpected workload")
    identity = sonar.revision()
    if not identity["pinned"] or identity["dirty"]:
        raise ValueError("need the clean pinned Sonar checkout")
    matrix = sonar.module("matrix")
    model = sonar.module("streams").model_id(URL)
    sequence = list(workload(json.loads(raw)))
    if len(sequence) != 10:
        raise ValueError("incomplete workload")
    records = []
    report = dict(sonar=identity, model=model, prompts=PROMPTS, records=records)
    with args.output.open("x") as f:
        json.dump(report, f)
    for name, text, tokens in sequence:
        time.sleep(3)
        samples = []
        stop = threading.Event()
        sampler = threading.Thread(target=watch, args=(stop, samples), daemon=True)
        sampler.start()
        try:
            body = dict(
                model=model, messages=[dict(role="user", content=text)],
                max_tokens=tokens, temperature=0, ignore_eos=True, cache_salt=uuid.uuid4().hex,
                skip_special_tokens=False, chat_template_kwargs=dict(thinking=False, enable_thinking=False),
            )
            result = matrix.stream_request(URL + "/v1/chat/completions", body, stop, keep_content=True)
        finally:
            stop.set()
            sampler.join()
        text_out = result.pop("content", "")
        code = re.search(r"the code word of this text is ([\w-]+)\.", text)
        result["retrieved"] = code[1] in text_out if code else None
        first = result.pop("first_at")
        last = result.pop("last_at")
        if first and last and samples:
            at_first = next((b for t, b in reversed(samples) if t <= first), samples[0][1])
            result["read_before_GB"] = (at_first - samples[0][1]) / 1e9
            result["read_after_GB"] = (samples[-1][1] - at_first) / 1e9
        result.update(group=name, text_sha256=hashlib.sha256(text_out.encode()).hexdigest())
        records.append(result)
        tmp = args.output.with_suffix(".part")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.output)
        print(name, result["prompt_tokens"], result["ttft_s"], result["decode_tps"],
              result.get("read_before_GB"), result["text_sha256"][:12], flush=True)
        if (not result["ok"] or result["completion_tokens"] != tokens
                or result["reasoning_chars"] or not text_out or last is None
                or not samples or (name.startswith("long-") and result["retrieved"] is not True)):
            raise RuntimeError(f"bad response or missing measurement at {name}: {result}")
    print("ok", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
