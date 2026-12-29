"""Replay the same edits and flanking short answers with the pinned Sonar client."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from spark_ds41f import sonar  # noqa: E402

URL = "http://127.0.0.1:8000"
PROMPTS = "db9431191f3907a9c6359e4c96c9781c69d8d49c9522dc813ec8d94541e17d72"


def workload(data: dict):
    for text in data["warm"][:2]:
        yield "warm", text, 256, True
    for kind in ("prose", "code"):
        yield "before-" + kind, data["one_" + kind][0], 256, True
    for record in data["rewrite"]:
        yield record["name"], record["text"], 1600, False
    for kind in ("prose", "code"):
        yield "after-" + kind, data["one_" + kind][1], 256, True


def run(prompts: Path, output: Path) -> None:
    raw = prompts.read_bytes()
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
    with output.open("x") as f:
        json.dump(report, f)
    for name, text, tokens, fixed in sequence:
        time.sleep(3)
        body = dict(
            model=model, messages=[dict(role="user", content=text)],
            max_tokens=tokens, temperature=0, ignore_eos=fixed, cache_salt=uuid.uuid4().hex,
            skip_special_tokens=False, chat_template_kwargs=dict(thinking=False, enable_thinking=False),
        )
        result = matrix.stream_request(
            URL + "/v1/chat/completions", body, threading.Event(), keep_content=True
        )
        text_out = result.pop("content", "")
        result.update(group=name, text_sha256=hashlib.sha256(text_out.encode()).hexdigest())
        records.append(result)
        tmp = output.with_suffix(".part")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(output)
        print(name, result["prompt_tokens"], result["completion_tokens"], result["ttft_s"],
              result["decode_tps"], result["text_sha256"][:12], flush=True)
        if (not result["ok"] or not result["completion_tokens"] or not text_out
                or result["reasoning_chars"] or (fixed and result["completion_tokens"] != tokens)
                or (not fixed and result["finish_reason"] != "stop")):
            raise RuntimeError(f"invalid response at {name}: {result}")
    print("ok", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
