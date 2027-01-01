"""Collect cached and cold answer identities and request timings through Sonar."""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import time
import sys
import threading
import types
import urllib.request
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from spark_ds41f import sonar

base = "http://127.0.0.1:8000"
matrix = sonar.module('matrix')
request = urllib.request
state = threading.local()

@contextmanager
def record(req, *args, **kwargs):
    """Keep the original SSE records for token identity alongside the normal sampler."""
    with request.urlopen(req, *args, **kwargs) as reply:
        if not isinstance(req,request.Request) or req.full_url != base+'/v1/completions':
            yield reply
            return
        class Lines:
            status = reply.status
            def __iter__(self):
                for line in reply:
                    state.raw.append(line)
                    yield line
        yield Lines()

original = matrix.stream_request
def measured(*args, **kwargs):
    state.raw = []
    row = original(*args, **kwargs)
    pieces,lp = [],[]
    for raw in state.raw:
        if not raw.startswith(b"data: ") or raw.strip()==b"data: [DONE]":
            continue
        event=json.loads(raw[6:])
        usage=event.get("usage") or {}
        if usage:
            row["cached"]=(usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        for choice in event.get("choices",()):
            tokens=choice.get("logprobs") or {}
            pieces.extend(choice.get("token_ids") or ())
            lp.extend(tokens.get("token_logprobs",()))
    row["pieces"]=pieces
    row["lp"]=lp
    return row

def tokenize(model, text):
    payload = dict(model=model, prompt=text, add_special_tokens=False)
    req = request.Request(base + "/tokenize", json.dumps(payload).encode(),
                          {"Content-Type": "application/json"})
    with request.urlopen(req, timeout=60) as reply:
        return json.load(reply)["tokens"]


def run(out):
    pin = sonar.revision()
    assert pin["pinned"] and not pin["dirty"]
    assert pin["revision"] == "d430736ed3af6821bf131b711add441b155a8d68"
    model = sonar.module("streams").model_id(base)
    sampler = matrix.Sampler(base)
    matrix.urllib = types.SimpleNamespace(
        request=types.SimpleNamespace(Request=request.Request, urlopen=record)
    )
    matrix.stream_request = measured
    namespace = uuid.uuid4().hex

    def send(label, prompts, width, count, scores=True):
        payloads = []
        for key, ids in prompts:
            data = dict(model=model, prompt=ids, temperature=0, ignore_eos=True,
                        cache_salt=namespace + key, max_tokens=count)
            if scores:
                data.update(logprobs=1, return_token_ids=True, return_tokens_as_token_ids=True)
            payloads.append(("/v1/completions", data))
        t = time.time()
        batch = sampler.run(label, payloads, concurrency=width, retries=0)
        rows = batch["requests"]
        assert not sampler.foreign and not sampler.discarded
        for (key, p), r in zip(prompts, rows, strict=True):
            r["key"] = key
            r["prompt_digest"] = hashlib.sha256(json.dumps(p).encode()).hexdigest()
        print(json.dumps(dict(label=label, start=t, end=time.time(), batch=batch)), file=out, flush=True)
        for (_, p), r in zip(prompts, rows, strict=True):
            assert r["ok"] and r["prompt_tokens"] == len(p) and r["completion_tokens"] == count, r
            if scores:
                assert len(r["pieces"]) == len(r["lp"]) == count, (label, r)
                assert all(isinstance(v, int) for v in r["pieces"]) and all(map(math.isfinite, r["lp"]))
        print(label, len(rows), batch["wall_s"], flush=True)
        return rows

    send("warm", [("warm", [0, 128803, 501, 128804, 128822])], 1, 4)
    article = tokenize(model, Path("docs/methodology.md").read_text())
    suffix = [128804, 128822]
    ask = tokenize(model, "\n\nGive a numbered summary of the key recommendations. Focus on item")
    first = tokenize(model, " A")
    second = tokenize(model, " B and give an example for each point.")
    assert len(first) == 1 and first[0] != second[0]
    extra = tokenize(model, "\n\nWhat are the prerequisites for running these tests, and why?")
    more = [1, 128803] + tokenize(model, "Continue with the next three details.") + suffix
    prompts, specs = [], []
    for i, size in enumerate((460, 493, 537, 591, 706, 761, 851, 941)):
        prefix = [0, 128803] + article[91*i:91*i+size]
        assert len(prefix) == size+2
        prompt = prefix + ask + first + suffix
        for kind in ("turn", "last", "other", "repeat"):
            key = f"{kind}-{i}"
            prompts.append((key, prompt))
            specs.append((prefix, kind))
    donors = send("keep", prompts, 8, 24)
    replay = []
    for (name, p), (prefix, kind), donor in zip(prompts, specs, donors, strict=True):
        probe = {"turn": p + donor["pieces"] + more, "last": prefix + ask + second + suffix,
                 "other": prefix + extra + suffix, "repeat": p}[kind]
        replay.append((name, probe))
    send("fresh", [("cold-" + key, p) for key, p in replay], 1, 32)
    send("immediate-seed", [("near-" + key, p) for key, p in prompts], 8, 24)
    send("immediate", [("near-" + key, p) for key, p in replay], 1, 32)
    # Even one end per request exceeds 256. At most 898 ends fit under 1,024.
    filler = [(f"filler-{i}", [0, 128803] + article[i:i+48] + [501+i] + suffix)
              for i in range(288)]
    send("between", filler, 24, 4, scores=False)
    send("aged", replay, 1, 32)
    # Independent first-token check, with no scores in the timed requests.
    send("timing-seed", [("time-" + k, p) for k, p in prompts], 8, 24)
    send("between-again", [("time-" + k, p) for k, p in filler], 24, 4, scores=False)
    send("timing", [("time-" + k, p) for k, p in replay], 1, 2, scores=False)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as stream:
        run(stream)
