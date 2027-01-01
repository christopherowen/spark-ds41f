"""Fixed histories and request order across all saved-end capacities, using pinned Sonar."""

import hashlib
import json
import math
import random
import sys
import time
import types
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/2027-01-01-end-retention-92"))
import age

# Distance in completed requests, including both prompt and answer insertions.
# Width 24 leaves the 544 cohort strictly between 512 and 576 other requests.
DISTANCES = (80, 320, 544, 700, 932, 1088, 1480, 2130)
KINDS = ("turn", "last", "other", "repeat")
MIXES = ((128, 1), (128, 2), (256, 1))
PREFIX = [0, 128803]
SUFFIX = [128804, 128822]
BUDGET = 16


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


class Client:
    def __init__(self, stream):
        revision = age.sonar.revision()
        assert revision["pinned"] and not revision["dirty"]
        assert revision["revision"] == "d430736ed3af6821bf131b711add441b155a8d68"
        self.model = age.sonar.module("streams").model_id(age.base)
        self.sampler = age.matrix.Sampler(age.base)
        age.matrix.urllib = types.SimpleNamespace(
            request=types.SimpleNamespace(Request=age.request.Request, urlopen=age.record)
        )
        age.matrix.stream_request = age.measured
        self.salt = uuid.uuid4().hex
        self.stream = stream

    def send(self, label, rows, width, count, scored=False):
        # salt identifies a chat. key identifies the request within a sample.
        payloads = []
        assert rows and len({key for key, _, _ in rows}) == len(rows)
        for key, salt, prompt in rows:
            body = dict(
                model=self.model, prompt=prompt, cache_salt=self.salt + salt,
                temperature=0, ignore_eos=True, max_tokens=count,
            )
            if scored:
                body.update(logprobs=1, return_token_ids=True, return_tokens_as_token_ids=True)
            payloads.append(("/v1/completions", body))
        start = time.time()
        batch = self.sampler.run(label, payloads, concurrency=width, retries=0)
        end = time.time()
        results = batch["requests"]
        for (key, _, prompt), result in zip(rows, results, strict=True):
            result.update(key=key, prompt_digest=digest(prompt))
        record = dict(label=label, start=start, end=end, width=width, count=count,
                      scored=scored, batch=batch)
        print(json.dumps(record), file=self.stream, flush=True)
        assert not self.sampler.foreign and not self.sampler.discarded
        for (_, _, prompt), result in zip(rows, results, strict=True):
            assert result["ok"] and not result["error"], (label, result)
            assert result["prompt_tokens"] == len(prompt) and result["completion_tokens"] == count
            assert isinstance(result.get("cached"), int) and 0 <= result["cached"] <= len(prompt)
            assert result["ttft_s"] is not None and math.isfinite(result["ttft_s"])
            if scored:
                assert len(result["pieces"]) == len(result["lp"]) == count
                assert all(isinstance(v, int) for v in result["pieces"])
                assert all(map(math.isfinite, result["lp"]))
        print(label, len(rows), batch["wall_s"], flush=True)
        return results


def collect(out):
    bench = Client(out)

    def tokens(text):
        return age.tokenize(bench.model, text)

    article = tokens((ROOT / "docs/methodology.md").read_text())
    first = tokens(" A")
    second = tokens(" B and give an example for each point.")
    assert len(first) == 1 and first[0] != second[0]
    ask = tokens("\n\nGive a numbered summary of the key recommendations. Focus on item")
    alternative = tokens("\n\nWhat are the prerequisites for running these tests, and why?")
    more = [1, 128803] + tokens("Continue with the next three details.") + SUFFIX
    last = [1, 128803] + tokens("Summarize your last point in one sentence.") + SUFFIX
    lengths = (493, 706, 941)
    prefixes = [PREFIX + article[91 * i:91 * i + n] for i, n in enumerate(lengths)]
    assert [len(p) - 2 for p in prefixes] == list(lengths)
    prompts = [p + ask + first + SUFFIX for p in prefixes]
    bench.send("warm", [("warm", "warm", PREFIX + [501] + SUFFIX)], 1, 4)
    keys = [(f"{kind}-{i}", kind, i) for i in range(len(prompts)) for kind in KINDS]
    reference = [(key, "ref-" + key, prompts[i]) for key, _, i in keys]
    donors = bench.send("reference", reference, 4, BUDGET, True)
    probes = []
    for (key, kind, i), donor in zip(keys, donors, strict=True):
        probe = {
            "turn": prompts[i] + donor["pieces"] + more,
            "last": prefixes[i] + ask + second + SUFFIX,
            "other": prefixes[i] + alternative + SUFFIX,
            "repeat": prompts[i],
        }[kind]
        probes.append((key, probe))
    near = bench.send("near", [(k, "ref-" + k, p) for k, p in probes], 1, BUDGET, True)
    bench.send("fresh", [(k, "fresh-" + k, p) for k, p in probes], 1, BUDGET, True)

    # Reuse the same input IDs even when a capacity miss changes an earlier reply.
    # Each session has a unique cache salt, including one-shot traffic.
    histories = []
    for i, prompt in enumerate(prompts):
        j = i * len(KINDS)
        follow = probes[j][1]
        histories.append([prompt, follow, follow + near[j]["pieces"] + last])

    def unrelated(n):
        pos = n % (len(article) - 160)
        return PREFIX + article[pos:pos + 128] + [501 + n] + SUFFIX

    for people, others in MIXES:
        label = f"mix-{people}-{others}"
        rng = random.Random(100 * people + others)
        for turn in range(3):
            rows = []
            for who in range(people):
                key = f"chat-{who}"
                rows.append((key, label + "-" + key, histories[who % len(histories)][turn]))
            for i in range(people * others):
                key = f"once-{turn}-{i}"
                rows.append((key, label + "-" + key, unrelated(i + turn * people * others)))
            rng.shuffle(rows)
            bench.send(f"{label}-{turn}", rows, 16, BUDGET)

    # Plant the oldest groups first. Each contains twelve scored and twelve
    # timing donors. Probe youngest first so all earlier probes touch younger
    # entries. Within each group the number of intervening requests is bounded
    # by [distance - 24, distance + 22], even if completion order varies.
    width = 2 * len(keys)
    assert width == 24
    tags = ("score", "time")

    def cohort(distance, tag, key):
        return f"d{distance}-{tag}-{key}"

    after = {d: d - (i + 1) * width for i, d in enumerate(DISTANCES)}
    count = 0
    for i in reversed(range(len(DISTANCES))):
        d = DISTANCES[i]
        seeds = [(f"{tag}-{key}", cohort(d, tag, key), prompts[k])
                 for tag in tags for key, _, k in keys]
        bench.send(f"seed-{d}", seeds, 8, BUDGET, True)
        gap = after[d] - (after[DISTANCES[i - 1]] + width if i else 0)
        assert gap > 0
        fillers = [(str(n), f"filler-{n}", unrelated(n)) for n in range(count, count + gap)]
        bench.send(f"gap-{d}", fillers, 24, 4)
        count += gap
    assert count + width * len(DISTANCES) == DISTANCES[-1] - (len(DISTANCES) - 1) * width
    for d in DISTANCES:
        for tag in tags:
            rows = [(key, cohort(d, tag, key), prompt) for key, prompt in probes]
            bench.send(f"{tag}-{d}", rows, 1, BUDGET if tag == "score" else 2, tag == "score")

    # A full table with a common prompt opening stresses the scheduler search.
    # Share a salt only here, and keep every prompt distinct.
    rows = [(str(i), "common", PREFIX + article[:198] + [20000 + i] + article[250:278] + SUFFIX)
            for i in range(2112)]
    bench.send("common-fill", rows, 24, 4)
    bench.send("common-repeat", rows[-96:], 4, 4)
    novel = [(str(i), "common", p[:200] + [30000 + i] + p[201:])
             for i, (_, _, p) in enumerate(rows[:96])]
    bench.send("common-new", novel, 4, 4)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as stream:
        collect(stream)
