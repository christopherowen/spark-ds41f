"""Replay a generated history as a prompt and locate decode/prefill differences."""
import argparse
import json
from pathlib import Path
from secrets import token_hex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity as f

SIZES = (4, 17, 31, 32, 63, 64, 95, 96, 126, 127, 128, 129, 160, 191, 192, 203, 204, 205,
         206, 217, 218, 219, 254, 255, 256, 257, 383, 511, 512, 513, 768, 1024, 1025, 2048,
         2539, 2540, 2541, 2559, 2560, 2561, 2815, 2816, 3101, 4096, 8191, 8192, 8193, 16390)


def generate(post, prompt, count, salt, *, model=f.MODEL):
    reply = post(dict(model=model, prompt=prompt, add_special_tokens=False,
                      return_token_ids=True, return_tokens_as_token_ids=True,
                      max_tokens=count, temperature=0, seed=0, logprobs=3, cache_salt=salt))
    f.require(len(reply["choices"]) == 1, f"expected one completion at prefix {len(prompt)}")
    choice = reply["choices"][0]
    scores = choice["logprobs"]
    ids = choice["token_ids"]
    f.require(reply["model"] == model and choice["prompt_token_ids"] == prompt
              and reply["usage"]["prompt_tokens"] == len(prompt)
              and len(ids) == len(scores["top_logprobs"]) == count == reply["usage"]["completion_tokens"],
              f"invalid completion at prefix {len(prompt)} (expected {count} tokens, got {len(ids)})")
    rows = []
    for token, candidates in zip(ids, scores["top_logprobs"]):
        ranked = sorted(candidates.values(), reverse=True)
        f.require(len(ranked) >= 2 and candidates.get(f"token_id:{token}") == ranked[0],
                  f"disagrees with greedy winner at prefix {len(prompt)}")
        rows.append(f.score(dict(top_id=token, target_lp=ranked[0], top_lp=ranked[0],
                                 second_lp=ranked[1]), str(len(prompt))))
    cached = (reply["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    f.require(type(cached) is int and 0 <= cached < len(prompt),
              f"invalid cache counter at prefix {len(prompt)}: {cached}")
    return dict(cached=cached, rows=rows)


def sweep(post, code, directory):
    # Fresh salt per run, even when two directories have the same basename.
    run = token_hex(16)
    totals = dict(positions=0, hits=0, step_cold=0, step_replay=0, cold_replay=0, choices=0)
    for n in SIZES:
        f.require(len(code) >= n, f"need {n} prompt tokens, got {len(code)}")
        salt = f"{run}-{n}"
        initial = generate(post, code[:n], 4, salt)
        f.require(initial["cached"] == 0, f"expected cold generation at {n}")
        prompt = code[:n]
        records = []
        for i, row in enumerate(initial["rows"]):
            replay = generate(post, prompt, 1, salt)
            cold = generate(post, prompt, 1, f"{salt}-new-{i}")
            f.require(not cold["cached"], f"expected cold request at {n}+{i}")
            a, b = replay["rows"][0], cold["rows"][0]
            changed = len({item["top_id"] for item in (row, a, b)}) > 1
            totals["positions"] += 1
            totals["hits"] += replay["cached"] > 0
            totals["step_cold"] += row != b
            totals["step_replay"] += row != a
            totals["cold_replay"] += a != b
            totals["choices"] += changed
            print(n, i, replay["cached"], int(changed), int(a != b),
                  round(row["top_lp"] - a["top_lp"], 7),
                  round(row["second_lp"] - a["second_lp"], 7), flush=True)
            records.append(dict(digest=f.digest(prompt), step=row, replay=replay, cold=cold))
            prompt = [*prompt, row["top_id"]]
        f.save(directory / f"{n}.json", records)
    f.save(directory / "summary.json", totals)
    f.require(totals["hits"] > 0, "no cache hit in replay sweep, check prefix caching and cached_tokens")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "profile", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    packet = f.validate(f.read(args.cases))
    args.output.mkdir(mode=0o700)
    f.save(args.output / "run.json", f.configuration(args.profile))
    totals = sweep(f.live_post(args.profile), packet["code-20480-0@16393"], args.output)
    print(json.dumps(totals, sort_keys=True), file=sys.stderr)
    return int(any(totals[key] for key in ("step_cold", "step_replay", "cold_replay", "choices")))


if __name__ == "__main__":
    raise SystemExit(main())
