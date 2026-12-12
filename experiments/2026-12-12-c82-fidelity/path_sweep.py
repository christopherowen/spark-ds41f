"""Replay a generated history as a prompt and locate decode/prefill differences."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity as f

SIZES = (4, 17, 31, 32, 63, 64, 95, 96, 126, 127, 128, 129, 160, 191, 192, 203, 204, 205,
         206, 217, 218, 219, 254, 255, 256, 257, 383, 511, 512, 513, 768, 1024, 1025, 2048)


def generate(post, prompt, count, salt):
    reply = post(dict(model=f.MODEL, prompt=prompt, add_special_tokens=False,
                      return_token_ids=True, return_tokens_as_token_ids=True,
                      max_tokens=count, temperature=0, seed=0, logprobs=3, cache_salt=salt))
    choice = reply["choices"][0]
    scores = choice["logprobs"]
    ids = choice["token_ids"]
    f.require(reply["model"] == f.MODEL and choice["prompt_token_ids"] == prompt
              and reply["usage"]["prompt_tokens"] == len(prompt)
              and 0 < len(ids) == len(scores["top_logprobs"]) <= count,
              f"invalid completion at prefix {len(prompt)}")
    rows = []
    for token, candidates in zip(ids, scores["top_logprobs"]):
        ranked = sorted(candidates.values(), reverse=True)
        f.require(len(ranked) >= 2 and candidates[f"token_id:{token}"] == ranked[0],
                  f"disagrees with greedy winner at prefix {len(prompt)}")
        rows.append(f.score(dict(top_id=token, target_lp=ranked[0], top_lp=ranked[0],
                                 second_lp=ranked[1]), str(len(prompt))))
    cached = (reply["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    return dict(cached=cached, rows=rows)


def sweep(post, code, directory):
    for n in SIZES:
        salt = f"{directory.name}-{n}"
        initial = generate(post, code[:n], 4, salt)
        prompt = code[:n]
        records = []
        for i, row in enumerate(initial["rows"]):
            replay = generate(post, prompt, 1, salt)
            cold = generate(post, prompt, 1, f"{salt}-new-{i}")
            f.require(not cold["cached"], f"expected cold request at {n}+{i}")
            a, b = replay["rows"][0], cold["rows"][0]
            print(n, i, replay["cached"], int(row["top_id"] != a["top_id"]), int(a != b),
                  round(row["top_lp"] - a["top_lp"], 7),
                  round(row["second_lp"] - a["second_lp"], 7), flush=True)
            records.append(dict(digest=f.digest(prompt), step=row, replay=replay, cold=cold))
            prompt = [*prompt, row["top_id"]]
        f.save(directory / f"{n}.json", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "profile", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    packet = f.validate(f.read(args.cases))
    args.output.mkdir(mode=0o700)
    f.save(args.output / "run.json", f.configuration(args.profile))
    sweep(f.live_post(args.profile), packet["code-20480-0@16393"], args.output)


if __name__ == "__main__":
    main()
