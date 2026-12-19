import argparse
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def prompts(n, seed):
    rng = random.Random(seed)
    items = []
    for i in range(n):
        a, b, c, d = (rng.randint(3, 60) for _ in range(4))
        kind = i % 4
        if kind == 0:
            q = f"A shop has {a} crates with {b} apples each. It sells {c * 3} apples and receives {d} more. How many apples does it have now?"
        elif kind == 1:
            q = f"A train travels {a * 5} km at {b + 20} km/h, then {c * 4} km at {d + 30} km/h. How long does the whole trip take, in minutes?"
        elif kind == 2:
            q = f"Write a short paragraph about a lighthouse keeper named Ada who finds {a} letters in a bottle over {b} years."
        else:
            q = f"Explain in plain words why the sum of the first {a + 10} odd numbers is a perfect square, then give that square."
        items.append(f"Question: {q}\nAnswer:")
    return items


def complete(url, model, prompt, max_tokens):
    body = json.dumps(
        {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0, "seed": 0}
    ).encode()
    req = urllib.request.Request(url + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as resp:
        out = json.loads(resp.read())
    choice = out["choices"][0]
    return {
        "text": choice["text"],
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": out["usage"]["completion_tokens"],
        "seconds": time.perf_counter() - start,
    }


def run(args):
    items = prompts(args.n, args.seed)
    levels = [int(x) for x in args.levels.split(",")]
    result = {"config": vars(args), "levels": {}}
    complete(args.url, args.model, items[0], 8)
    for level in levels:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=level) as pool:
            rows = list(pool.map(lambda p: complete(args.url, args.model, p, args.max_tokens), items))
        wall = time.perf_counter() - start
        tokens = sum(r["completion_tokens"] for r in rows)
        result["levels"][str(level)] = {
            "wall_s": round(wall, 3),
            "completion_tokens": tokens,
            "agg_tok_s": round(tokens / wall, 2),
            "rows": rows,
        }
        print(json.dumps({"level": level, "wall_s": round(wall, 2), "agg_tok_s": round(tokens / wall, 2)}), flush=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(args):
    a = json.load(open(args.a))
    b = json.load(open(args.b))
    summary = {}
    for level, la in a["levels"].items():
        lb = b["levels"].get(level)
        if lb is None:
            continue
        diffs = []
        for i, (ra, rb) in enumerate(zip(la["rows"], lb["rows"])):
            pos = first_diff(ra["text"], rb["text"])
            if pos is not None:
                diffs.append({"prompt": i, "first_diff_char": pos})
        summary[level] = {
            "identical": len(la["rows"]) - len(diffs),
            "rows": len(la["rows"]),
            "differing": diffs,
            "agg_tok_s": [la["agg_tok_s"], lb["agg_tok_s"]],
        }
    print(json.dumps(summary, indent=1))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8000")
    r.add_argument("--model", default="DeepSeek-V4.1-Flash-1017")
    r.add_argument("--levels", default="1,2,4,8")
    r.add_argument("--n", type=int, default=32)
    r.add_argument("--max-tokens", type=int, default=256)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = parser.parse_args()
    run(args) if args.cmd == "run" else compare(args)


if __name__ == "__main__":
    main()
