"""usage: steps.py OUTDIR BUILD...   What a decode step costs and does in each build, from the timed starts: NAME-pN counts too when the build is given as NAME-p, the engine's counters of each group, the client's clock and the drive's bytes.
ms a step = decode time of the group (first piece of the first answer to the last piece) / steps; the prompt's own step is taken off. Rows = one a stream plus the verified drafts.
Experts = bytes read while decoding / the bytes of one expert (17 MiB), so read-ahead that was not needed counts as well. Bytes also hold a few reads of other files."""
import glob, json, re, sys
from collections import defaultdict
names = {b: ("vllm:iteration_tokens_total_count", "vllm:spec_decode_num_verified_tokens_total", "vllm:spec_decode_num_accepted_tokens_total") for b in sys.argv[2:]}
print("| group | build | start | steps | ms a step | rows a step | accepted a step | tokens a step | MB read a step | experts read a step | ms a row |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for p in ("one-prose", "one-code", "four-prose", "four-code", "eight-prose", "eight-code", "copy-prose", "copy-code", "edit-code", "edit-prose"):
    for e in names:
        for i, path in enumerate(sorted(glob.glob(f"{sys.argv[1]}/{e}[1-9]/client.json" if e.endswith("-p") else f"{sys.argv[1]}/{e}-[1-9]/client.json")), 1):
            c, t, gb, tokens, streams = defaultdict(float), 0, 0, 0, 1
            for g in json.load(open(path))["groups"]:
                rs = [r for r in g["requests"] if r["first"]]
                if g["name"] != p or not rs: continue
                for k, v in g["counters"].items(): c[k] += v
                t += max(r["last"] for r in rs) - min(r["first"] for r in rs); gb += g["gb_decode"]; tokens += sum(r["out"] for r in rs); streams = len(rs); c["groups"] += 1
            s, d, a = (c[n] for n in names[e]); s -= c["groups"]
            if s > 0: print(f"| {p} | {e} | {i} | {s:.0f} | {1000 * t / s:.1f} | {streams + d / s:.2f} | {a / s:.2f} | {tokens / s:.2f} | {1000 * gb / s:.0f} | {gb * 1e9 / s / (17 << 20):.1f} | {1000 * t / s / (streams + d / s):.1f} |")
