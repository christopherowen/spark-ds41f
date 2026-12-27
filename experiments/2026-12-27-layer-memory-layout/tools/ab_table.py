#!/usr/bin/env python3
"""Every run of an ab_driver.sh directory side by side: decode points and prefill repeats of each boot."""
import json
import sys
from pathlib import Path

ARMS = ("today", "halves", "layers")
boots = sorted((path for path in Path(sys.argv[1]).glob("*/bench/bench.json")), key=lambda p: int(p.parts[-3].split("-")[0]))
names = [path.parts[-3] for path in boots]
suites = [json.loads(path.read_text())["suites"] for path in boots]
print(f"{'':34}" + "".join(f"{name:>16}" for name in names))
for point in suites[0]["decode"]["points"]:
    for metric in ("step_ms", "accepted_per_verified", "tps"):
        values = [suite["decode"]["points"][point][metric] for suite in suites]
        print(f"{point + ' ' + metric:34}" + "".join(f"{v['mean']:>10.3f}±{v['ci95']:<5.3f}" for v in values))
        means = {arm: [v["mean"] for v, name in zip(values, names) if name.endswith("-" + arm)] for arm in ARMS}
        average = {arm: sum(runs) / len(runs) for arm, runs in means.items() if runs}
        print(f"{'':34}  " + "  ".join(
            f"{arm} {average[arm]:.3f}" + (f" ({100 * (average[arm] / average[before] - 1):+.2f}% to {before})" if before in average else "")
            for before, arm in zip((None, *ARMS), ARMS) if arm in average))
for size in suites[0]["prefill"]["points"]:
    print(f"{'prefill ' + size + ' first token, s':34}" + "".join(
        f"{' '.join(format(s['ttft_s'], '.2f') for s in suite['prefill']['samples'][size]):>16}" for suite in suites))


def outputs(value) -> list:
    if isinstance(value, dict):
        return ([value["output_sha256"]] if "output_sha256" in value else []) + [o for v in value.values() for o in outputs(v)]
    return [o for v in value for o in outputs(v)] if isinstance(value, list) else []


print(f"{'answers (distinct hashes)':34}" + "".join(f"{len(set(outputs(suite['decode']))):>16}" for suite in suites))
print("decode answers are the same in every boot:", len({frozenset(outputs(suite["decode"])) for suite in suites}) == 1)
