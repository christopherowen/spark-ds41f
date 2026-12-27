#!/usr/bin/env python3
"""Every run of an ab_driver.sh directory side by side: decode points and prefill repeats of each boot."""
import json
import sys
from pathlib import Path

boots = sorted((path for path in Path(sys.argv[1]).glob("*/bench/bench.json")), key=lambda p: int(p.parts[-3].split("-")[0]))
names = [path.parts[-3] for path in boots]
suites = [json.loads(path.read_text())["suites"] for path in boots]
print(f"{'':34}" + "".join(f"{name:>16}" for name in names))
for point in suites[0]["decode"]["points"]:
    for metric in ("step_ms", "accepted_per_verified", "tps"):
        values = [suite["decode"]["points"][point][metric] for suite in suites]
        print(f"{point + ' ' + metric:34}" + "".join(f"{v['mean']:>10.3f}±{v['ci95']:<5.3f}" for v in values))
        arms = {arm: [v["mean"] for v, name in zip(values, names) if name.endswith(arm)] for arm in ("today", "halves")}
        if all(arms.values()):
            today, halves = (sum(arms[arm]) / len(arms[arm]) for arm in ("today", "halves"))
            print(f"{'':34}  today {min(arms['today']):.3f}..{max(arms['today']):.3f}  halves {min(arms['halves']):.3f}.."
                  f"{max(arms['halves']):.3f}  change of the means {100 * (halves / today - 1):+.2f}%")
for size in suites[0]["prefill"]["points"]:
    print(f"{'prefill ' + size + ' first token, s':34}" + "".join(
        f"{' '.join(format(s['ttft_s'], '.2f') for s in suite['prefill']['samples'][size]):>16}" for suite in suites))


def outputs(value) -> list:
    if isinstance(value, dict):
        return ([value["output_sha256"]] if "output_sha256" in value else []) + [o for v in value.values() for o in outputs(v)]
    return [o for v in value for o in outputs(v)] if isinstance(value, list) else []


print(f"{'answers (distinct hashes)':34}" + "".join(f"{len(set(outputs(suite['decode']))):>16}" for suite in suites))
print("decode answers are the same in every boot:", len({frozenset(outputs(suite["decode"])) for suite in suites}) == 1)
