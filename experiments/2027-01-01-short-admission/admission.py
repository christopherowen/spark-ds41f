"""Join count-only admission events to the Sonar clock on the head node."""

from collections import Counter
import json
from pathlib import Path
import sys


def events(path):
    for line in path.read_text().splitlines():
        stamp, action, *counts = line.split()
        yield int(stamp), action, *map(int, counts)


def analyze(sample, stream):
    batch = sample["batch"]["requests"]
    window = [entry for entry in stream if sample["start"] <= entry[0] / 1e9 <= sample["end"]]

    def rows(kind):
        return [r for r in window if r[1] == kind]

    def counts(kind, column=2):
        return dict(Counter(r[column] for r in rows(kind)))

    start = window[0][0]
    steps = rows("step")
    submissions = rows("submit")
    first = None
    if sample["label"].startswith(("loop-", "wave-", "common-new", "immediate", "scored")):
        total = 0
        for step in steps:
            if step[2] != 4:
                first = step
                break
            total += step[2]

    result = dict(
        requests=len(batch), submitted=len(submissions),
        admitted=sum(row[2] for row in steps), flushes=counts("flush"),
        initial_queue=counts("drain"), expected=counts("drain", 3),
        drained=counts("drained"), admissions=counts("step"),
        direct=sum(row[2] == row[3] == 0 for row in submissions),
        steps_with_decode=sum(row[2] != row[3] for row in steps),
        incomplete_queue=sum(r[2] < r[3] for r in rows("drain")),
    )
    if first is not None:
        # Keep the transition, not the long-lasting consequences of a split.
        earlier = [row for row in steps if row[0] < first[0]]
        start = earlier[-1][0] if earlier else start - 1
        after = [row for row in steps if row[0] > first[0]]
        end = after[0][0] if after else first[0]
        result["before_split"] = total
        result["transition_us"] = [
            [round((stamp - first[0]) / 1000), action, *values]
            for stamp, action, *values in window if start < stamp <= end
        ]
    return result


if __name__ == "__main__":
    stream = sorted(events(Path(sys.argv[1])))
    samples = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()]
    result = {sample["label"]: analyze(sample, stream) for sample in samples}
    print(json.dumps(result, indent=2))
