"""Repeat the common-prefix Sonar test, with and without client synchronization."""

from contextlib import contextmanager
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2027-01-01-saved-end-capacity"))
from sweep import Client, PREFIX, SUFFIX, ROOT, age


@contextmanager
def arrivals(early):
    """Complete one wave before launching the next. Stagger clients outside TTFT."""
    gate = threading.Barrier(4, timeout=60)
    original = age.matrix.stream_request

    def send(*args, **kwargs):
        rank = gate.wait()
        if rank >= early:
            time.sleep(0.006)
        row = original(*args, **kwargs)
        row["rank"] = rank
        return row

    age.matrix.stream_request = send
    try:
        yield
    finally:
        age.matrix.stream_request = original


def collect(out):
    bench = Client(out)
    article = age.tokenize(bench.model, (ROOT / "docs/methodology.md").read_text())
    rows = [(str(i), "common", PREFIX + article[:198] + [20000 + i] + article[250:278] + SUFFIX)
            for i in range(2112)]
    repeats = rows[-96:]
    assert all(len(p) == 231 for _, _, p in rows)
    # Independent namespaces for the fresh and immediate scored controls.
    cold = [(k, "cold-" + k, p) for k, _, p in repeats]
    bench.send("fresh", cold, 4, 4, True)
    bench.send("immediate", cold, 4, 4, True)
    bench.send("common-fill", rows, 24, 4)
    for i in range(6):
        bench.send(f"loop-{i}", repeats, 4, 4)
    bench.send("single", repeats, 1, 4)
    for i, early in enumerate((4, 2, 1, 1, 2, 4)):
        with arrivals(early):
            bench.send(f"wave-{early}-{i}", repeats, 4, 4)
    bench.send("scored", repeats, 4, 4, True)
    novel = [(str(i), "common", p[:200] + [30000 + i] + p[201:])
             for i, (_, _, p) in enumerate(rows[:96])]
    bench.send("common-new", novel, 4, 4)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as stream:
        collect(stream)
