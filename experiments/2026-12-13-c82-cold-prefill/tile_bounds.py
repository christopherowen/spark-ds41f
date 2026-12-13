"""Conservative bounds on issued expert weight tiles. No cache-hit assumptions."""
import itertools
import json
from pathlib import Path


def bounds(tiles, experts):
    # For expert i there are t_i >= 1 tiles at height 64.
    # A 128-row kernel uses ceil(t_i/2) per expert. The sum is
    # (sum(t_i) + number of odd t_i) / 2.
    assert tiles >= experts > 0
    return max(experts, (tiles + 1) // 2), (tiles + experts) // 2


def check():
    for experts in range(1, 6):
        exhaustive = {}
        for ts in itertools.product(range(1, 11), repeat=experts):
            exhaustive.setdefault(sum(ts), set()).add(sum((t+1)//2 for t in ts))
        # Up to E+9 tiles every positive integer partition fits the enumeration.
        for n in range(experts, experts + 10):
            low, high = bounds(n, experts)
            assert exhaustive[n] == set(range(low, high+1))
    records = json.loads(Path(__file__).with_name("layers.json").read_text())
    for name, trace in records.items():
        enc = trace[:20]
        assert all(t[2] == 64 for t in enc) and len(enc) == 20
        old = sum(t[4] for t in enc)
        low, high = map(sum, zip(*(bounds(t[4], t[3]) for t in enc)))
        print(name, old, low, high, "min weight tiles saved %", round(100*(1-high/old), 2),
              "max extra arithmetic %", round(100*(2*high/old-1), 2))


if __name__ == "__main__":
    check()
