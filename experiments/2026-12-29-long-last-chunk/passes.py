"""What one longer last chunk saves, calculated from the measured parts of a chunk's time. No engine, no measurement.

Measured (2026-12-28-prompt-gaps/runs/marks-gaps, one Spark): layers 0 to 19 of a first chunk 10.5 s, of a steady chunk of 32,768 rows 7.72 s, of a last chunk of 4,000 rows 4.17 s and of 13,801 rows 6.07 s.
Layers 20 to 39 follow once, after the last chunk, and cost the same either way (4.7 s).
Memory: a chunk of 61,440 rows took 679 slots more than one of 32,768 (2026-12-28-prompt-buffers); taken as linear in the rows. Each of these slots is one more expert to read, 17.5 MB at 12.6 GB/s.
Below 4,000 rows a last chunk uses fewer experts: its reads are those of end.py (used less held), scaled so that 4,000 rows give the 2,536 measured.
The rows that move into the longer chunk cost there what a row costs in a steady chunk at most: 7.72 s / 32,768 less the part that does not depend on the rows, taken as 0.19 ms from the two last chunks."""
USUAL, READ, ROW, SLOTS = 32768, 17.5e6 / 12.6e9, (6.07 - 4.17) / (13801 - 4000), 679 / 28672
FEW = {0: 0, 128: 402, 256: 630, 512: 971, 1000: 1280, 2000: 1978}
POINTS = [(r, n * 2536 / 2317 * READ + r * ROW) for r, n in FEW.items()] + [(4000, 4.17), (13801, 6.07), (USUAL, 7.72)]


def last(rows):
    """Layers 0 to 19 of a last chunk of ``rows`` rows, between the measured points."""
    for (a, ta), (b, tb) in zip(POINTS, POINTS[1:]):
        if a <= rows <= b:
            return ta + (tb - ta) * (rows - a) / (b - a)


def saved(rows):
    return last(rows) - rows * ROW - rows * SLOTS * READ


def today(tokens):
    """Seconds to the end of a prompt that is alone."""
    full, rest = divmod(tokens, USUAL)
    first = 10.5 if full else 0
    return first + max(0, full - 1) * 7.72 + (last(rest) if rest else 0) + 4.7


if __name__ == "__main__":
    print(f"{'rest':>7} {'slots more':>10} {'GiB':>5} {'saved s':>8}")
    for r in (256, 1000, 2000, 4000, 8192, 12000, 16384, 20000, 24576, 28672):
        print(f"{r:7} {r * SLOTS:10.0f} {r * SLOTS * 17.5e6 / 2**30:5.1f} {saved(r):8.2f}")
    print(f"\n{'prompt':>8} {'rest':>6} {'today s':>8} {'saved s':>8} {'%':>5}")
    for n in (34000, 40000, 50000, 70000, 80000, 104059, 120000, 200000, 350000):
        r = n % USUAL
        s = saved(r) if r <= 28672 else 0
        print(f"{n:8} {r:6} {today(n):8.1f} {s:8.2f} {100 * s / today(n):5.1f}")
    print("\nall lengths in a range alike, by the longest rest that may join: share of the prompts that profit, and the mean saving over all of them")
    for lo, hi in ((32769, 65536), (65537, 131072), (131073, 393216)):
        for limit in (2048, 4096, 8192, 16384, 28672):
            ns = range(lo, hi + 1, 101)
            gain = [(saved(n % USUAL) if 0 < n % USUAL <= limit else 0, today(n)) for n in ns]
            print(f"{lo:7}-{hi:<7} up to {limit:6}: {100 * sum(g > 0 for g, _ in gain) / len(gain):4.0f}% of prompts, {100 * sum(g / t for g, t in gain) / len(gain):4.1f}% sooner")
