"""estimate.py: what an attention pair chosen by live rows brings per decode step, from recorded live rows, layer timings and step times.

Per request 1 to 6 rows are live, drawn from the distribution recorded with one request on one Spark (2026-12-26-draft-row-price, 2,231 steps), tilted to
the mean that the reference run has for the shape and the number of requests (releases 1209 and 1221; six requests: between four and eight). Layer times, us, by live rows a request, linear between: `scan` is served now,
`split` the splitting kernel (2026-12-28-kernel-limits-next, cold). Where most rows are live the splitting kernel loses; there its value is only a bound."""
import math
base = [542, 586, 393, 275, 162, 273]
def tilt(mean):
    lo, hi = -5., 5.
    for _ in range(60):
        k = (lo + hi) / 2; p = [b * math.exp(k * i) for i, b in enumerate(base)]; s = sum(p); p = [x / s for x in p]
        lo, hi = (k, hi) if sum(x * (i + 1) for i, x in enumerate(p)) < mean else (lo, k)
    return p
def at(t, live): i = min(int(live), 5); return t[i - 1] + (live - i) * (t[i] - t[i - 1])
T = {(64, 12): ([33.6, 35.2, 36.7, 38.3, 39.5, 41.2], [18.5, 22.6, 34.1, 38.2, 44, 50]),
     (32, 24): ([34.4, 36.9, 38.9, 41.2, 42.5, 44.4], [20.0, 24.6, 35.6, 39.8, 46, 50]),
     (24, 48): ([43.3, 46.2, 49.5, 52.3, 56.2, 58.6], [25.1, 37.1, 55, 65, 72, 80]),
     (16, 36): ([34.3, 37.2, 39.5, 41.6, 43.4, 44.9], [22.9, 27.6, 30.8, 39.7, 47, 55]),
     (16, 48): ([35.7, 39.0, 41.4, 43.9, 46.3, 48.0], [25.0, 30.2, 39.6, 50, 58, 66])}
cases = [("one Spark, 2 requests, prose", 64, 12, 2, 2.76, 119.6), ("one Spark, 2 requests, code", 64, 12, 2, 3.16, 144.4),
         ("two Sparks, 4 requests, prose", 32, 24, 4, 2.42, 55.7), ("two Sparks, 4 requests, code", 32, 24, 4, 2.69, 56.3),
         ("three Sparks, 8 requests, prose", 24, 48, 8, 2.59, 35.8), ("three Sparks, 8 requests, code", 24, 48, 8, 3.16, 38.8),
         ("four Sparks, 6 requests, prose", 16, 36, 6, 2.97, 28.5), ("four Sparks, 6 requests, code", 16, 36, 6, 5.21, 38.2),
         ("four Sparks, 8 requests, prose", 16, 48, 8, 3.03, 31.0), ("four Sparks, 8 requests, code", 16, 48, 8, 5.20, 41.3)]
idle = 1.5
print(f"{'case':32s} {'live':>5s} {'steps where it splits':>22s} | without any cost: us a layer, ms a step, % | with {idle} us for the idle launch")
for name, heads, rows, n, mean, step in cases:
    p, q = tilt(mean), [1.0]
    for _ in range(n): q = [sum(q[j] * p[i - j] for j in range(max(0, i - 5), min(len(q), i + 1))) for i in range(len(q) + 5)]
    scan, split = T[heads, rows]; best = real = share = 0.0
    for i, w in enumerate(q):
        a, b = at(scan, (i + n) / n), at(split, (i + n) / n)
        best += w * max(0, a - b); win = b + idle < a; share += w * win; real += w * ((a - b if win else 0) - idle)
    print(f"{name:32s} {mean:5.2f} {share*100:21.0f}% | {best:5.1f} us {best*.038:6.3f} ms {best*3.8/step:5.2f}% | {real:5.1f} us {real*.038:6.3f} ms {real*3.8/step:5.2f}%")
