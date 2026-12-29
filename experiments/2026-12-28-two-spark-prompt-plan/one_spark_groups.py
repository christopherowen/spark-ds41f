"""Expert loads of a long prompt on one Spark (32K chunks, layers 0-19), best possible eviction, by schedule."""
import heapq, random
E, L = 384, 20
def order(chunks, group, seg):
    return [(c, l) for g in range(0, chunks, group) for s in range(0, L, seg) for c in range(g, min(chunks, g + group)) for l in range(s, min(L, s + seg))]
def loads(chunks, group, seg, cap, used, core):
    rng = random.Random(1); sets = {}
    for l in range(L):
        always = rng.sample(range(E), core); rest = [e for e in range(E) if e not in set(always)]
        for c in range(chunks): sets[c, l] = always + rng.sample(rest, used - core)
    vs = order(chunks, group, seg); seq = [l * E + e for c, l in vs for e in sets[c, l]]
    nxt, last = [1 << 60] * len(seq), {}
    for i in range(len(seq) - 1, -1, -1): nxt[i] = last.get(seq[i], 1 << 60); last[seq[i]] = i
    res, heap, n = {}, [], 0
    for i, x in enumerate(seq):
        if x not in res:
            n += 1
            while len(res) >= cap:
                k, y = heapq.heappop(heap)
                if res.get(y) == -k: del res[y]
        res[x] = nxt[i]; heapq.heappush(heap, (-nxt[i], x))
    return n
S = 5114
for used, core in ((365, 340), (384, 384)):
    print("experts a layer uses in a chunk:", used)
    for chunks in (3, 15, 31):
        a = loads(chunks, 1, 20, S, used, core); row = [f"today {a}"]
        for name, g, seg, held in (("2 by layer", 2, 1, 1), ("4 by layer", 4, 1, 3), ("8 by layer", 8, 1, 7), ("8 by 3 layers", 8, 3, 7)):
            cap = S - held * 133          # one more held chunk: 1.57 GiB state + 0.64 GiB window records
            if g <= chunks + 1: b = loads(chunks, g, seg, cap, used, core); row.append(f"{name} {b} ({100 * (b / a - 1):+.0f}%)")
        print(f"  {chunks:2d} chunks:", " | ".join(row))
