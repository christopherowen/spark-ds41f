"""Long prompts on one Spark: chunks in turn (group 1), or a group of chunks through each layer before
the next one (negative group). Positive groups go through layers 0-9 and then 10-19, as in chunks.py.

GPU: every layer visit takes gpu/20 s, spread over its experts, those in memory first. Drive: one
queue in the order of use. Which experts leave is chosen with full knowledge (Belady), so both
schedules get their best case; `lead` slots are kept for reads that are under way.
"""
import heapq, sys, random
from concurrent.futures import ProcessPoolExecutor
E, L, USED, GB = 384, 20, 365, 0.01907
STATE = 32768 * 51296 / 17.0 / 2**20  # slots that one held 32K chunk takes

def visits(chunks, group):
    if group < 0:  # layer by layer: the whole group through a layer before the next layer
        return [(c, l) for g in range(0, chunks, -group) for l in range(L) for c in range(g, min(chunks, g - group))]
    out = []
    for g in range(0, chunks, group):
        part = range(g, min(chunks, g + group))
        halves = [range(L)] if group == 1 else [range(L // 2), range(L // 2, L)]
        for half in halves:
            for c in part:
                out += [(c, l) for l in half]
    return out

def run(chunks, group, gpu, drive, slots, lead):
    rng = random.Random(1)
    cap = int(slots - (STATE * abs(group) if group != 1 else 0) - lead)
    vs = visits(chunks, group)
    seq, start = [], []
    for c, l in vs:
        ex = rng.sample(range(E), USED); start.append(len(seq)); seq += [l * E + e for e in ex]
    start.append(len(seq))
    INF = 1 << 60
    nxt, last = [INF] * len(seq), {}
    for i in range(len(seq) - 1, -1, -1):
        nxt[i] = last.get(seq[i], INF); last[seq[i]] = i
    res, heap = {}, []           # expert -> next use
    used_at = {}                 # expert -> time of its last use
    g_item = gpu / L / USED
    t, disk, nread, releases = 0.0, 0.0, 0, []
    done_chunk = {}
    for v, (c, l) in enumerate(vs):
        idx = range(start[v], start[v + 1])
        hits = [i for i in idx if seq[i] in res]; hs = {seq[i] for i in hits}
        miss = [i for i in idx if seq[i] not in hs]
        for i in hits: res[seq[i]] = -1       # in use now, not a victim
        for i in hits: t += g_item
        for i in hits:
            used_at[seq[i]] = t; res[seq[i]] = nxt[i]; heapq.heappush(heap, (-nxt[i], seq[i]))
        for i in miss:
            free = 0.0
            if len(res) >= cap:
                while True:
                    n, x = heapq.heappop(heap)
                    if res.get(x) == -n: break
                del res[x]; free = used_at[x]
            releases.append(free)
            j = len(releases) - 1 - lead
            can = releases[j] if j >= 0 else 0.0
            disk = max(disk, can) + GB / drive; nread += 1
            t = max(t, disk) + g_item
            used_at[seq[i]] = t; res[seq[i]] = nxt[i]; heapq.heappush(heap, (-nxt[i], seq[i]))
        done_chunk[c] = t
    return t, nread * GB, done_chunk

def best(a):
    chunks, group, gpu, drive, slots = a
    r = min((run(chunks, group, gpu, drive, slots, lead)[0], lead) for lead in (60, 200, 400, 700))
    T, gb, d = run(chunks, group, gpu, drive, slots, r[1])
    half = chunks // 2
    return a, T, gb, (d[chunks - 1] - d[half - 1]) / (chunks - half), r[1]

if __name__ == '__main__':
    G = (1, -2, -3, -4)
    jobs = [(N, g, gpu, dr, 4946) for N in (4, 24) for gpu in (8.0, 8.6, 9.2) for dr in (8.7, 10.0) for g in G]
    with ProcessPoolExecutor(8) as p: out = {o[0]: o for o in p.map(best, jobs)}
    for N in (4, 24):
        print(f'{N} chunks of 32K, cold: whole time (faster by), GB read a chunk')
        for gpu in (8.0, 8.6, 9.2):
            for dr in (8.7, 10.0):
                b = out[(N, 1, gpu, dr, 4946)][1]
                print(f'  GPU {gpu} s, drive {dr}:', '  '.join(f'{abs(g)}: {out[(N, g, gpu, dr, 4946)][1]:.1f} s ({100 * (b / out[(N, g, gpu, dr, 4946)][1] - 1):+.0f}%) {out[(N, g, gpu, dr, 4946)][2] / N:.0f} GB' for g in G))
