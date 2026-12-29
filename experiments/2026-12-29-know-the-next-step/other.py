"""usage: other.py MIX.pkl...    The rule for several requests on recordings that chose none of its numbers: whole boots, prompts and answers in their order, on one and on two Sparks (5,869 and 10,240 slots).
MIX.pkl: per group of questions its name, how many were asked at once, and the routes of every step (mix.py of 2026-12-29-prompt-victims-last-step). A step's rows are split evenly among its requests. Only experts are counted, no times."""
import collections, pickle, sys
from walk import *
import sim
from multiprocessing import get_context

def requests(st, group): return max(1, st["reqs"] or group["n"])
def walk_boot(groups, slots, own, floor, share):
    pool = new_pool(slots, HOT); rd = new_reads(slots); prot, seen, miss = np.zeros(slots, np.uint8), np.zeros(E, np.uint8), np.empty(6 * 8192, np.int64); prompts = Prompts(pool, rd, slots, hold_own=share); out = []; pool[18][10] = 1 / 6
    for g in groups:
        pool[8][:] = 1; pool[23][:] = 0; pool[14][:] = -1; pool[17][:] = 0; before = after = steps = 0
        for i, st in enumerate(g["steps"]):
            q = requests(st, g); several = own and q > 1; pool[18][:3] = (.5, 24., 0.) if several else (0., 32., 1.); pool[18][7] = floor if several else 0.; pool[22][0] += 1; m = 0
            for l in sorted(st["ids"]):
                if l >= L: continue
                ids = st["ids"][l].astype(np.int64)
                if ids.ndim == 1 or len(ids) > 64:  # a prompt that runs as such
                    x = np.unique(ids[ids >= 0]); m += (pool[0][l, x] < 0).sum(); prefill_layer(pool, l, x); prompts.count(l, x); pool[15][l] = 1 << 60; continue
                ids = np.ascontiguousarray(ids[ids[:, 0] >= 0]); n = len(ids)
                if not n: continue
                k = min(q, n, SEATS); ends = np.array([n * (j + 1) // k for j in range(k)]); prot[:] = 0
                m += layer_pool(pool, rd, l, ids, np.full(n, L), prot, seen, miss, ends, np.arange(k))
                if i == 0: pool[15][l] = 1 << 60; prompts.count(l, ids)
            if i == 0: before = m
            else: after += m; steps += 1
        out.append((before, after, steps))
    return np.array(out, float)
def job(a): name, run, slots, rule = a; return a, walk_boot(pickle.load(open(run, "rb")), slots, *rule)
if __name__ == "__main__":
    RULES = {"today": (False, 0., .9), "own uses": (True, 0., .9)} | {f"at least {f} from {s}": (True, f, s) for f, s in ((.3, .9), (.2, .9), (.5, .9), (1., .9), (.3, .8), (.3, .95))}
    jobs = [(n, run, slots, r) for run in sys.argv[1:] for slots in (5869, 10240) for n, r in RULES.items()]
    with get_context("fork").Pool(int(os.environ.get("WORKERS", 10))) as w: got = {a[:3]: x for a, x in w.imap_unordered(job, jobs)}
    for run in sys.argv[1:]:
        G = pickle.load(open(run, "rb")); kind = np.array([{1: "one", 4: "four", 8: "eight"}[g["n"]] + (" copies" if "copy" in g["name"] else "") for g in G]); after4 = np.array([i > 0 and G[i - 1]["n"] > 1 for i in range(len(G))])
        for slots in (5869, 10240):
            print(f"\n{run.split('/')[-2]}, {slots} slots: experts not in memory in a group's first step, and in each later one")
            for n in RULES:
                x = got[n, run, slots]; b = got["today", run, slots]; line = []
                for tag, w in [(k, kind == k) for k in ("four", "eight", "one")] + [("the question after several", after4)]: line.append(f"{tag} {x[w, 0].mean():6.0f} ({100 * (x[w, 0].sum() / b[w, 0].sum() - 1):+5.1f}%) {x[w, 1].sum() / x[w, 2].sum():6.1f} ({100 * (x[w, 1].sum() / b[w, 1].sum() - 1):+5.1f}%)")
                print(f"  {n:24s}" + " | ".join(line), flush=True)
