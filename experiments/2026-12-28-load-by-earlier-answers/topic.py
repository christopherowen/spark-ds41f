"""Load, in the drive's idle time while an answer runs, the experts that earlier answers like it used. Real pool, recorded routes.
usage: topic.py RUNS"""
import sys, numpy as np
from multiprocessing import get_context
import pool as P
A = P.load(sys.argv[1], "natural"); L, E = P.LAYERS, P.E; H = 48
SLOTS = int(np.median([s["held"] for a in A for s in a["steps"]]))
def use(routes):
    u = np.zeros((L, E), bool)
    for l in range(L): r = routes[l]; u[l, r[r >= 0]] = True
    return u
STEPS = [[use(s["routes"][:, :s["live"]]) for s in a["steps"]] for a in A]
def prompt_use(a):
    u = np.zeros((L, E), bool)
    for l, ids in a["prefill"]: u[l, ids] = True
    if a["prompt"] is not None: u |= use(a["prompt"])
    return u
PROMPT = [prompt_use(a) for a in A]
WINDOW = []   # share of windows of H steps of an answer that use an expert
for st in STEPS:
    x = np.array(st) if st else np.zeros((1, L, E), bool); n = max(1, len(x) // H + (len(x) % H > H // 2))
    WINDOW.append(np.mean([x[k*H:(k+1)*H].any(0) for k in range(n)], 0))
RATE = [np.mean(st, 0) if st else np.zeros((L, E)) for st in STEPS]
def walk(job):
    mode, per, new, keep, sharp = job
    pool = P.new_pool(SLOTS); out = []
    for i, a in enumerate(A):
        P.prompt(pool, a); last = None; t = np.zeros(6); seen = np.zeros((L, E)); past = [j for j in range(i) if STEPS[j]]
        mean = np.mean([RATE[j] for j in past], 0) if past else None; early = np.zeros(3)
        for k, s in enumerate(a["steps"][:-1]):
            if last: P.rejected(pool, *last)
            m = sum(map(len, P.step(pool, s["routes"][:, :s["live"]]))); last = s["live"], a["steps"][k+1]["at"] - s["at"]; seen += STEPS[i][k]
            t[:3] += 1, s["live"], m
            if mode != "none" and len(past) >= 2:
                if k % 4 == 0:   # which earlier answers look like this one, by what it has used so far
                    if mode == "oracle": p = np.array(STEPS[i][k+1:k+1+H]).any(0).astype(float) if k+1 < len(STEPS[i]) else np.zeros((L, E))
                    else:
                        now = (seen + 2*PROMPT[i]) / (k + 3); c = (now - mean).ravel(); w = []
                        for j in past: d = (RATE[j] - mean).ravel(); w.append(c @ d / (np.linalg.norm(c)*np.linalg.norm(d) + 1e-9))
                        w = np.exp(sharp*np.array(w)) if mode == "like" else np.ones(len(past)); w /= w.sum(); p = np.tensordot(w, np.array([WINDOW[j] for j in past]), 1)
                where = np.stack([v.expert_to_slot_np[:E] for v in pool.views[:L]]); q = np.where(where < 0, p, 0); c = np.argwhere(q >= new)
                c = c[np.argsort(-q[c[:, 0], c[:, 1]])][:per]
                if len(c):
                    guard = where[(p >= keep) & (where >= 0)]; keepset = set(guard.tolist()); fut = np.array(STEPS[i][k+1:k+1+H]).any(0) if k+1 < len(STEPS[i]) else np.zeros((L, E), bool)
                    for l in np.unique(c[:, 0]):
                        e = c[c[:, 0] == l, 1]; pool.allocate_slots(int(l), e.tolist(), protected_slots=keepset, stream_synced=True, tick=pool.call_counter); t[3] += len(e); t[4] += fut[l, e].sum()
        pool._step_heat_journal.clear(); out.append(t)
    pool.close(); return np.array(out)
if __name__ == "__main__":
    (fixed, row, each), mean = P.step_time(A); kinds = [a["name"] for a in A]
    J = [("none", 0, 0, 0, 0)] + [("oracle", n, .5, .5, 0) for n in (8, 24)] + [("all", n, .5, .5, 0) for n in (8, 24)] + [("like", n, new, keep, s) for n in (8, 24) for new, keep in ((.4, .3), (.5, .3), (.7, .4)) for s in (4, 12)]
    with get_context("fork").Pool(17) as w: R = w.map(walk, J, chunksize=1)
    half = [i for i in range(len(A)) if i >= len(A)//2 and kinds[i] != "warm"]; part = dict(prose=[i for i in half if kinds[i] == "prose"], code=[i for i in half if kinds[i] == "code"])
    print(SLOTS, "slots", {k: len(v) for k, v in part.items()})
    for j, r in zip(J, R):
        s = "%-34s" % str(j)
        for k, ix in part.items():
            t, b = r[ix].sum(0), R[0][ix].sum(0); n = b[0]; ms = lambda v: fixed + (row*v[1] + .968*v[2] + .25*v[3])/n
            s += f" | {k}: missing {t[2]/n:5.1f}, loaded {t[3]/n:4.1f} a step, {100*t[4]/max(1,t[3]):3.0f}% used in {H} steps, step {100*(ms(t)/ms(b)-1):+5.1f}%"
        print(s)
