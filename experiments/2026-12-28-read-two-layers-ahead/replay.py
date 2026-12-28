"""usage: replay.py GUESSES.pkl OUT.json [CPUS]    Replays the recorded decode steps with other reads ahead.

One drive, one GPU, one CPU thread. A layer's routes are known at a time t; its missing experts are asked for then, first
matrices 1 and 3 of all of them, then matrix 2. The next layer's routes are known at
    max(t + resident(layer, rows), last matrix 1/3 + after13(rows) + a * missing, last matrix 2 + after2(rows)) + ...
with every constant taken from the recording. Reads leave the drive in the order they were issued, at one rate. Guessed
reads wait behind the missing experts, and at most 16 MiB of them are under way. Today they are only issued when the CPU
calls the reader ("calls"); "always" issues the next one as soon as there is room. The fit prompts choose the constants
and the limits of each policy, the test prompts give the numbers.
"""
import json, pickle, sys
from multiprocessing import Pool

import numpy as np

SRC, OUT = sys.argv[1:3]
CPUS = int(sys.argv[3]) if len(sys.argv) > 3 else 16
MIB = 1 << 20
P13, P2 = 11.33, 5.67  # MiB of an expert: matrices 1 and 3, matrix 2
N13, N2 = 12, 6
S13, S2 = P13 / N13, P2 / N2
data = pickle.load(open(SRC, "rb"))
steps, asked, named = data["steps"], data["asked"], data["guesses"]
nL = len(steps[0]["layers"])
ROLE13, ROLE2 = 1, 2


def prepare():
    """For each step that is followed by another of the same request: what the replay needs and what was measured."""
    out = []
    for i, (s, nxt) in enumerate(zip(steps[:-1], steps[1:])):
        if s["q"] != nxt["q"]:
            continue
        T = [x["routes_at"] for x in s["layers"]] + [nxt["layers"][0]["routes_at"]]
        if nxt["t"] - s["t"] > 1.0:
            continue
        view = {f: l for l, f in enumerate(s["files"][v] for v in s["main"])}
        ahead = [[] for _ in range(nL)]  # by the layer that asked
        ask, w13, w2, first = [None] * nL, [None] * nL, [None] * nL, None
        for kind, a, b, files, experts, flag in s["calls"]:
            l = int(np.searchsorted(T, a, "right")) - 1
            if not 0 <= l < nL:
                continue
            if kind == "ahead" and flag == 0:
                for f, e in zip(np.frombuffer(files, np.int32), np.frombuffer(experts, np.int32)):
                    if f in view and view[f] > l:
                        ahead[l].append((view[f], int(e)))
            elif kind == "ask" and (len(files) or flag):
                ask[l] = ask[l] or a
            elif kind == "wait" and ask[l] is not None:
                if w13[l] is None:
                    w13[l] = b
                elif w2[l] is None:
                    w2[l] = b
        cold = []
        for l, x in enumerate(s["layers"]):
            if l == 0:
                cold.append([int(e) for e in x["missing"]]); continue
            held = np.unpackbits(s["layers"][l - 1]["held"][0])[:384].astype(bool)
            cold.append([int(e) for e in x["used"] if not held[e]])
        out.append(dict(i=i, q=s["q"], test=asked[s["q"]]["test"], kind=asked[s["q"]]["name"], live=s["live"], T=np.array(T) * 1e3, ahead=ahead, cold=cold,
                        missing=[len(x["missing"]) for x in s["layers"]],
                        ask=[None if v is None else v * 1e3 for v in ask], w13=[None if v is None else v * 1e3 for v in w13], w2=[None if v is None else v * 1e3 for v in w2]))
    return out


def fit(use):
    """The constants, from the fit prompts' steps."""
    c = {}
    n_of = lambda s: min(s["live"], 8)
    rows = [(l, n_of(s), s["T"][l + 1] - s["T"][l]) for s in use for l in range(nL) if s["missing"][l] == 0]
    A = np.zeros((len(rows), nL + 1)); y = np.array([r[2] for r in rows])
    for k, (l, n, _) in enumerate(rows):
        A[k, l] = 1; A[k, nL] = n
    keep = np.ones(len(y), bool)
    for _ in range(4):  # least squares without the stragglers
        w = np.linalg.lstsq(A[keep].T @ A[keep] + 1e-3 * np.eye(nL + 1), A[keep].T @ y[keep], rcond=None)[0]
        r = y - A @ w; keep = np.abs(r) < 4 * np.median(np.abs(r)) + 0.05
    c["res_layer"], c["res_row"] = w[:nL].tolist(), float(w[nL])
    c["res_mean_miss"] = float(np.mean(y - A @ w))
    c["ask_delay"] = float(np.median([s["ask"][l] - s["T"][l] for s in use for l in range(nL) if s["ask"][l]]))
    # after the last matrix 2: what is left of the layer and the way to the next routes
    late = [(l, n_of(s), s["missing"][l], s["T"][l + 1] - s["w2"][l], s["T"][l + 1] - s["w13"][l], s["w2"][l] - s["w13"][l]) for s in use for l in range(nL) if s["w2"][l] and s["w13"][l]]
    L = np.array([v[0] for v in late]); n = np.array([v[1] for v in late], float); m = np.array([v[2] for v in late], float)
    d2, d13, gap = (np.array([v[k] for v in late]) for k in (3, 4, 5))
    res = np.array(c["res_layer"])
    B = np.stack([np.ones_like(n), n, m, res[L]], 1)
    def robust(B, y):
        keep = np.ones(len(y), bool)
        for _ in range(5):
            w = np.linalg.lstsq(B[keep], y[keep], rcond=None)[0]; r = y - B @ w; keep = np.abs(r) < 4 * np.median(np.abs(r)) + 0.05
        return w
    far = gap > np.median(gap)
    c["after2"] = robust(B[far], d2[far]).tolist()
    c["after13"] = robust(B[~far], d13[~far]).tolist()
    # the drive: time from asking to the last matrix 1/3, when nothing was guessed
    q = [(len(s["cold"][l]), s["w13"][l] - s["ask"][l], s["w2"][l] - s["ask"][l]) for s in use for l in range(nL)
         if s["w2"][l] and s["ask"][l] and len(s["cold"][l]) == s["missing"][l] and s["missing"][l] >= 2 and not (l and s["ahead"][l - 1])]
    k = np.array([v[0] for v in q], float); t13 = np.array([v[1] for v in q]); t2 = np.array([v[2] for v in q])
    w13 = robust(np.stack([np.ones_like(k), k], 1), t13); wall = robust(np.stack([np.ones_like(k), k], 1), t2)
    c["mib_per_ms"] = float((P13 + P2) / wall[1]); c["mib_per_ms_13"] = float(P13 / w13[1]); c["latency"] = float(max(0.05, wall[0])); c["latency13"] = float(w13[0])
    c["drive_samples"] = len(q)
    c["tail"] = {}
    return c


class Drive:
    __slots__ = ("free", "rate", "lat", "queue", "flying", "busy13", "busy2", "always", "window", "mib", "knee")

    def __init__(self, rate, lat, always, window):
        self.free = -1e9; self.rate = rate; self.lat = lat; self.queue = []; self.flying = []; self.busy13 = self.busy2 = -1e9
        self.always = always; self.window = window; self.mib = 0.0; self.knee = 24.0

    def issue(self, now, size):
        self.free = max(self.free, now + self.lat) + size / self.rate; self.mib += size
        return self.free

    def pump(self, now, until):
        """Issue guessed reads from now on, up to the window; go on until ``until`` if somebody is there to do it."""
        t = max(now, self.busy13)
        if t > until:
            return
        while self.queue:
            fl = self.flying = [f for f in self.flying if f > t]
            room = len(fl) < self.window and (t >= self.busy2 or self.free - t < self.knee / self.rate)
            if not room:
                nxt = min([fl[-self.window]] if len(fl) >= self.window else [self.free - self.knee / self.rate + 1e-6])
                if nxt > until or nxt <= t:
                    return
                t = nxt; continue
            g = self.queue[0]
            size = S13 if g[2] < N13 else S2
            f = self.issue(t, size); fl.append(f); g[2] += 1
            if g[2] == N13: g[3] = f
            elif g[2] == N13 + N2:
                g[4] = f; self.queue.pop(0)


def replay(s, c, policy, trace=None):
    """The step's time in ms from the first layer's routes to the next step's, with the last part as recorded."""
    d = Drive(c["rate"], c["lat"], policy["pump"] == "always", policy.get("window", 16))
    n = min(s["live"], 8); t = 0.0; have = {}; ready = late = wrong = asked_n = 0; miss_cost = policy.get("extra_missing", 0.0)
    until_calls = -1e9
    for l in range(nL):
        cpu = t + c["ask_delay"]
        cold = s["cold"][l]
        if l == 0 and miss_cost:
            pass
        need13, need2, f13, f2, waiting = [], [], [], [], 0
        for e in cold:
            g = have.get((l, e))
            if g is not None and g[2] == N13 + N2 and g[4] <= t:
                ready += 1; continue
            waiting += 1
            if g is None:
                need13.append((e, N13)); need2.append((e, N2))
            else:
                late += 1; g[5] = True
                if g[2] < N13: need13.append((e, N13 - g[2])); need2.append((e, N2))
                else:
                    f13.append(g[3])
                    if g[2] < N13 + N2: need2.append((e, N13 + N2 - g[2]))
                    else: f2.append(g[4])
        cs = set(cold)
        gone = [g for g in d.queue if g[0] == l]
        if gone:
            d.queue = [g for g in d.queue if g[0] != l]
        for e, k in need13:
            for _ in range(k): f = d.issue(cpu, S13)
            f13.append(f)
        if need13: d.busy13 = d.free
        for e, k in need2:
            for _ in range(k): f = d.issue(cpu, S2)
            f2.append(f)
        if need2: d.busy2 = d.free
        # guesses made here
        new = []
        for T, e, p in policy["guess"](s, l, bool(waiting), len(d.queue)):
            if (T, e) not in have:
                g = [T, e, 0, 0.0, 0.0, False, p]; have[T, e] = g; new.append(g); asked_n += 1
        if new:
            d.queue = sorted(d.queue + new, key=lambda g: (g[0], -g[6]))
        a13 = max(f13) if f13 else None; a2 = max(f2) if f2 else None
        res = c["res_layer"][l] + c["res_row"] * n + c["res_mean_miss"] + policy.get("gpu", 0.0)
        end = t + res
        if waiting:
            w13, w2 = c["after13"], c["after2"]
            k = waiting
            x13 = w13[0] + w13[1] * n + w13[2] * k + w13[3] * c["res_layer"][l]
            x2 = w2[0] + w2[1] * n + w2[2] * k + w2[3] * c["res_layer"][l]
            if policy.get("each"):  # an expert's own work starts when it is there, not when the last one is
                per = max(0.0, w13[2])
                left = sorted(f13); fin = max(v + per * (len(left) - j) for j, v in enumerate(left)) if left else 0.0
                end = max(end, fin + x13 - per * k, a2 + x2)
            else:
                end = max(end, a13 + x13, a2 + x2)
            end += c["over"]
        if d.always:
            d.pump(cpu, end)
        else:
            d.pump(cpu, cpu)
            if waiting:
                d.pump(max(a13, cpu), max(a2, a13, cpu))  # the wait for matrix 2 keeps issuing
        if trace is not None: trace.append(end - t)
        t = end
    used = {(l, e) for l in range(nL) for e in s["cold"][l]}
    wrong = sum(1 for k in have if k not in used)
    return t + miss_cost * c["per_missing"], ready, late, wrong, asked_n, d.mib


def guess_today(s, l, behind, queued):
    return [(T, e, 0.75) for T, e in s["ahead"][l]]


def make_guess(guesser, far, limit, most, near=None):
    """Today's guesses for the next layer (or ``near``: that guesser's at the same limit), and ``far`` layers ahead."""
    def g(s, l, behind, queued):
        out = guess_today(s, l, behind, queued) if near is None else []
        left = most - queued
        for d in ([1] if near else []) + list(far):
            T = l + d
            if T >= nL or left <= 0:
                continue
            e, p = named[near if d == 1 else guesser][d][T]
            for a, b in zip(e[s["i"]].tolist(), p[s["i"]].tolist()):
                if b < limit or left <= 0:
                    break
                out.append((T, a, b)); left -= 1
        return out
    return g


def make_perfect(far):
    def g(s, l, behind, queued):
        return [(l + d, e, 1.0) for d in range(1, far + 1) if l + d < nL for e in s["cold"][l + d]]
    return g


def build(p):
    p = dict(p)
    k = p.pop("kind")
    p["guess"] = guess_today if k == "today" else make_perfect(p["far"]) if k == "perfect" else make_guess(p["guesser"], p["far"], p["limit"], p["most"], p.get("near"))
    return p


def job(a):
    which, p, c = a
    pol = build(p); r = [replay(s, c, pol) for s in work if s["test"] == which]
    return np.array(r)


work = prepare()


def main():
    train, test = [s for s in work if not s["test"]], [s for s in work if s["test"]]
    c = fit(train); c.update(rate=c["mib_per_ms"], lat=c["latency"], over=0.0, per_missing=1.12)
    real = lambda S: np.array([s["T"][-1] - s["T"][0] for s in S])
    tail = lambda S: np.array([s["T"][-1] - s["T"][-1] for s in S])
    print("steps", len(train), "fit", len(test), "test;", "constants", json.dumps({k: (np.round(v, 3).tolist() if not isinstance(v, dict) else v) for k, v in c.items()}))
    today = dict(kind="today", pump="calls")
    r = np.array([replay(s, c, build(today)) for s in train]); y = real(train)
    print(f"before the last constant: fit prompts replayed {r[:, 0].mean():.1f} ms, measured {y.mean():.1f}")
    waits = np.mean([sum(1 for m in s["missing"] if m) for s in train])
    c["over"] = float((y.mean() - r[:, 0].mean()) / waits)  # one constant per layer that waits, from the fit prompts only
    report = dict(constants=c, rows=[])
    with Pool(CPUS) as pool:
        def run(name, p, extra_note=""):
            z = pool.map(job, [(True, p, c)])[0]
            report["rows"].append(dict(name=name, policy={k: v for k, v in p.items()}, ms=float(z[:, 0].mean()), ready=float(z[:, 1].mean()), late=float(z[:, 2].mean()), wrong=float(z[:, 3].mean()), asked=float(z[:, 4].mean()), mib=float(z[:, 5].mean()),
                                       prose=float(z[[s["kind"] == "prose" for s in test], 0].mean()), code=float(z[[s["kind"] == "code" for s in test], 0].mean())))
            return z
        y = real(test); z = run("today", today); base = z[:, 0].mean()
        per_req = {}
        for s, a, b in zip(test, z[:, 0], y): per_req.setdefault(s["q"], []).append((a, b))
        report["check"] = dict(measured=float(y.mean()), replayed=float(base), error=float(base / y.mean() - 1), corr=float(np.corrcoef(z[:, 0], y)[0, 1]), median_abs_error=float(np.median(np.abs(z[:, 0] / y - 1))),
                               by_request=[round(float(np.mean([v[0] for v in q]) / np.mean([v[1] for v in q]) - 1), 3) for q in per_req.values()],
                               prose=[float(v[[s["kind"] == "prose" for s in test]].mean()) for v in (y, z[:, 0])], code=[float(v[[s["kind"] == "code" for s in test]].mean()) for v in (y, z[:, 0])],
                               ready_measured=float(np.mean([sum(len(a) for a in s["cold"]) - sum(s["missing"]) for s in test])), cold=float(np.mean([sum(len(a) for a in s["cold"]) for s in test])))
        print("check on the test prompts", json.dumps(report["check"]))
        run("no guesses at all", dict(kind="perfect", far=0, pump="calls"))
        run("today, each expert as it arrives", dict(today, each=True))
        run("today, reads issued at any time", dict(kind="today", pump="always"))
        run("today, both", dict(kind="today", pump="always", each=True))
        for pump in ("calls", "always"):
            for far in (1, 2, 3):
                run(f"perfect to distance {far}, {pump}", dict(kind="perfect", far=far, pump=pump))
        # limits chosen on the fit prompts
        GPU = 0.03  # ms a layer for each further router
        for pump in ("calls", "always"):
            for label, far, near in (("distance 2", (2,), False), ("distances 2 and 3", (2, 3), False), ("distance 1 again", (), True), ("distances 1 and 2", (2,), True), ("distances 1, 2 and 3", (2, 3), True)):
                for guesser in ("a", "b", "c", "cb"):
                    grid = [dict(kind="guess", guesser=guesser, far=far, near=guesser if near else None, limit=lim, most=most, pump=pump, gpu=GPU * len(far)) for lim in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8) for most in (4, 8, 16)]
                    zs = pool.map(job, [(False, p, c) for p in grid])
                    wrong_now = 0
                    cost = [z[:, 0].mean() + SLOT * z[:, 3].mean() * c["per_missing"] for z in zs]
                    p = grid[int(np.argmin(cost))]
                    z = run(f"{label}, {guesser}, {pump}", p)
    for q in report["rows"]:
        q["ms"] += SLOT * q["wrong"] * c["per_missing"]; q["shorter"] = 1 - q["ms"] / (base + SLOT * report["rows"][0]["wrong"] * c["per_missing"])
        print(f"{q['name']:44s} {q['ms']:7.1f} ms {100 * q['shorter']:5.1f}% shorter  ready {q['ready']:5.1f} late {q['late']:5.1f} wrong {q['wrong']:5.1f}  {q['mib']:6.0f} MiB", {k: v for k, v in q["policy"].items() if k in ("limit", "most")})
    json.dump(report, open(OUT, "w"), indent=1)


SLOT = 0.02  # missing experts a step that one slot more would save (see slot_price in the README)
if __name__ == "__main__":
    main()
