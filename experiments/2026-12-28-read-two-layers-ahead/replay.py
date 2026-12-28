"""usage: replay.py GUESSES.pkl OUT.json [CPUS]    Replays the recorded decode steps with other reads ahead.

One drive, one GPU, one CPU thread. A layer's routes are known at a time t; its missing experts are asked for then, first
matrices 1 and 3 of all of them ("W13"), then matrix 2 ("W2"). The next layer's routes are known at
    max(t + resident(layer, rows), last W13 + after13(rows, missing), last W2 + after2(rows, missing))
with every constant taken from the recording. Reads leave the drive in the order they were issued, at one rate (drive.py:
less with under six reads under way). Guessed reads wait behind the missing experts, and at most ``window`` MiB of them
are with the drive. Today they are only issued when the CPU calls the reader ("calls"), which it also does when a layer's routes are known and its missing experts not yet asked for
("hush" leaves that call out); "always" issues the next one as
soon as there is room while the CPU waits, for reads or for the next routes, but not while it launches work. The fit prompts choose the constants and the limits of each policy, the test prompts give the
numbers.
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
    rows = [(l, n_of(s), s["T"][l + 1] - s["T"][l], len(s["ahead"][l])) for s in use for l in range(nL) if s["missing"][l] == 0]
    A = np.zeros((len(rows), nL + 3)); y = np.array([r[2] for r in rows])
    for k, (l, n, _, g) in enumerate(rows):
        A[k, l] = 1; A[k, nL] = n; A[k, nL + 1] = g > 0; A[k, nL + 2] = max(0, g - 1)
    keep = np.ones(len(y), bool)
    for _ in range(4):  # least squares without the stragglers
        w = np.linalg.lstsq(A[keep].T @ A[keep] + 1e-3 * np.eye(nL + 3), A[keep].T @ y[keep], rcond=None)[0]
        r = y - A @ w; keep = np.abs(r) < 4 * np.median(np.abs(r)) + 0.05
    c["res_layer"], c["res_row"] = w[:nL].tolist(), float(w[nL])
    c["res_mean_miss"] = float(np.mean(y - A @ w))
    c["send"], c["send_more"] = float(w[nL + 1]), float(w[nL + 2])  # guesses are sent before the layer's work is launched
    cpu = np.array([(len(s["ahead"][l]), steps[s["i"]]["layers"][l + 1]["entry"] * 1e3 - s["T"][l], s["T"][l + 1] - steps[s["i"]]["layers"][l + 1]["entry"] * 1e3) for s in use for l in range(nL - 1) if s["missing"][l] == 0])
    print("layers with nothing missing, by guesses sent: count, ms until the CPU reaches the next layer, ms it then waits for the GPU", {k: (int((cpu[:, 0] == k).sum()), *np.round(np.median(cpu[cpu[:, 0] == k, 1:], 0), 3).tolist()) for k in (0, 1, 2, 3)})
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
    launch = [steps[s["i"]]["layers"][l + 1]["entry"] * 1e3 - (s["w2"][l] or s["T"][l] + c["ask_delay"]) for s in use for l in range(nL - 1)]
    c["launch"] = float(np.median(launch)); c["launch_p90"] = float(np.quantile(launch, 0.9))
    c["tail"] = {}
    return c


EFF = {1: 0.35, 2: 0.6, 3: 0.735, 4: 0.89, 5: 0.94, 6: 0.975}  # of the full rate, by reads under way (drive.py)
GLAT = 0.18  # ms from issuing one read to its first bytes, with nothing else under way (drive.py)
# a guess: [layer, expert, pieces issued, W13 there, W2 there, needed, chance, number, when each piece arrives]
ORDER = {"nearest": lambda g: (g[0], -g[6], g[7]), "first come": lambda g: g[7], "w13 first": lambda g: (g[0], g[2] >= N13, -g[6], g[7])}


class Drive:
    __slots__ = ("free", "rate", "lat", "queue", "flying", "busy13", "busy2", "always", "window", "mib", "knee", "key", "eff")

    def __init__(self, rate, lat, always, window, order):
        self.free = -1e9; self.rate = rate; self.lat = lat; self.queue = []; self.flying = []; self.busy13 = self.busy2 = -1e9
        self.always = always; self.window = window; self.mib = 0.0; self.knee = 24.0; self.key = ORDER[order]; self.eff = EFF.get(window, 1.0)

    def issue(self, now, size):
        self.free = max(self.free, now + self.lat) + size / self.rate; self.mib += size
        return self.free

    def send(self, g, t, alone):
        size = S13 if g[2] < N13 else S2
        if alone:
            self.free = max(self.free, t + GLAT) + size / (self.rate * self.eff); self.mib += size; f = self.free
        else:
            f = self.issue(t, size)
        g[2] += 1; g[8].append(f)
        if g[2] == N13: g[3] = f
        elif g[2] == N13 + N2: g[4] = f
        return f

    def pump(self, now, until):
        """Issue guessed reads from now on, up to the window; go on until ``until`` if somebody is there to do it."""
        t = max(now, self.busy13); g = None
        if t > until:
            return
        while self.queue:
            fl = self.flying = [f for f in self.flying if f > t]
            if len(fl) >= self.window:
                nxt = fl[-self.window]
            elif t < self.busy2 and self.free - t >= self.knee / self.rate:
                nxt = self.free - self.knee / self.rate + 1e-6
            else:
                if g is None: g = min(self.queue, key=self.key)
                fl.append(self.send(g, t, t >= self.busy2))
                if g[2] == N13 + N2: self.queue.remove(g); g = None
                elif g[2] == N13: g = None
                continue
            if nxt > until or nxt <= t:
                return
            t = nxt


def replay(s, c, policy):
    """The step's time in ms from the first layer's routes to the next step's, and what became of the guesses."""
    d = Drive(c["rate"], c["lat"], policy["pump"] == "always", policy.get("window", 16), policy.get("order", "nearest"))
    n = min(s["live"], 8); t = 0.0; have = {}; ready = late = number = 0; early = behind = 0.0
    for l in range(nL):
        cpu = t + c["ask_delay"]; cold = s["cold"][l]
        need13, need2, f13, f2, waiting = [], [], [], [], 0
        if policy.get("order") == "first come" and policy.get("strict") and cold:  # needed reads wait their turn too
            for g in sorted(d.queue, key=d.key):
                if g[0] != l:
                    while g[2] < N13 + N2: d.send(g, cpu, False)
            d.queue = [g for g in d.queue if g[2] < N13 + N2]
        if not d.always and not policy.get("hush"):
            d.pump(t + 0.05, t + 0.05)  # poll_completed_bg sends more guesses here, before anybody looked at the routes
        lead = max(0.0, d.free - cpu)  # what the drive still has to do when this layer asks
        for e in cold:
            g = have.get((l, e))
            if g is not None:
                early += sum(1 for f in g[8] if f <= t) / (N13 + N2)
                if g[2] == N13 + N2 and g[4] <= t:
                    ready += 1; continue
            waiting += 1
            if g is None:
                need13.append(N13); need2.append(N2)
            else:
                late += 1; g[5] = True
                if g[2] < N13: need13.append(N13 - g[2]); need2.append(N2)
                else:
                    f13.append(g[3])
                    if g[2] < N13 + N2: need2.append(N13 + N2 - g[2])
                    else: f2.append(g[4])
        if d.queue:
            d.queue = [g for g in d.queue if g[0] != l]
        if need13 or need2:
            behind += lead
        for k in need13:
            for _ in range(k): f = d.issue(cpu, S13)
            f13.append(f)
        if need13: d.busy13 = d.free
        for k in need2:
            for _ in range(k): f = d.issue(cpu, S2)
            f2.append(f)
        if need2: d.busy2 = d.free
        before = number
        for T, e, p in policy["guess"](s, l, bool(waiting), len(d.queue)):
            if (T, e) not in have:
                number += 1; g = [T, e, 0, 0.0, 0.0, False, p, number, []]; have[T, e] = g; d.queue.append(g)
        end = t + c["res_layer"][l] + c["res_row"] * n + c["res_mean_miss"]
        a13 = a2 = cpu
        if not waiting and d.queue and number > before and not policy.get("launch_first"):
            end += c["send"] + c["send_more"] * (number - before - 1)
        if waiting:
            a13, a2 = max(f13), max(f2); w13, w2, k = c["after13"], c["after2"], waiting
            x13 = w13[0] + w13[1] * n + w13[2] * k + w13[3] * c["res_layer"][l]
            x2 = w2[0] + w2[1] * n + w2[2] * k + w2[3] * c["res_layer"][l]
            if policy.get("each"):  # all but the last expert's own work is done by the time the last one is there
                x13 -= c["own13"] * (k - 1); x2 -= c["own2"] * (k - 1)
            end = max(end, a13 + x13, a2 + x2) + c["over"]
        end += policy.get("gpu", 0.0)
        if d.always:  # also while the CPU waits for the next routes, but not while it launches the layer's work
            d.pump(cpu, cpu)
            if waiting:
                d.pump(max(a13, cpu), max(a2, a13, cpu))
            d.pump(max(a2, cpu) + c["launch"], end)
        else:
            d.pump(cpu, cpu)
            if waiting:
                d.pump(max(a13, cpu), max(a2, a13, cpu))  # the wait for W2 keeps issuing
        t = end
    used = {(l, e) for l in range(nL) for e in s["cold"][l]}
    wrong = [g for k, g in have.items() if k not in used]
    return t, ready, late, len(wrong), number, d.mib, early, sum(len(g[8]) for g in wrong) / (N13 + N2), behind


COLS = ("ms", "ready", "late", "wrong", "asked", "mib", "early", "wrong_read", "behind")


def guess_today(s, l, behind, queued):
    return [(T, e, 0.75) for T, e in s["ahead"][l]]


def make_guess(guesser, far, limit, most, near=None, limit1=0.5):
    """``near``: that guesser names the next layer's experts from ``limit1`` on; None keeps today's guesses there. The
    layers ``far`` ahead are named from ``limit`` on, as long as fewer than ``most`` guesses wait to be sent."""
    def g(s, l, behind, queued):
        out = [] if near else guess_today(s, l, behind, queued)
        left = most - queued
        for d in ([1] if near else []) + list(far):
            T = l + d
            if T >= nL or left <= 0:
                continue
            e, p = named[near if d == 1 else guesser][d][T]; low = limit1 if d == 1 else limit
            for a, b in zip(e[s["i"]].tolist(), p[s["i"]].tolist()):
                if b < low or left <= 0:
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
    p["guess"] = guess_today if k == "today" else make_perfect(p["far"]) if k == "perfect" else make_guess(p["guesser"], p["far"], p["limit"], p["most"], p.get("near"), p.get("limit1"))
    return p


def job(a):
    which, p, c, every = a
    pol = build(p); return np.array([replay(s, c, pol) for s in [s for s in work if s["test"] == which][::every]])


work = prepare()


def waits(use):
    """From the recorded times alone: how much longer the wait for W13 is for each guess of this layer that was still on
    its way when the layer asked, right or wrong, beside the time its missing experts take."""
    rows = []
    for s in use:
        src = steps[s["i"]]; main = src["main"]
        for l in range(1, nL):
            if s["w13"][l] is None or s["ask"][l] is None: continue
            x = src["layers"][l]; way = [e for v, e in x["under_way"] if v == main[l]]; used = set(x["used"].tolist())
            right = sum(e in used for e in way); m = s["missing"][l]
            rows.append((m - right, right, len(way) - right, s["w13"][l] - s["ask"][l], (s["w2"][l] or s["w13"][l]) - s["ask"][l]))
    r = np.array(rows, float); out = {}
    for name, col in (("w13", 3), ("w2", 4)):
        A = np.stack([np.ones(len(r)), r[:, 0], r[:, 1] > 0, r[:, 1], r[:, 2] > 0, (r[:, 0] == 0) & (r[:, 1] > 0)], 1).astype(float); y = r[:, col]; keep = np.ones(len(y), bool)
        for _ in range(5):
            w = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]; q = y - A @ w; keep = np.abs(q) < 5 * np.median(np.abs(q)) + 0.05
        out[name] = dict(zip(("start", "per_missing", "any_right", "per_right", "any_wrong", "only_guessed"), np.round(w, 3).tolist()))
    n = len(use)
    out.update(layers_waiting=round(len(r) / n, 1), with_right=round(float((r[:, 1] > 0).sum() / n), 2), with_wrong=round(float((r[:, 2] > 0).sum() / n), 2), with_wrong_and_missing=round(float(((r[:, 2] > 0) & (r[:, 0] > 0)).sum() / n), 2))
    # the same without a model: waits for one missing expert that no guess named
    for m in (1, 2, 3):
        z = r[(r[:, 0] == m) & (r[:, 1] == 0)]
        out[f"{m} missing"] = dict(no_guess_under_way=[round(float(np.median(z[z[:, 2] == 0, 3])), 3), int((z[:, 2] == 0).sum())], wrong_under_way=[round(float(np.median(z[z[:, 2] > 0, 3])), 3), int((z[:, 2] > 0).sum())])
    return out


def main():
    train, test = [s for s in work if not s["test"]], [s for s in work if s["test"]]
    c = fit(train); c.update(rate=c["mib_per_ms"], lat=c["latency"], over=0.0, per_missing=1.12)
    c["own2"] = max(0.0, c["after2"][2]); c["own13"] = 2 * c["own2"]
    real = lambda S: np.array([s["T"][-1] - s["T"][0] for s in S])
    print("steps", len(train), "fit", len(test), "test;", "constants", json.dumps({k: (np.round(v, 3).tolist() if not isinstance(v, dict) else v) for k, v in c.items()}))
    today = dict(kind="today", pump="calls")
    r = np.array([replay(s, c, build(today)) for s in train]); y = real(train)
    print(f"before the last constant: fit prompts replayed {r[:, 0].mean():.1f} ms, measured {y.mean():.1f}")
    c["over"] = float((y.mean() - r[:, 0].mean()) / np.mean([sum(1 for m in s["missing"] if m) for s in train]))  # per layer that waits
    report = dict(constants=c, rows=[], waits=waits(work))
    print("waits behind guesses, recorded", json.dumps(report["waits"]))
    cost = lambda z: float(z[:, 0].mean() + SLOT * z[:, 3].mean() * c["per_missing"])
    with Pool(CPUS) as pool:
        y = real(test); z = pool.map(job, [(True, today, c, 1)])[0]; base = z[:, 0].mean(); base_cost = cost(z); base_ready = z[:, 1].mean()
        kinds = np.array([s["kind"] for s in test]); qs = np.array([s["q"] for s in test]); today_by_q = {q: z[qs == q, 0].mean() for q in set(qs)}
        report["check"] = dict(measured=float(y.mean()), replayed=float(base), error=float(base / y.mean() - 1), corr=float(np.corrcoef(z[:, 0], y)[0, 1]), median_abs_error=float(np.median(np.abs(z[:, 0] / y - 1))),
                               by_request=[round(float(z[qs == q, 0].mean() / y[qs == q].mean() - 1), 3) for q in sorted(set(qs))], prose=[float(v[kinds == "prose"].mean()) for v in (y, z[:, 0])], code=[float(v[kinds == "code"].mean()) for v in (y, z[:, 0])],
                               in_time_measured=float(np.mean([sum(len(a) for a in s["cold"]) - sum(s["missing"]) for s in test])), cold=float(np.mean([sum(len(a) for a in s["cold"]) for s in test])), live=float(np.mean([s["live"] for s in test])))
        print("check on the test prompts", json.dumps(report["check"]), flush=True)
        def many(items):
            for (name, p), z in zip(items, pool.map(job, [(True, p, c, 1) for _, p in items], chunksize=1)):
                k = cost(z); pr = (z[:, 0] + SLOT * z[:, 3] * c["per_missing"])
                by = [1 - pr[qs == q].mean() / today_by_q[q] for q in sorted(set(qs))]
                row = dict(name=name, policy=p, cost=k, shorter=1 - k / base_cost, prose=float(1 - pr[kinds == "prose"].mean() / z0[kinds == "prose"].mean()), code=float(1 - pr[kinds == "code"].mean() / z0[kinds == "code"].mean()),
                           worst=float(min(by)), best=float(max(by)), **{n: float(z[:, i].mean()) for i, n in enumerate(COLS)})
                report["rows"].append(row)
                print(f"{name:52s} {k:6.1f} ms {100 * row['shorter']:5.1f}% (prose {100 * row['prose']:4.1f} code {100 * row['code']:4.1f}; {100 * row['worst']:4.1f}..{100 * row['best']:4.1f})  there {row['ready']:4.1f}+{row['early'] - row['ready']:4.1f}/{row['late']:4.1f} wrong {row['wrong']:4.1f} read {row['wrong_read']:4.1f} behind {row['behind']:4.1f} ms {row['mib']:5.0f} MiB",
                      {k: v for k, v in p.items() if k in ("limit", "limit1", "most", "window", "order")}, flush=True)
        z0 = z[:, 0] + SLOT * z[:, 3] * c["per_missing"]
        P = lambda far, pump, **k: dict(kind="perfect", far=far, pump=pump, **k)
        many([("today", today), ("no guesses", P(0, "calls")), ("today, start each expert as it arrives", dict(today, each=True)), ("today, sent at any time", dict(today, pump="always")),
              ("today, sent at any time, 4 MiB with the drive", dict(today, pump="always", window=4)), ("today, W13 of all guesses first", dict(today, order="w13 first")),
              ("today, nothing sent before the needed reads", dict(today, hush=True)), ("today, the layer's work launched before guesses are sent", dict(today, launch_first=True)), ("today, both", dict(today, hush=True, launch_first=True)), ("today, the same, 8 MiB with the drive", dict(today, hush=True, window=8)), ("today, the same, 24 MiB with the drive", dict(today, hush=True, window=24))]
             + [(f"perfect to distance {f}, {p}", P(f, p, window=w)) for p, w in (("calls", 16), ("always", 8)) for f in (1, 2, 3)] + [("perfect to distance 3, always, each", P(3, "always", each=True))])
        GPU = {(): 0.0, (2,): 0.010, (2, 3): 0.015}  # ms a layer: the next routers stacked on the one the engine runs already (router_cost.py)
        best = {}
        for pump in ("calls", "always"):
            H = dict(hush=True, launch_first=True) if pump == "calls" else dict(launch_first=True)
            for label, far, near in (("2", (2,), False), ("2+3", (2, 3), False), ("1", (), True), ("1+2", (2,), True), ("1+2+3", (2, 3), True)):
                for g in ("a", "b", "c", "cb"):
                    grid = [dict(kind="guess", guesser=g, far=far, near=g if near else None, limit=lim, limit1=l1, most=most, pump=pump, window=w, **H, gpu=GPU[far] + (0.010 if "b" in g else 0.0))
                            for lim in ((0.3, 0.45, 0.6, 0.75) if far else (1.0,)) for l1 in ((0.2, 0.3, 0.45, 0.6) if near else (0.5,)) for most in (2, 4, 8) for w in ((8, 16, 24) if pump == "calls" else (3, 4, 8, 16))]
                    zs = pool.map(job, [(False, p, c, 4) for p in grid], chunksize=1)
                    p = grid[int(np.argmin([cost(z) for z in zs]))]; best[pump, label, g] = (min(cost(z) for z in zs), p)
        many([(f"distance {label}, {g}, {pump}", v[1]) for (pump, label, g), v in best.items()])
        print("--- chosen on the fit prompts alone, then its order, window and start")
        for gs in (("a", "b"), ("c", "cb")):
            for want in (("1",), ("2", "2+3", "1+2", "1+2+3")):
                (pump, label, g), (_, p) = min(((k, v) for k, v in best.items() if k[2] in gs and k[1] in want), key=lambda kv: kv[1][0])
                name = f"best of {'/'.join(gs)}, distance {label}, {pump}"
                many([(name, p)] + ([(name + f", {o}", dict(p, order=o)) for o in ("first come", "w13 first")] + [(name + ", first come, needed too", dict(p, order="first come", strict=True))]
                     + [(name + f", window {w}", dict(p, window=w)) for w in (2, 4, 8, 16, 24) if w != p["window"]] + [(name + ", start each", dict(p, each=True))]))
        print("--- what each part gives, and how much the numbers lean on the assumptions")
        d1 = min(((k, v) for k, v in best.items() if k[1] == "1" and k[2] in "ab"), key=lambda kv: kv[1][0])[1][1]
        far = min(((k, v) for k, v in best.items() if k[1] in ("2", "2+3", "1+2", "1+2+3") and k[2] in "ab"), key=lambda kv: kv[1][0])[1][1]
        many([("better names for the next layer, sent as today", dict(d1, pump="calls", window=16, hush=False, launch_first=False)), ("  and the layer's work launched first", dict(d1, pump="calls", window=16, hush=False)), ("  and nothing before the needed reads", dict(d1, pump="calls", window=16, hush=True)),
              ("  and sent while the CPU waits", d1), ("  and further layers", far), ("further layers, names free", dict(far, gpu=0.0)), ("further layers, names cost three times as much", dict(far, gpu=3 * far["gpu"]))])
        for label, change in (("drive 15% slower", dict(rate=c["rate"] * 0.85)), ("drive 10% faster", dict(rate=c["rate"] * 1.1)), ("launching takes twice as long", dict(launch=2 * c["launch"]))):
            c2 = dict(c, **change); zs = pool.map(job, [(True, p, c2, 1) for p in (today, d1, far)])
            print(f"{label}: next layer {100 * (1 - cost(zs[1]) / cost(zs[0])):.1f}%, further layers {100 * (1 - cost(zs[2]) / cost(zs[0])):.1f}%")
        zs = pool.map(job, [(True, p, c, 1) for p in (today, d1, far)]); k3 = lambda z: float(z[:, 0].mean() + 3 * SLOT * z[:, 3].mean() * c["per_missing"])
        print(f"a slot three times as dear: next layer {100 * (1 - k3(zs[1]) / k3(zs[0])):.1f}%, further layers {100 * (1 - k3(zs[2]) / k3(zs[0])):.1f}%")
    json.dump(report, open(OUT, "w"), indent=1)


SLOT = 0.02  # missing experts a step that one slot more would save (see slot_price in the README)
if __name__ == "__main__":
    main()
