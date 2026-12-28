# SPDX-License-Identifier: Apache-2.0
"""What a draft rule is worth on one Spark, replayed over recorded answers. No engine, no reads, no GPU.

    PYTHONPATH=packages/spark_ds41 python3 experiments/2026-12-28-draft-price-by-experts/replay.py RUNS OUT.json [COST [SLOTS]]

COST multiplies the time of a missing expert and SLOTS replaces the experts held, to see what the answer depends on.
RUNS holds, for each of `natural` and `all`, the client.json and the recording MODE.pkl of arm.sh.
"""
import ast, json, pickle, sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.hotlist import load_expert_hotlist

# The price fit, out of its module: importing that needs a GPU.
_source = ast.parse(Path(cache.__file__).parents[1].joinpath("spec_decode/adaptive_verification.py").read_text())
_wanted = [n for n in _source.body if getattr(n, "name", "") == "OnlineStepCostModel" or (
    isinstance(n, ast.Assign) and n.targets[0].id.startswith(("_ONLINE_COST", "ONE_STREAM_RATE")))]
exec(compile(ast.Module(_wanted, []), "adaptive_verification.py", "exec"))

E, LAYERS, FIT = 384, 40, 6  # FIT: the first prompts of each kind fit, the others test
EARLY = 10  # layers after which the rule "partway" may drop a draft
RUNS, OUT = Path(sys.argv[1]), sys.argv[2]
COST = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0


def ordinary_memory(shape, dtype=torch.uint8, *, align=0, device=None):
    t = torch.zeros(shape, dtype=dtype)
    return t, t


cache.alloc_pinned_aligned = ordinary_memory
META = cache.ExpertPackMeta(  # tiny experts: only the choice of the slots matters here
    E, 8, 8, 8, 1, 1, 1, 0, 1, 1, 1, 0, 64, 8, 0, 16, 4096, 64, 8, 0, 8, 4096, True)
HOT = {layer: np.argsort(-counts, kind="stable") for layer, counts in load_expert_hotlist(E).items()}


# ---- recordings ---------------------------------------------------------------------------------------------------

def load(mode):
    """One dict per answer: its prompt's experts by layer, and its steps in order."""
    asked = json.load(open(RUNS / mode / "client.json"))["requests"]
    answers = [dict(name=a["name"], tps=a["tps"], sha=a["sha"], prefill=[], prompt=None, steps=[]) for a in asked]
    starts = np.array([a["started"] for a in asked])
    with open(RUNS / f"{mode}.pkl", "rb") as f:
        while True:
            try:
                kind, t, *rest = pickle.load(f)
            except EOFError:
                break
            i = int(np.searchsorted(starts, t)) - 1
            if i < 0:
                continue  # the engine's own warm-up
            if kind == "prefill":
                answers[i]["prefill"].append((rest[0], rest[2].astype(np.int32)))
                continue
            s = rest[0]
            if not s["staged"]:
                continue
            seq, n, cut = (int(v) for v in s["misc"])
            live = int((s["routes"][0][:, 0] >= 0).sum())
            if seq == n:  # a prompt of at most 32 tokens takes the path of a decode step
                answers[i]["prompt"] = np.stack([r[:n] for r in s["routes"]])
                continue
            answers[i]["steps"].append(dict(
                t=s["t"], at=seq - n, n=n, live=live, cut=cut, ids=s["ids"][:n].astype(np.int64), conf=s["conf"][: n - 1].astype(np.float64),
                routes=np.stack([r[:n] for r in s["routes"]]), missing=np.array([len(m) for m in s["missing"]]),
                plan=s["plan"], held=s["held"], guesses=s["guesses"], hits=s["guess_hits"], bytes=s["bytes"], spent=s["spent_ns"]))
    return answers


def by_position(answer):
    """The text of an answer recorded with one token a step, and the step at each of its positions."""
    steps = {}
    for s in answer["steps"]:
        steps.setdefault(s["at"], s)
    at = sorted(steps)
    first = at[0]
    last = first
    while last + 1 in steps:
        last += 1
    steps = [steps[p] for p in range(first, last + 1)][:255]
    text = np.array([s["ids"][0] for s in steps])
    for i, s in enumerate(steps):
        known = min(len(s["ids"]) - 1, len(text) - 1 - i)
        same = s["ids"][1: 1 + known] == text[i + 1: i + 1 + known]
        s["drafts"], s["accepted"] = known, int(np.argmin(same)) if not same.all() else known
    return dict(answer, steps=steps, text=text)


# ---- the pool -----------------------------------------------------------------------------------------------------

def new_pool(slots):
    pool = cache.GlobalExpertSlotPool(META, total_slots=slots, half_life_steps=128.0, device="cpu", pair_eviction=True)
    for layer in range(LAYERS):
        view = pool.register_layer(meta=META, pack_path=Path("/nonexistent"))
        view.reserve_initial_slots(HOT[layer][: slots // LAYERS + (layer < slots % LAYERS)].tolist())
    return pool


def prompt(pool, used):
    for layer, ids in used:
        view = pool.views[layer]
        tick = pool.step_tick(is_prefill=True)
        slots = view.expert_to_slot_np[ids]
        have = slots >= 0
        pool.touch_hits(view.view_id, ids[have].astype(np.intp), slots[have].astype(np.intp), is_prefill=True, tick=tick)
        if (~have).any():
            pool.allocate_slots(view.view_id, ids[~have].tolist(), protected_slots=set(slots[have].tolist()),
                                is_prefill=True, stream_synced=True, tick=tick)


def step(pool, routes, start=0, end=LAYERS):
    """The layers ``start`` to ``end`` of a decode step of routes [layer, row, 6]; -1 is a dead row. Returns the missing
    experts of each layer."""
    missed = np.zeros(LAYERS, int)
    for view, ids in zip(pool.views[start:end], routes[start:end]):
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        tick = pool.step_tick()
        if len(ids) > 1:
            pool._record_step_heat_snapshot(view.view_id, ids)
        split = pool._mod.decode_split_routes(
            ids.ctypes.data, ids.size, 0, E, view.expert_to_slot_np.ctypes.data,
            view._hit_i32_np.ctypes.data, view._miss_i32_np.ctypes.data, view._combine_pos_np.ctypes.data,
            pool.slot_probationary.ctypes.data, pool.slot_last_call.ctypes.data, pool.slot_score.ctypes.data,
            view.expert_scores.ctypes.data, tick, pool.max_score, 1, pool.total_slots)
        pool.update_pair_gain(view.view_id, ids.reshape(-1))
        missing = np.frombuffer(split[4], np.int32).tolist()
        if missing:
            hits = set(np.frombuffer(split[5], np.int32).tolist())
            pool.allocate_slots(view.view_id, missing, protected_slots=hits, stream_synced=True, tick=tick)
            missed[view.view_id] = len(missing)
    return missed


def added(pool, routes, start=0, end=LAYERS):
    """The experts each row of ``routes`` [layer, row, 6] adds, from layer ``start`` to ``end``, that are not in memory
    and that no earlier row uses."""
    where = np.stack([v.expert_to_slot_np[:E] for v in pool.views[start:end]]) < 0
    out = np.zeros(routes.shape[1], int)
    lay = np.arange(end - start)[:, None]
    for r in range(routes.shape[1]):
        ids = routes[start:end, r]
        out[r] = int(where[lay, ids].sum())
        where[lay, ids] = False
    return out


# ---- time and confidence ------------------------------------------------------------------------------------------

def step_times(answers):
    """(rows, missing by layer, milliseconds) of the steps whose successor is a step of the same answer."""
    out = []
    for a in answers:
        for s, nxt in zip(a["steps"], a["steps"][1:]):
            ms = 1e3 * (nxt["t"] - s["t"])
            if 10 < ms < 1500:
                out.append((s["live"], s["missing"], ms))
    return out


def fit_time(rows):
    x = np.array([[1.0, live, m.sum()] for live, m, _ in rows])
    y = np.array([ms for *_, ms in rows])
    w, *_ = np.linalg.lstsq(x, y, rcond=None)
    keep = np.abs(y - x @ w) < 5 * np.std(y - x @ w)  # a few steps waited for something else
    w, *_ = np.linalg.lstsq(x[keep], y[keep], rcond=None)
    r2 = 1 - np.var(y[keep] - x[keep] @ w) / np.var(y[keep])
    return w, float(r2), int((~keep).sum())


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_confidence(answers):
    """The chance that a draft is accepted if those before it were: per position, a shift and slope of the logit."""
    fits = []
    for j in range(5):
        x, y = [], []
        for a in answers:
            for s in a["steps"]:
                if s["drafts"] > j and s["accepted"] >= j and len(s["conf"]) <= 5:
                    x.append(logit(s["conf"][j])); y.append(s["accepted"] > j)
        x, y, w = np.stack([np.ones(len(x)), x], 1), np.array(y, float), np.array([0.0, 1.0])
        for _ in range(30):
            p = 1 / (1 + np.exp(-x @ w))
            w = w + np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-3 * np.eye(2), x.T @ (y - p) - 1e-3 * (w - [0, 1]))
        fits.append(w)
    return np.array(fits)


def survival(s, fits):
    j = np.minimum(np.arange(len(s["conf"])), 4)
    p = 1 / (1 + np.exp(-(fits[j, 0] + fits[j, 1] * logit(s["conf"]))))
    return np.cumprod(p)


# ---- what a rule may know -----------------------------------------------------------------------------------------

class Memory:
    """What an engine could keep from its own steps: the experts each token had last, and a step's reads."""

    def __init__(self):
        self.token, self.pair, self.last_step = {}, {}, 5.5

    def learn(self, before, ids, routes, missed):
        for r, token in enumerate(ids):
            prev = ids[r - 1] if r else before
            self.token[int(token)] = self.pair[int(prev), int(token)] = routes[:, r]
        self.last_step = 0.7 * self.last_step + 0.3 * missed / len(ids)

    def guess(self, ids, use_pair):
        """The routes to expect for each token, and how it is known: 2 pair, 1 token, 0 not at all."""
        found, known = [], []
        for r, token in enumerate(ids):
            hit = self.pair.get((int(ids[r - 1]), int(token))) if use_pair and r else None
            known.append(2 if hit is not None else 1 if int(token) in self.token else 0)
            found.append(hit if hit is not None else self.token.get(int(token)))
        return found, np.array(known)


FEATURES = {
    "position": lambda f: [],
    "last step": lambda f: [f["last_step"]],
    "token": lambda f: [f["known"] > 0, f["cold_token"]],
    "pair": lambda f: [f["known_pair"] == 1, f["known_pair"] == 2, f["cold_pair"] * (f["known_pair"] == 1), f["cold_pair"] * (f["known_pair"] == 2)],
    "all": lambda f: [f["last_step"], f["conf"], f["surv"], f["known_pair"] == 1, f["known_pair"] == 2, f["cold_token"],
                      f["cold_pair"] * (f["known_pair"] == 1), f["cold_pair"] * (f["known_pair"] == 2)],
}


def features(pool, memory, s, surv):
    """One dict of numbers for each draft of a step, all known when the cutoff is decided."""
    n = s["drafts"]
    ids = s["ids"][: n + 1]
    cold = {}
    for name, use_pair in (("token", False), ("pair", True)):
        found, known = memory.guess(ids, use_pair)
        routes = np.stack([np.zeros((LAYERS, 6), int) if r is None else r for r in found], 1)
        got = added(pool, routes)
        cold[name], cold["known_" + name] = got * (known > 0), known
    return [dict(j=j, last_step=memory.last_step, conf=s["conf"][j], surv=surv[j], known=cold["known_token"][j + 1],
                 cold_token=cold["token"][j + 1], known_pair=cold["known_pair"][j + 1], cold_pair=cold["pair"][j + 1]) for j in range(n)]


def vector(kind, f):
    j = min(f["j"], 5)
    return np.array([j == 0, j == 1, j == 2, j == 3, j == 4, j == 5] + FEATURES[kind](f), float)


# ---- the walk -----------------------------------------------------------------------------------------------------

def walk(answers, slots, w, fits, rule, collect=None, prices=None):
    """Every answer under ``rule``. Returns, for each, its tokens, steps, drafts, accepted drafts, missing experts and ms."""
    pool, memory, online, now, out = new_pool(slots), Memory(), OnlineStepCostModel(0.38), 0.0, []
    kind, *arg = rule
    dropped = 0
    for a in answers:
        prompt(pool, a["prefill"])
        if a["prompt"] is not None:
            step(pool, a["prompt"])
            pool._step_heat_journal.clear()  # nothing of a prompt is rejected
        rate, stale, i, last, total, before = None, None, 0, None, np.zeros(6), -1
        steps = a["steps"]
        while i < len(steps):
            s = steps[i]
            surv = survival(s, fits)[: s["drafts"]]
            if last is not None:  # the pool's own rollback of the rejected rows of the step before
                pool._apply_rejected_counts_spans(np.array([last[0] - last[1]]), [(0, last[0])])
            n = s["drafts"]
            if kind in ("today", "engine", "price"):  # get_num_tokens and _break_even_cutoff for one stream
                price = arg[0] if arg else online.row_cost(1)
                seen = stale if stale is not None else np.cumprod([0.68, 0.55, 0.5, 0.48, 0.46])
                use = np.max((1 + np.concatenate([[0], np.cumsum(seen)])) / (1 + price * (1 + np.arange(len(seen) + 1))))
                rate = use if rate is None else rate + ONE_STREAM_RATE_ALPHA * (use - rate)
                k = int((surv >= rate * price).sum())
                if prices is not None:
                    prices.append((price, rate * price))
            elif kind == "flat":
                k = int((surv >= arg[0]).sum())
            elif kind == "partway":  # verify down to a low cutoff, and look again once EARLY layers have shown their experts
                k = int((surv >= arg[2]).sum())
            elif kind == "accepted":
                k = s["accepted"]  # for scale: a drafter that knows which of its drafts are right
            elif n == 0:
                k = 0
            else:  # a draft is worth its chance times a token's time, and its reads are only lost if it is rejected
                gain, refund = arg[0], arg[1]
                if kind == "true":
                    reads = added(pool, s["routes"][:, : n + 1])[1:].astype(float)
                else:
                    model = arg[2]
                    reads = np.maximum(0, np.array([vector(kind, f) @ model for f in features(pool, memory, s, surv)]))
                value = np.cumsum(surv * (gain + refund * w[2] * reads) - w[1] - w[2] * reads)
                k = int(np.argmax(np.concatenate([[0], value])))
            if collect is not None and n:
                reads = added(pool, s["routes"][:, : n + 1])
                early = added(pool, s["routes"][:, : n + 1], 0, EARLY)[1:]
                for f, r, e in zip(features(pool, memory, s, surv), reads[1:], early):
                    collect.append((dict(f, early=int(e)), int(r), int(reads[0]), f["j"] < s["accepted"]))
            routes, rows = s["routes"][:, : k + 1], float(k + 1)
            if kind == "partway" and k:
                early = added(pool, routes, 0, EARLY)[1:]
                missed = step(pool, routes, 0, EARLY)
                left, rest = arg[3], 1 - EARLY / LAYERS
                reads = np.maximum(0, left[np.minimum(np.arange(k), 4)] + left[5] * early)
                value = np.cumsum(surv[:k] * (arg[0] + arg[1] * w[2] * reads) - rest * w[1] - w[2] * reads)
                stay = int(np.argmax(np.concatenate([[0], value])))
                routes = routes.copy()
                routes[EARLY:, stay + 1:] = -1
                missed += step(pool, routes, EARLY)
                rows, dropped = (k + 1) * (1 - rest) + (stay + 1) * rest, dropped + k - stay
                laid, k = k, stay
            else:
                missed, laid = step(pool, routes), k
            good = min(k, s["accepted"])
            memory.learn(before, s["ids"][: k + 1], s["routes"], int(missed.sum()))
            before = int(s["ids"][good])
            ms = w[0] + w[1] * rows + w[2] * missed.sum()
            online.observe(now_s=now, num_reqs=1, rows=k + 1, pure_decode=True)
            now += ms / 1e3
            total += (1 + good, 1, k, good, missed.sum(), ms)
            last, stale, i = (laid + 1, good + 1), surv, i + 1 + good
        online._last_t = None
        out.append(total)
    pool.close()
    return np.array(out)


def score(out, names, part):
    """tok/s over the prompts of a part, prose and code together, and the same for each kind."""
    pick = {k: [i for i, n in enumerate(names) if n == k] for k in ("prose", "code")}
    pick = {k: v[:FIT] if part == "fit" else v[FIT:] for k, v in pick.items()}
    both = pick["prose"] + pick["code"]
    tps = lambda idx: 1e3 * out[idx, 0].sum() / out[idx, 5].sum()
    o = out[both].sum(0)
    return dict(both=tps(both), prose=tps(pick["prose"]), code=tps(pick["code"]), tokens_per_step=o[0] / o[1], drafts=o[2] / o[1],
                accepted=o[3] / max(1, o[2]), missing=o[4] / o[1], missing_per_token=o[4] / o[0], each=(1e3 * out[both, 0] / out[both, 5]).tolist())


def job(args):
    return args, walk(ANSWERS, SLOTS, W, FITS, args)


if __name__ == "__main__":
    natural, every = load("natural"), load("all")
    report = {}
    # Does a layer without a missing expert cost anything of its own?
    rows = step_times(load("natural"))
    x = np.array([[1.0, l, m.sum(), (m == 0).sum()] for l, m, _ in rows]); y = np.array([ms for *_, ms in rows])
    ok = y < 600
    four = np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]
    print(f"step time with a fourth term: {four[0]:.1f} ms + {four[1]:.2f} per row + {four[2]:.3f} per missing expert + {four[3]:.3f} per layer without one, "
          f"R2 {1 - np.var(y[ok] - x[ok] @ four) / np.var(y[ok]):.3f}")
    same = sum(a["sha"] == b["sha"] for a, b in zip(natural, every))
    print(f"answers with the same text in both recordings: {same} of {len(natural)}")
    times, times_all = step_times(natural), step_times(every)
    W, r2, dropped = fit_time(times)
    x = np.array([[1.0, l, m.sum()] for l, m, _ in times_all]); y = np.array([t for *_, t in times_all])
    print(f"step time from {len(times)} natural steps: {W[0]:.1f} ms + {W[1]:.2f} per row + {W[2]:.3f} per missing expert, "
          f"R2 {r2:.2f}, {dropped} outliers; on `all`: measured {y.mean():.1f}, predicted {(x @ W).mean():.1f} ms")
    both = [(l, m, t) for l, m, t in times + times_all]
    W2, r22, _ = fit_time(both)
    print(f"  from both recordings, {len(both)} steps: {W2[0]:.1f} + {W2[1]:.2f} + {W2[2]:.3f}, R2 {r22:.2f}")
    report["time"] = dict(natural=W.tolist(), r2=r2, both=W2.tolist(), r2_both=r22)
    W = W2 if W[1] < 0 else W
    held = np.median([s["held"] for a in natural for s in a["steps"]])
    SLOTS = int(sys.argv[4]) if len(sys.argv) > 4 else int(held)
    ANSWERS = [by_position(a) for a in every]
    names = [a["name"] for a in ANSWERS]
    print(f"experts held by the main layers: median {held:.0f}; positions per answer {min(len(a['steps']) for a in ANSWERS)} to {max(len(a['steps']) for a in ANSWERS)}")
    # Does a position show the same drafts in both recordings, and an accepted draft the routes its token has later?
    agree, drafts_same, seen = [], 0, 0
    for a, b in zip(natural, ANSWERS):
        first = b["steps"][0]["at"]
        for s in a["steps"]:
            i = s["at"] - first
            if 0 <= i < len(b["steps"]) and s["ids"][0] == b["steps"][i]["ids"][0]:
                m = min(len(s["ids"]), len(b["steps"][i]["ids"])); seen += 1
                drafts_same += bool((s["ids"][:m] == b["steps"][i]["ids"][:m]).all())
        for i, s in enumerate(b["steps"]):
            for j in range(1, s["accepted"] + 1):
                if i + j < len(b["steps"]):
                    agree.append((np.sort(s["routes"][:, j], 1) == np.sort(b["steps"][i + j]["routes"][:, 0], 1)).mean())
    print(f"natural steps that show the same drafts as `all` at their position: {drafts_same} of {seen}; "
          f"experts of an accepted draft that its token has again as a first row: {100 * np.mean(agree):.1f}%")
    fit = [i for i, a in enumerate(ANSWERS) if a["name"] == "warm" or names[:i].count(a["name"]) < FIT]
    FITS = fit_confidence([ANSWERS[i] for i in fit])
    print("confidence fit (shift, slope) by position:", np.round(FITS, 2).tolist())

    # The recorded engine against the replay of its rule.
    nat = np.array([[len(a["steps"]) - 1, sum(s["live"] - 1 for s in a["steps"][:-1]), sum(s["missing"].sum() for s in a["steps"][:-1]),
                     a["steps"][-1]["at"] - a["steps"][0]["at"], 1e3 * (a["steps"][-1]["t"] - a["steps"][0]["t"]),
                     a["steps"][-1]["hits"] - a["steps"][0]["hits"]] if a["steps"] else [0] * 6 for a in natural], float)
    # The end of a recording is lost with the recorder's last buffer, so compare the answers that `natural` holds whole.
    real = np.array([i for i, n in enumerate(names) if n != "warm" and nat[i, 3] > 240])
    print(f"answers `natural` holds whole: {len(real)} of 24")
    collect, prices = [], []
    today = walk(ANSWERS, SLOTS, W, FITS, ("today",), collect, prices)
    engine = np.array([(s["plan"]["price"], s["plan"]["cutoff"]) for a in natural if a["name"] != "warm" for s in a["steps"] if s["plan"].get("one_stream")])
    x = np.array([[1.0, l] for l, *_ in times]); y = np.array([ms for *_, ms in times])
    line = np.linalg.lstsq(x, y, rcond=None)[0]
    print(f"price of a row, engine: mean {engine[:, 0].mean():.3f}, quartiles {np.percentile(engine[:, 0], [25, 50, 75]).round(3)}, cutoff mean {engine[:, 1].mean():.3f}; "
          f"replay: price {np.mean([p for p, _ in prices]):.3f}, cutoff {np.mean([c for _, c in prices]):.3f}; from all natural steps at once: {line[1]:.1f} ms a row over {line[0]:.1f} ms = {line[1] / line[0]:.3f}")
    PRICE = float(np.mean(engine[:, 0]))
    o = today[real].sum(0)
    print(f"tokens per step: engine {nat[real, 3].sum() / nat[real, 0].sum():.3f}, replay {o[0] / o[1]:.3f}; drafts per step: {nat[real, 1].sum() / nat[real, 0].sum():.3f}, {o[2] / o[1]:.3f}; "
          f"missing per step: {nat[real, 2].sum() / nat[real, 0].sum():.1f}, {o[4] / o[1]:.1f}; tok/s: engine {1e3 * nat[real, 3].sum() / nat[real, 4].sum():.2f}, replay {1e3 * o[0] / o[5]:.2f}")
    ahead = nat[real, 5].sum() / nat[real, 0].sum()
    print(f"experts per step that the engine had guessed and read ahead, which the replay counts as missing: {ahead:.1f}; so {nat[real, 2].sum() / nat[real, 0].sum() + ahead:.1f} against {o[4] / o[1]:.1f}")
    # A guessed expert costs less, so the replay's missing experts cost less each: as much as makes its answers take the engine's time.
    W = np.array([W[0], W[1], W[2] * (nat[real, 4].sum() / nat[real, 3].sum() * o[0] - W[0] * o[1] - W[1] * (o[1] + o[2])) / (W[2] * o[4])])
    W[2] *= COST
    print(f"a missing expert in the replay then costs {W[2]:.3f} ms, with {SLOTS} experts held")
    collect = []
    today = walk(ANSWERS, SLOTS, W, FITS, ("today",), collect)
    o = today[real].sum(0)
    print(f"with that: tokens per step {o[0] / o[1]:.3f}, drafts {o[2] / o[1]:.3f}, missing {o[4] / o[1]:.1f}, tok/s {1e3 * o[0] / o[5]:.2f}")
    report["check"] = dict(engine=(nat[real].sum(0) / nat[real, 0].sum()).tolist(), replay=(o / o[1]).tolist())

    # (a) the spread, from the state today's rule leaves
    print("\nmissing experts a draft adds, by position: drafts, mean, standard deviation, 10th, 50th, 90th percentile; the first row")
    base = [b for f, r, b, _ in collect if f["j"] == 0]
    print(f"  first row {len(base):6d} {np.mean(base):6.1f} {np.std(base):6.1f}  {np.percentile(base, [10, 50, 90])}")
    for j in range(5):
        v = np.array([r for f, r, *_ in collect if f["j"] == j]); ok = np.array([g for f, r, _, g in collect if f["j"] == j])
        print(f"  draft {j + 1}   {len(v):6d} {v.mean():6.1f} {v.std():6.1f}  {np.percentile(v, [10, 50, 90])}  accepted {v[ok].mean():5.1f}, rejected {v[~ok].mean():5.1f}")
    # The predictors: least squares on the prompts that fit, judged on the others.
    assert fit == list(range(len(fit)))  # they come first, so the walk over them alone is the start of the whole one
    fit_rows = []
    walk(ANSWERS[: len(fit)], SLOTS, W, FITS, ("today",), fit_rows)
    test_rows = collect[len(fit_rows):]
    models = {}
    print("\npredicting them (R2 on the prompts that test):")
    for kind in FEATURES:
        x = np.stack([vector(kind, f) for f, *_ in fit_rows]); y = np.array([r for _, r, *_ in fit_rows], float)
        models[kind] = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
        x = np.stack([vector(kind, f) for f, *_ in test_rows]); y = np.array([r for _, r, *_ in test_rows], float)
        print(f"  {kind:10s} {1 - np.var(y - x @ models[kind]) / np.var(y):.3f}")

    # "today" fits the price as the engine does; "engine" holds it at the mean the engine really had; "price" tries others.
    jobs = [("today",), ("engine", PRICE)] + [("price", p) for p in np.round(np.arange(0.05, 0.81, 0.05), 2)] + [("flat", c) for c in np.round(np.arange(0.10, 0.86, 0.05), 2)]
    grid = [(g, r) for g in (25.0, 32.0, 40.0, 50.0, 62.0, 78.0, 98.0) for r in (0.0, 0.5, 1.0)]
    # What the layers after EARLY will miss, from what the first ones did: a mean per position and one slope.
    early = lambda rows: (np.array([[f["j"] == j for j in range(5)] + [f["early"]] for f, *_ in rows], float), np.array([r - f["early"] for f, r, *_ in rows], float))
    x, y = early(fit_rows)
    LEFT = np.linalg.lstsq(x, y, rcond=None)[0]
    x, y = early(test_rows)
    print(f"  after {EARLY} layers, the rest: R2 {1 - np.var(y - x @ LEFT) / np.var(y):.3f}, correlation {np.corrcoef(x[:, 5], y)[0, 1]:.2f}, {LEFT[5]:.2f} more for each so far")
    jobs += [("partway", g, r, c, LEFT) for g in (40.0, 50.0, 60.0, 70.0) for r in (0.5, 1.0) for c in (0.25, 0.3, 0.35, 0.4, 0.45)]
    jobs += [("accepted",)] + [("true", g, r) for g in np.arange(30.0, 100.0, 5.0) for r in (0.0, 0.5, 0.75, 1.0, 1.25)]
    jobs += [(kind, g, r, models[kind]) for kind in FEATURES for g, r in grid]
    with get_context("fork").Pool(16) as workers:
        done = workers.map(job, jobs, chunksize=1)
    best, most = {}, {}
    for args, out in done:
        f, t = score(out, names, "fit"), score(out, names, "test")
        most[args[0]] = max(most.get(args[0], 0), t["both"])
        if args[0] not in best or f["both"] > best[args[0]][1]["both"]:
            best[args[0]] = (args, f, t)
    for name in ("today", "engine"):
        o = next(out for a, out in done if a[0] == name)[real].sum(0)
        print(f"{name}: tokens per step {o[0] / o[1]:.3f}, drafts {o[2] / o[1]:.3f}, missing {o[4] / o[1]:.1f}")
    base_test = best["engine"][2]  # what the engine does, with its own mean price
    flat = max((best["flat"], best["price"]), key=lambda b: b[1]["both"])[2]
    rng = np.random.default_rng(1)
    print("\ntok/s of the best setting on the prompts that fit, then of the same setting on those that test")
    print(f"{'rule':10s} {'setting':>14s} {'fit':>7s} {'test':>7s} {'against now':>14s} {'90% range':>16s} {'against flat':>12s} {'prose':>7s} {'code':>7s} {'tok/step':>8s} {'drafts':>6s} {'kept':>5s} {'miss/token':>10s}")
    for kind, (args, f, t) in best.items():
        e, b = 1 / np.array(t["each"]), 1 / np.array(base_test["each"])
        draws = rng.integers(0, len(e), (4000, len(e)))
        lo, hi = np.percentile(100 * (b[draws].sum(1) / e[draws].sum(1) - 1), [5, 95])
        setting = " ".join(str(v) for v in args[1:4 if kind == "partway" else 3])
        print(f"{kind:10s} {setting:>14s} {f['both']:7.2f} {t['both']:7.2f} {100 * (t['both'] / base_test['both'] - 1):+13.1f}% {lo:+7.1f} to {hi:+5.1f} {100 * (t['both'] / flat['both'] - 1):+11.1f}% "
              f"{100 * (t['prose'] / base_test['prose'] - 1):+6.1f}% {100 * (t['code'] / base_test['code'] - 1):+6.1f}% {t['tokens_per_step']:8.2f} {t['drafts']:6.2f} {t['accepted']:5.2f} {t['missing_per_token']:10.1f}")
    print("the most any setting reaches on the test prompts, against now:", ", ".join(f"{k} {100 * (v / base_test['both'] - 1):+.1f}%" for k, v in most.items()))
    report["most"] = most
    report["best"] = {k: dict(setting=[float(v) for v in a[1:3]], fit=f, test=t) for k, (a, f, t) in best.items()}
    report["price"] = [dict(price=float(a[1]), fit=score(o, names, "fit")["both"], test=score(o, names, "test")["both"]) for a, o in done if a[0] == "price"]
    print("\nflat prices, tok/s fit and test:", ", ".join(f"{r['price']:.2f} {r['fit']:.2f} {r['test']:.2f}" for r in report["price"]))
    report["flat"] = [dict(cutoff=float(a[1]), fit=score(o, names, "fit")["both"], test=score(o, names, "test")["both"]) for a, o in done if a[0] == "flat"]
    print("\nflat cutoffs, tok/s fit and test:", ", ".join(f"{r['cutoff']:.2f} {r['fit']:.2f} {r['test']:.2f}" for r in report["flat"]))
    json.dump(report, open(OUT, "w"), indent=1)
