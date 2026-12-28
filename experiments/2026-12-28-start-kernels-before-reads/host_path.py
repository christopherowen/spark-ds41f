#!/usr/bin/env python3
"""The host's part of a decode layer on recorded steps, without a model: host_path.py RECORDING.pkl OUT.json [STEPS]

Runs the real `_run_resident_first_decode_fast` and the real pool and reader with 5,472 slots over the routes of a
recording of experiments/2026-12-28-draft-price-by-experts. The experts are tiny and the kernels are stand-ins. Prints how
long the host takes from the routes to the first read, and writes every choice (layer, experts, slots, for reads and for
guesses) and a digest of the pool after each step. Two versions of `spark_ds41` choose the same slots if the files are equal.

The guesses are the next layer's true experts with 3 of 10 replaced. All of them have arrived when the next layer runs;
in one layer of five the pool does not notice, so that the layer finds some of its experts still on their way."""
import collections, hashlib, json, pickle, statistics, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from spark_ds41.expert_slots import cache
from spark_ds41.expert_slots.hotlist import load_expert_hotlist
from spark_ds41.tilelang.moe import MoeExpertsV41Plan

RECORDING, OUT = sys.argv[1:3]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
E, K, LAYERS, SLOTS, HIDDEN, INNER = 384, 6, 40, 5472, 256, 128
now = time.perf_counter_ns


def recorded():
    with open(RECORDING, "rb") as f:
        while True:
            try:
                kind, _, *rest = pickle.load(f)
            except EOFError:
                return
            if kind != "prefill" and rest[0]["staged"]:
                seq, n, _ = (int(v) for v in rest[0]["misc"])
                yield seq - n, np.stack([r[:n] for r in rest[0]["routes"]]).astype(np.int32)


class Timed:
    """The native module, with the time of each call of interest and what was asked of it."""

    def __init__(self, module):
        self._module, self.calls, self.chosen = module, [], []
        for name in dir(module):
            if not name.startswith("__") and name not in dir(self):
                setattr(self, name, getattr(module, name))
        for name in ("drain_ready_cqes", "decode_split_routes", "update_pair_gain", "pool_select_victims"):
            setattr(self, name, self._timed(name))

    def _timed(self, name):
        call = getattr(self._module, name)

        def timed(*a):
            t = now()
            r = call(*a)
            self.calls.append((name, t, now()))
            return r
        return timed

    def submit_pool_reads(self, reader, files, experts, slots, background, promoted=b"", *cap):
        self.calls.append(("submit", now(), 0))
        self.chosen.append(("read", *(np.frombuffer(b, np.int32).tolist() for b in (files, experts, slots, promoted))))
        return self._module.submit_pool_reads(reader, files, experts, slots, background, promoted, *cap)

    def start_first_half(self, *a):
        self.calls.append(("submit", now(), 0))
        return self._module.start_first_half(*a)

    def enqueue_pool_bg_reads(self, reader, files, experts, slots, *rest):
        self.chosen.append(("guess", *(np.frombuffer(b, np.int32).tolist() for b in (files, experts, slots))))
        return self._module.enqueue_pool_bg_reads(reader, files, experts, slots, *rest)


class Plan:
    """In place of the kernels: waits where they do, computes nothing."""
    hidden = -1

    def _dispatch_for(self, rows, dtype):
        return SimpleNamespace(sort_descending=True)

    def run(self, *a, wait_w2=None, **k):
        if wait_w2:
            wait_w2()

    def run_routed(self, x, ids, *a, wait_w2=None, **k):
        if wait_w2:
            wait_w2()
        y = torch.zeros(1, 1)
        return SimpleNamespace(combine=lambda *a, **k: None), dict(route_pos=torch.zeros(ids.numel(), dtype=torch.long), layout_weights=None), y


def digest(pool):
    h = hashlib.sha256()
    for a in (pool.slot_owner_layer, pool.slot_owner_expert, pool.slot_score, pool.slot_last_call, pool.slot_probationary, pool.slot_alloc_tick,
              pool.layer_slot_count, pool.pair_gain, pool._la_col_tot, pool._la_col_hits, pool._prompt_use, pool._prompt_steps,
              *(v.expert_scores for v in pool.views), *(v.expert_to_slot_np for v in pool.views)):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr([(v.hits, v.misses, v.lookahead_hits) for v in pool.views]).encode())
    return h.hexdigest()[:16]


def main():
    plan = MoeExpertsV41Plan(E, K, HIDDEN, INNER, swiglu_limit=7.0, out_dtype=torch.bfloat16, num_slots=SLOTS, narrow_codes=False, slot_map=True)
    plan.declare_kernels()
    meta = cache.ExpertPackMeta.from_plan(plan)
    byte = lambda *shape: torch.randint(120, 130, shape, dtype=torch.uint8, device="cuda")
    weights = plan.prepare_weights(byte(E, 2 * INNER, HIDDEN // 2).view(torch.int8), byte(E, 2 * INNER, HIDDEN // 32),
                                   byte(E, HIDDEN, INNER // 2).view(torch.int8), byte(E, HIDDEN, INNER // 32))
    pack = cache.pack_layer_experts(Path(tempfile.mkdtemp(dir="/runs")) / "layer.bin", meta, *weights)
    pool = cache.GlobalExpertSlotPool(meta, total_slots=SLOTS, half_life_steps=128.0, pair_eviction=True, lookahead_cap=4, prefill_protect_rows=32)
    hot = {layer: np.argsort(-counts, kind="stable") for layer, counts in load_expert_hotlist(E).items()}
    for layer in range(LAYERS):
        view = pool.register_layer(meta=meta, pack_path=pack)
        view.preload_experts_from_disk(hot[layer][: SLOTS // LAYERS].tolist())
    timed = pool._mod = Timed(pool._mod)
    dice, plan = np.random.default_rng(1), Plan()
    guessers = [cache.RouterLookaheadPredictor(torch.zeros((E, 16), dtype=torch.bfloat16), top_k=K, max_rows=64) for _ in range(LAYERS)]
    land = pool._land_ready_bg_slots
    pool._land_ready_bg_slots = lambda: 0  # below instead, so that it does not depend on the time
    out, digests = torch.zeros(1), []
    spent = collections.defaultdict(list)
    parts = collections.defaultdict(list)
    before = None
    for n, (at, routes) in enumerate(recorded()):
        if n >= STEPS:
            break
        rows = routes.shape[1]
        if before is not None and before[1] > 1 and at > before[0]:
            kept = min(at - before[0], before[1])
            pool._pending_rb_host, pool._pending_rb_spans = torch.tensor([before[1] - kept], dtype=torch.int32), [(0, before[1])]
        before = at, rows
        pool.counts_prompt = n % 50 == 7
        for layer, view in enumerate(pool.views):
            ids = torch.from_numpy(np.ascontiguousarray(routes[layer]))
            ahead = {}
            if layer + 1 < LAYERS and rows <= 32:
                guess = np.full((64, guessers[layer]._capture_k), -1, dtype=np.int32)
                guess[:rows, :K] = routes[layer + 1]
                wrong = dice.random(guess.shape) < 0.3
                guess[wrong] = dice.integers(0, E, int(wrong.sum()))
                guessers[layer]._pinned_topk_np = guess
                ahead = dict(next_lookahead=(guessers[layer], pool.views[layer + 1]), pre_staged_la_rows=rows)
            tick = pool.step_tick()
            if dice.random() >= 0.2:
                land()
            timed.calls.clear()
            view._run_resident_first_decode_fast(plan, None, ids, None, out, None, None, tick, **ahead)
            calls = timed.calls
            start = next(t for name, t, _ in calls if name == "drain_ready_cqes")
            sent = [t for name, t, _ in calls if name == "submit"]
            missing = len(timed.chosen[-1][2]) if sent and timed.chosen else 0
            if sent and rows <= 8:
                missing = next(len(c[2]) for c in reversed(timed.chosen) if c[0] == "read")
                spent[min(missing, 4)].append((sent[0] - start) / 1e3)
                last = start
                for name, a, b in calls:
                    if a > sent[0]:
                        break
                    parts["before " + name].append((a - last) / 1e3)
                    if b:
                        parts["in " + name].append((b - a) / 1e3)
                        last = b
            for slot in list(pool.bg_inflight_map.values()):
                pool.wait_slot_ready(slot)
        digests.append(digest(pool))
    json.dump(dict(chosen=timed.chosen, digests=digests), open(OUT, "w"))
    print(f"{len(digests)} steps, {sum(c[0] == 'read' for c in timed.chosen)} layers with reads, {sum(len(c[2]) for c in timed.chosen if c[0] == 'read')} experts read, "
          f"{sum(len(c[4]) for c in timed.chosen if c[0] == 'read')} taken from guesses on their way, {sum(len(c[2]) for c in timed.chosen if c[0] == 'guess')} guessed; "
          f"choices {hashlib.sha256(json.dumps(timed.chosen).encode()).hexdigest()[:16]}, last digest {digests[-1]}")
    for k in sorted(spent):
        print(f"  {k if k < 4 else '4+'} missing: routes to first read, median {statistics.median(spent[k]):6.1f} us, mean {statistics.mean(spent[k]):6.1f} us, {len(spent[k])} layers")
    for name in parts:
        print(f"    {name:28s} median {statistics.median(parts[name]):6.1f} us")
    pool.close()


main()
