"""What the CPU does in an expert layer of the running engine. Not part of any version: HOST_TIMES=1 arm.sh adds it to its copy.

Notes when each function below is called and returns, from the router's result (the end of the stream's synchronize) on, and
prints medians to the engine's log for every 6000 layers, by experts to read and guesses still under way. ``period`` is the time
from a layer's router result to the next layer's, all work of both CPU and GPU included."""
import collections, statistics as st, time

now = time.perf_counter_ns
periods = collections.defaultdict(list)
log, table, layers = [], collections.defaultdict(list), collections.Counter()
state = dict(t0=0, inside=False, seen=0, key=(0, 0))


def noted(owner, name, label=None):
    f = getattr(owner, name, None)
    if f is None:
        return

    def call(*args, **kw):
        if not state["inside"]:
            return f(*args, **kw)
        a = now()
        try:
            return f(*args, **kw)
        finally:
            log.append((label or name, a, now()))
            if name == "submit_pool_reads" and not args[4]:
                state["key"] = (min(6, len(args[2]) // 4), min(3, len(args[5]) // 4 if len(args) > 5 else 0))

    setattr(owner, name, call)


def report():
    for key in sorted(layers):
        if layers[key] < 40:
            continue
        p = sorted(periods[key]) or [0]
        middle = p[len(p) // 10:len(p) - len(p) // 10] or p
        print(f"[host_times] {key[0]} to read, {key[1]} under way: {layers[key]} layers, period {st.median(p):.1f}, mean {st.mean(p):.1f}, "
              f"of the middle 80% {st.mean(middle):.1f}, n {len(p)}", flush=True)
        rows = []
        for (k, name, nth), times in table.items():
            if k == key and 2 * len(times) > layers[key]:
                rows.append((st.median(t[0] for t in times), st.median(t[1] for t in times), st.mean(t[1] for t in times), name, nth, len(times)))
        for a, d, m, name, nth, n in sorted(rows):
            print(f"[host_times] {a:8.1f} {d:7.1f} ({m:7.1f})  {name} {nth + 1}  {n}", flush=True)
    table.clear(); layers.clear(); periods.clear()


def install(cache):
    import torch
    from spark_ds41.expert_slots import _native
    from spark_ds41.tilelang import moe

    View = next(c for c in vars(cache).values() if isinstance(c, type) and "_run_resident_first_decode_fast" in vars(c))
    Pool = cache.GlobalExpertSlotPool
    sync = torch.cuda.Stream.synchronize

    def synchronize(self):
        sync(self)
        if state["inside"] and not state["t0"]:
            t0 = state["t0"] = now()
            before = state.pop("before", None)
            if before and t0 - before[1] < 20_000_000:
                periods[before[0]].append((t0 - before[1]) / 1e3)
            log.clear()

    torch.cuda.Stream.synchronize = synchronize
    for name in ("poll_completed_bg", "start_queued_reads", "_record_step_heat_snapshot", "update_pair_gain", "count_prompt_experts", "record_la_outcomes",
                 "allocate_slots", "cancel_stale_bg_for_view", "wait_role", "drain_deferred_nowait_if_idle", "drain_captured_nowait_views", "return_scratch"):
        noted(Pool, name)
    for name in ("_read_missing", "_submit_pre_synced_lookahead", "_enqueue_coordinated_lookahead_gpu", "_finish_coordinated_lookahead_cpu"):
        noted(View, name)
    for name in ("run_routed", "run"):
        noted(moe.MoeExpertsV41Plan, name)
    load = _native.load

    def loaded():
        module = load()
        if not getattr(module, "_noted", False):
            for name in ("decode_split_routes", "start_expert_read", "submit_pool_reads", "pool_select_victims"):
                noted(module, name)
            module._noted = True
        return module

    _native.load = loaded
    fast = View._run_resident_first_decode_fast

    def layer(self, *args, **kw):
        state.update(t0=0, inside=True, key=(0, 0))
        try:
            return fast(self, *args, **kw)
        finally:
            end = now()
            state["inside"] = False
            if state["t0"]:
                key = state["key"]
                state["before"] = (key, state["t0"])
                layers[key] += 1
                seen = collections.Counter()
                for name, a, b in log + [("returns", end, end)]:
                    table[key, name, seen[name]].append(((a - state["t0"]) / 1e3, (b - a) / 1e3))
                    seen[name] += 1
                state["seen"] += 1
                if state["seen"] % 6000 == 0:
                    report()
            log.clear()

    View._run_resident_first_decode_fast = layer
