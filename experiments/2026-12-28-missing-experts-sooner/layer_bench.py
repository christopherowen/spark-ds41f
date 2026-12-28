"""One expert layer at a time through the engine's decode path, with a chosen number of missing experts.

    layer_bench.py PACKS OUT.json ROUNDS      in the engine's image, no engine running; PACKS: directory of layer_NNN.bin

The plan is the one-Spark engine's (384 experts, six a row, six rows of which three are live, 12 experts a layer), the experts come
from the real files, and slots, reads and kernels are those of the mounted spark_ds41. The same routes and the same missing experts
in every run, so runs of two versions can be compared layer by layer, their outputs included. Before each layer the GPU reads other memory
and then has nothing to do, as after the router. Times in microseconds from the call to the end of the layer's last kernel."""
import hashlib, json, os, statistics as st, sys, time
from pathlib import Path

import numpy as np
import torch

from spark_ds41.expert_slots.cache import ExpertPackMeta, GlobalExpertSlotPool
from spark_ds41.tilelang import linear
from spark_ds41.tilelang.moe import MoeExpertsV41Plan, workspace_bytes

PACKS, OUT, ROUNDS = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
E, TOPK, HIDDEN, INTER, ROWS, LIVE = 384, 6, 5120, 2304, 6, 3
LAYERS, SLOTS, HELD = 10, 700, 60
MISSING = (0, 1, 1, 1, 2, 2, 3, 3, 5, 8)
device = torch.device("cuda", 0)
rng = np.random.default_rng(20261228)
now = time.perf_counter_ns

plan = MoeExpertsV41Plan(E, TOPK, HIDDEN, INTER, swiglu_limit=10.0, out_dtype=torch.bfloat16, idx_dtypes=(torch.int64,),
                         world_size=1, num_slots=SLOTS, slot_map=True)
decode_only = {k: v for k, v in plan.kernels().items() if not k.startswith(("mid_", "prefill_", "tall_"))}
plan.kernels = lambda: decode_only
plan._dispatches = lambda: tuple(plan.decode_dispatch.values())
plan.declare_kernels()
meta = ExpertPackMeta.from_plan(plan)
pool = GlobalExpertSlotPool(meta, total_slots=SLOTS, slot_memory=os.environ.get("SLOT_MEMORY", "device"), device=device)
files = sorted(PACKS.glob("layer_*.bin"))[:LAYERS]
assert len(files) == LAYERS, f"{len(files)} expert files in {PACKS}"
views = [pool.register_layer(meta=meta, pack_path=p) for p in files]
for view in views:
    view.preload_experts_from_disk(sorted(rng.choice(E, HELD, replace=False).tolist()))

x = [linear.cast_mxfp8(torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16, device=device, generator=torch.Generator(device).manual_seed(i)))
     for i in range(LAYERS)]
some = torch.Generator(device).manual_seed(99)
shared = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16, device=device, generator=some)
weight = torch.softmax(torch.randn(ROWS, TOPK, device=device, generator=some), -1)
out = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16, device=device)
workspace = torch.empty(workspace_bytes(plan.workspace_specs(ROWS, torch.int64)), dtype=torch.uint8, device=device)
other = torch.ones(1 << 23, dtype=torch.int64, device=device)
os.sched_setaffinity(0, {19})


class Calls:
    """The reader's functions, with the times at which they are called and return (HOST=1)."""

    def __init__(self, module):
        self.module, self.t0, self.log = module, 0, []

    def __getattr__(self, name):
        f = getattr(self.module, name)
        if not callable(f):
            return f

        def call(*args):
            a = now()
            try:
                return f(*args)
            finally:
                self.log.append((name, a, now()))

        self.__dict__[name] = call
        return call


calls = Calls(pool._mod) if os.environ.get("HOST") else None
if calls:
    pool._mod = calls

    def noted(owner, name):
        f = getattr(owner, name, None)

        def call(*args, **kw):
            a = now()
            try:
                return f(*args, **kw)
            finally:
                calls.log.append((name, a, now()))

        if f is not None:
            setattr(owner, name, call)

    noted(plan, "run_routed")
    noted(pool, "allocate_slots")
    noted(pool, "cancel_stale_bg_for_view")
    for view in views:
        noted(view, "_read_missing")
        noted(view, "_ensure_file_registered")
host_table = {}

# Ways to wait that were tried (VARIANT), without a version of the engine for each.
variant, waits = os.environ.get("VARIANT", ""), getattr(pool, "role_waits", None)
if variant == "cpu":  # the CPU waits before each kernel that needs a read
    pool.role_waits = lambda queue_w2=True: (lambda: pool.wait_role(pool._mod.ROLE_W13), pool.finish_role_waits) if pool._w2_pending else (None, None)
elif variant == "start":  # the GPU waits, and all reads start before the kernels are launched
    def role_waits(queue_w2=True):
        pool.start_queued_reads()
        return waits(queue_w2=queue_w2)
    pool.role_waits = role_waits
elif variant:
    sys.exit(f"no variant {variant}")


def routes(layer, missing):
    """Six rows of six experts: six new ones, then three known and three new a live row; the dead rows name none."""
    held = views[layer].resident_experts()
    absent = rng.choice(sorted(set(range(E)) - held), missing, replace=False)
    experts = rng.permutation(np.concatenate([rng.choice(sorted(held), 12 - missing, replace=False), absent]))
    place = np.full((ROWS, TOPK), -1)
    place[0] = rng.permutation(6)
    for row in range(1, LIVE):
        seen = 6 + 3 * (row - 1)
        place[row] = rng.permutation(np.concatenate([rng.choice(seen, 3, replace=False), np.arange(seen, seen + 3)]))
    return np.where(place >= 0, experts[place.clip(0)], -1)


rows = []
for turn in range(ROUNDS + 3):
    for i, missing in enumerate(rng.permutation(MISSING)):
        layer = (turn * len(MISSING) + i) % LAYERS
        ids = torch.from_numpy(routes(layer, int(missing))).to(device)
        stats = pool._mod.stats(pool._reader)
        other.sum()
        torch.cuda.synchronize()
        time.sleep(0.0005)
        if calls:
            calls.log.clear()
        t0 = now()
        done = torch.cuda.Event()
        views[layer].run(plan, x[layer], ids, weight, out, workspace, shared)
        done.record()
        host = now() - t0
        done.synchronize()
        total = now() - t0
        for name, a, b in (calls.log if calls and turn >= 3 else ()):
            seen = sum(1 for n, x0, _ in calls.log if n == name and x0 < a)
            host_table.setdefault((int(missing), name, seen), []).append(((a - t0) / 1e3, (b - t0) / 1e3))
        after = pool._mod.stats(pool._reader)
        if turn >= 3:
            rows.append(dict(missing=int(missing), layer=layer, total=total / 1e3, host=host / 1e3,
                             w13=(after["w13_wait_ns"] - stats["w13_wait_ns"]) / 1e3, w2=(after["w2_wait_ns"] - stats["w2_wait_ns"]) / 1e3,
                             sha=hashlib.sha256(out[:LIVE].cpu().view(torch.int16).numpy().tobytes()).hexdigest()[:12]))
json.dump(rows, open(OUT, "w"))
digest = hashlib.sha256("".join(r["sha"] for r in rows).encode()).hexdigest()[:12]
print(f"{len(rows)} layers, outputs {digest}")
for n in sorted(set(MISSING)):
    group = [r for r in rows if r["missing"] == n]
    print(f"missing {n}: {len(group):4d} layers, median {st.median(r['total'] for r in group):7.0f} us, mean {st.mean(r['total'] for r in group):7.0f}, "
          f"host {st.median(r['host'] for r in group):7.0f}, waits {st.median(r['w13'] for r in group):6.0f} and {st.median(r['w2'] for r in group):6.0f}")
for n in sorted({k[0] for k in host_table}):
    print(f"calls into the reader, {n} missing, us from the start of the layer")
    for (m, name, seen), times in sorted(host_table.items(), key=lambda kv: st.median(t[0] for t in kv[1])):
        if m == n and 2 * len(times) > sum(r["missing"] == n for r in rows):
            a, b = (st.median(t[k] for t in times) for k in (0, 1))
            print(f"  {a:8.1f} {b - a:7.1f}  {name} {seen + 1}")
pool.close()
