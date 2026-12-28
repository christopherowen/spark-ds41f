"""One Spark's prompt expert kernels at 64 and at 96 rows a tile: time and output bits, no engine.

    heights.py ROUNDS ROWS[,ROWS...]

The plan has the one-Spark engine's sizes: 384 experts, six a row, a table of slots. "strips" is the path of a layer that has to read
experts, "tickets" that of a layer that has them all. Experts hold random bytes; some are popular and some are not (log-normal, sigma 1)."""
import statistics as st, sys

import torch

from spark_ds41.expert_slots.cache import ExpertPackMeta, GlobalExpertSlotPool, _scatter_valid_routes_bf16
from spark_ds41.tilelang import linear, moe

ROUNDS, SIZES = int(sys.argv[1]), [int(r) for r in sys.argv[2].split(",")]
E, TOPK, HIDDEN, INTER = 384, 6, 5120, 2304
device = torch.device("cuda", 0)
torch.cuda.init()
gen = torch.Generator(device).manual_seed(20261228)


def make(start):
    moe.TALL_SLOT_PREFILL_ROWS = start
    plan = moe.MoeExpertsV41Plan(E, TOPK, HIDDEN, INTER, swiglu_limit=10.0, out_dtype=torch.bfloat16, idx_dtypes=(torch.int64,),
                                 world_size=1, num_slots=E, slot_map=True)
    used = {k: v for k, v in plan.kernels().items() if k.startswith(("prefill_", "tall_"))}
    dispatches = tuple((plan.tall_dispatch or plan.prefill_dispatch).values())
    plan.kernels, plan._dispatches = lambda: used, lambda: dispatches
    plan.declare_kernels()
    return plan


plans = {64: make(1), 96: make(min(SIZES))}  # from one row on: below the 32-row tiles, which means none
assert not plans[64].tall_dispatch and plans[96].tall_dispatch
meta = ExpertPackMeta.from_plan(plans[64])
pool = GlobalExpertSlotPool(meta, total_slots=E, slot_memory="device", device=device)
pool._ensure_allocated()
none = [(torch.zeros(E * n * k + 1, dtype=torch.int32, device=device), torch.zeros(1, dtype=torch.uint32, device=device))
        for n, k in ((meta.n_blocks_13, meta.k_blocks_13), (meta.n_blocks_2, meta.k_blocks_2))]
weights = tuple(w[:3] + none[i] + w[5:] for i, w in enumerate(pool.weights))
for role in pool.weights:
    for t in role:
        if t is not None:
            for part in t.reshape(-1).view(torch.uint8).split(1 << 28):
                part.random_(0, 256, generator=gen)
slot_of = torch.arange(E, dtype=torch.int32, device=device)
popularity = torch.randn(E, device=device, generator=gen)
print(f"{'rows':>6s} {'path':8s} {'64, ms':>8s} {'96, ms':>8s} {'change':>7s}  {'work space, MiB':>16s}  bits")
for rows in SIZES:
    noise = -torch.log(-torch.log(torch.rand(rows, E, device=device, generator=gen).clamp(1e-20, 1 - 1e-7)))
    ids = (popularity + noise).topk(TOPK, -1).indices
    del noise
    x = linear.cast_mxfp8(torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device=device, generator=gen))
    route_weights = torch.softmax(torch.randn(rows, TOPK, device=device, generator=gen), -1)
    shared = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device=device, generator=gen)
    size = {h: moe.workspace_bytes(p.workspace_specs(rows, torch.int64)) for h, p in plans.items()}
    workspace = torch.empty(max(size.values()), dtype=torch.uint8, device=device)
    for path in ("strips", "tickets"):
        spent, got = {64: [], 96: []}, {}
        for turn in range(ROUNDS + 2):
            for h in (64, 96) if turn % 2 else (96, 64):
                plan = plans[h]
                assert plan.tile_height(rows) == h
                shape = (plan.num_strips, rows * TOPK, plan.strip_cols) if path == "strips" else (rows, HIDDEN)
                out = torch.zeros(shape, dtype=torch.bfloat16, device=device)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                a.record()
                if path == "strips":
                    plan.run_stripped_scatter(x, ids, route_weights, weights, out, _scatter_valid_routes_bf16, workspace=workspace, expert_to_slot=slot_of)
                else:
                    assert plan.can_run_l2_ticket_direct(rows)
                    plan.run_l2_ticket_direct(x, ids, route_weights, weights, out, workspace=workspace, shared=shared, expert_to_slot=slot_of)
                b.record()
                torch.cuda.synchronize()
                if turn > 1:
                    spent[h].append(a.elapsed_time(b))
                elif turn == 0:
                    got[h] = out
                del out
        old, new = st.median(spent[64]), st.median(spent[96])
        same = torch.equal(got[64].view(torch.int16), got[96].view(torch.int16))
        print(f"{rows:6d} {path:8s} {old:8.2f} {new:8.2f} {100 * (new / old - 1):+6.1f}%  {size[64] >> 20:7d} {size[96] >> 20:8d}  {'same' if same else 'DIFFERENT'}",
              flush=True)
