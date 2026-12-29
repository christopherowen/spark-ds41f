"""One Spark's prompt experts alone, 384 experts of real or drawn weights and uneven routes, 96 rows a tile.   expert_kernels.py panels|copy|whole|agree|steady|discard [ROWS...]

`panels`  the gate and up kernel in other launch orders: `swizzle_panel` column blocks of 12 are launched for one row of tiles before the next row follows. Served: 8. 12 is all of a row.
          Once with all experts in the layout and once with every second one, as in a wave.
`copy`    a layer in two waves with its join: the down kernel's rows in place (`base`, served by this checkout) against the copy of before. The bytes of both strips and of the output count.
`whole`   a layer that has all its experts in memory: today's ticket path (`base`) against one wave in strips, in place, with its join.
`agree`   no timing: which rows do the ways of that layer write differently? Tickets, one wave, two waves, one strip after the other through `run`, each three times, the second time
          with other bytes in the scratch before it. For every way that differs from the tickets: how many rows, and the experts that these rows have in common.
`steady`  no timing: which way is wrong? The sum is computed again with PyTorch from the experts' result rows, in the order of the experts, and every way runs 12 times against it: the
          tickets, the tickets without `discard` and with it in the last piece of the columns only, one wave, two waves. For the first value that is wrong: the orders of adding that give what
          the way wrote.
`discard` the time of these three ticket kernels, as a whole layer.
"""
import itertools, sys

import torch

import ab
from base import fit, sources
from expert_tiers import EXPERTS, HIDDEN, TOPK, weights_of
from spark_ds41.expert_slots.cache import _make_combine_route_pos, _scatter_valid_routes_bf16
from spark_ds41.tilelang import moe, prepare
from spark_ds41.tilelang.linear import cast_mxfp8
from vllm.config import VllmConfig, set_current_vllm_config

D, INTER = "cuda", 2304
ROWS = {"panels": (8192, 32816), "copy": (2048, 8192, 32816), "whole": (2048, 8192, 32816), "steady": (2048, 2048, 1300, 3072, 8192), "discard": (2048, 8192, 32816), "agree": (600, 1024, 1300, 1535, 1536, 1800, 2047, 2048, 2048, 2048, 2049, 3072, 4096, 6144, 8192)}
PANELS = (2, 3, 4, 6, 12)


def make_plan(everything):
    plan = moe.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, INTER, swiglu_limit=10.0, idx_dtypes=(torch.int64,), num_slots=EXPERTS, narrow_codes=True, slot_map=True, world_size=1)
    used = {k: v for k, v in plan.kernels().items() if k.startswith(("prefill_", "tall_"))}
    dispatches = tuple(plan.tall_dispatch.values())
    if not everything:
        plan.kernels, plan._dispatches = lambda: used, lambda: dispatches
    plan.declare_kernels()
    return plan, used


class Copied:
    """The strips as they were written before: down into the plan's own buffer, then every row copied to its strip. Asked for the next strip, it launches the copy of the last one."""

    def __init__(self, plan, buffer, strips, route_pos):
        self.plan, self.strips, self.route_pos = plan, strips, route_pos
        self.y = buffer.view(-1)[: strips[0].numel()].view(strips[0].shape)

    def copy(self, strip):
        _scatter_valid_routes_bf16(self.y, self.route_pos, self.strips[strip], self.plan.strip_cols)

    def __getitem__(self, strip):
        if strip:
            self.copy(strip - 1)
        return self.y


def agree(plan, tokens, ids, routed, weights, space, shared, slot_of, out, layer, note):
    rest = dict(workspace=space, shared=shared, expert_to_slot=slot_of)
    ways = {
        "tickets": lambda: plan.run_l2_ticket_direct(tokens, ids, routed, weights, out, **rest),
        "one wave": lambda: layer(1, False),
        "two waves": lambda: layer(2, False),
        "run": lambda: plan.run(tokens, ids, routed, weights, out, **rest),
    }
    if not plan._uses_column_strips(note["rows"]):
        del ways["one wave"], ways["two waves"]
    if not plan.can_run_l2_ticket_direct(note["rows"]):
        return print(note["rows"], "no tickets", flush=True)
    print(note["rows"], "rows,", plan.tile_height(note["rows"]), "a tile, strips:", plan._uses_column_strips(note["rows"]))
    bits = {}
    for name, way in ways.items():
        for n in range(3):
            space.fill_(0xA5 if n == 1 else 0)  # nothing may come from what was in the scratch before
            out.fill_(float("nan"))
            way()
            torch.cuda.synchronize()
            bits[name, n] = out.view(torch.int16).clone()
    first = bits["tickets", 0]
    print(note["rows"], "one wave, two waves and run:", "the same bytes" if len({hash(b.cpu().numpy().tobytes()) for (name, n), b in bits.items() if name != "tickets"}) == 1 else "differ among themselves")
    for (name, n), got in bits.items():
        rows = (got != first).any(1).nonzero().flatten()
        text = "the same bytes"
        if rows.numel():
            seen = torch.bincount(ids[rows].flatten(), minlength=EXPERTS)
            most = seen.topk(3)
            away = (got[rows].view(torch.bfloat16).float() - first[rows].view(torch.bfloat16).float()).abs()
            text = (f"{rows.numel()} rows differ, first {rows[:6].tolist()}, {(got != first).sum().item()} values, columns {(got != first).any(0).nonzero().flatten()[[0, -1]].tolist()}, "
                    f"at most {away.max().item():.3g}; experts in most of them {most.indices.tolist()} in {most.values.tolist()}")
        print(note["rows"], name, n, text, flush=True)


def ticket_kernels(plan):
    """The served ticket kernel for many rows, and two that treat a finished row's sums in the L2 cache otherwise: they stay there, or go only after the last piece of the columns.
    In between the next piece overwrites them, so nothing is written back for want of the `discard`."""
    make, args, options = plan.kernels()["tall_down_l2_ticket"]
    header, line = moe._W2_L2_TICKET_HEADER, next(l for l in moe._W2_L2_TICKET_HEADER.splitlines() if "discard.global.L2" in l)
    kernels = {"tickets": plan.tall_down_l2_ticket}
    try:
        for name, other in (("tickets without discard", ""), ("tickets, discard in the last piece", line.replace("if (lane < 8)", "if (is_last_sub && lane < 8)"))):
            assert other != line
            moe._W2_L2_TICKET_HEADER = header.replace(line, other)
            kernels[name] = make(*args, **options)
    finally:
        moe._W2_L2_TICKET_HEADER = header
    return kernels


def with_kernel(plan, kernel, *args, **rest):
    served, plan.tall_down_l2_ticket = plan.tall_down_l2_ticket, kernel
    try:
        plan.run_l2_ticket_direct(*args, **rest)
    finally:
        plan.tall_down_l2_ticket = served


def steady(plan, kernels, tokens, ids, routed, weights, space, shared, slot_of, out, layer, strips, joined, note):
    rows = note["rows"]
    if plan.tile_height(rows) != 96:
        return print(rows, "not 96 rows a tile", flush=True)

    strips.fill_(float("nan")); layer(1, False); torch.cuda.synchronize()
    routes = torch.cat(list(strips), 1).clone()  # one BF16 row a route
    strips.fill_(float("nan")); layer(2, False); torch.cuda.synchronize()
    again = torch.cat(list(strips), 1)
    print(rows, "result rows of one wave and of two:", "the same bytes" if torch.equal(routes.view(torch.int16), again.view(torch.int16)) else "DIFFERENT", flush=True)
    del again
    right = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=D)
    for at in range(0, rows, 1024):
        parts = routes[joined[at:at + 1024].long()].float()
        total = parts[:, 0]
        for k in range(1, TOPK):
            total = total + parts[:, k]
        right[at:at + 1024] = (total + shared[at:at + 1024].float()).bfloat16()
    ways = {**{name: lambda k=k: with_kernel(plan, k, tokens, ids, routed, weights, out, workspace=space, shared=shared, expert_to_slot=slot_of) for name, k in kernels.items()}, "one wave": lambda: layer(1, False), "two waves": lambda: layer(2, False)}
    for name, way in ways.items():
        found, shown = [], None
        for n in range(12):
            out.fill_(float("nan")); way(); torch.cuda.synchronize()
            wrong = out.view(torch.int16) != right.view(torch.int16)
            found.append(int(wrong.any(1).sum()))
            if found[-1] and shown is None:
                row, col = (int(v) for v in wrong.nonzero()[0])
                parts, value = routes[joined[row].long(), col].float().cpu(), out[row, col].item()
                orders = [o for o in itertools.permutations(range(TOPK)) if (sum((parts[i] for i in o[1:]), parts[o[0]]) + shared[row, col].float().cpu()).bfloat16().item() == value]
                bands = torch.unique(wrong.nonzero()[:, 1] // 256).tolist()
                shown = (f"; first at row {row}, column {col}: {value} for {right[row, col].item()}, result rows {[round(v, 6) for v in parts.tolist()]}, shared {shared[row, col].item():.6f}, "
                         f"orders that give it: {len(orders)} of 720 {orders[:2]}; {int(wrong.sum())} values in {len(bands)} of {HIDDEN // 256} pieces of 256 columns {bands[:8]}, "
                         f"experts of the row {sorted(ids[row].tolist())}")
        print(rows, f"{name}: rows wrong in each run {found}{shown or ''}", flush=True)


def main():
    mode = sys.argv[1]
    ab.HOST_US, ab.PAIRS = 2000, 4
    gen = torch.Generator(device=D).manual_seed(29)
    with set_current_vllm_config(VllmConfig()):
        plan, used = make_plan(mode in ("agree", "steady", "discard"))
        kernels = ticket_kernels(plan) if mode in ("steady", "discard") else None
        weights = plan.prepare_weights(*weights_of(INTER, gen))
        torch.cuda.empty_cache()
        slot_of = torch.arange(EXPERTS, dtype=torch.int32, device=D)
        if mode == "panels":
            make, args, options = used["tall_gate_up"]
            print("served:", options)
            calls = {"served": options, **{f"panel{p}": {**options, "swizzle_panel": p} for p in PANELS}}
            prepare.declare(lambda: [prepare.call(make, *args, **o) for o in calls.values()])  # compiled side by side
            kernels = {name: make(*args, **o) for name, o in calls.items()}
            print(sources(kernels), fit(kernels), flush=True)
        popularity = torch.randn(EXPERTS, device=D, generator=gen)
        for rows in [int(r) for r in sys.argv[2:]] or ROWS[mode]:
            assert mode in ("agree", "steady") or plan.tile_height(rows) == 96 and plan._uses_column_strips(rows)
            noise = -torch.log(-torch.log(torch.rand(rows, EXPERTS, device=D, generator=gen).clamp(1e-20, 1 - 1e-7)))
            ids = (popularity + noise).topk(TOPK, -1).indices
            del noise
            tokens = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device=D) * 0.5).bfloat16())
            routed = torch.softmax(torch.randn((rows, TOPK), generator=gen, device=D), -1)
            shared = torch.randn((rows, HIDDEN), generator=gen, device=D).bfloat16()
            specs = plan.workspace_specs(rows, torch.int64)
            space = torch.empty(moe.workspace_bytes(specs), dtype=torch.uint8, device=D)
            buffers, dispatch = moe.carve(space, specs), plan._dispatch_for(rows, torch.int64)
            routes = torch.arange(rows * TOPK, dtype=torch.int32, device=D).view(rows, TOPK)
            joined = _make_combine_route_pos(ids, ids >= 0, routes.flatten(), plan, EXPERTS)  # the engine's order: by expert, as the ticket path adds
            counts = torch.bincount(ids.flatten(), minlength=EXPERTS)
            note = dict(mode=mode, rows=rows, tiles=int((counts + 95).div(96, rounding_mode="floor").sum()))
            if mode == "panels":
                held = len(dispatch.workspace_specs(rows))
                hq, h_sf, _ = buffers[held:]
                for experts, wave in (("all", ids), ("half", torch.where(ids % 2 == 0, ids, -1))):
                    layout = dispatch.dispatch(wave, routed, buffers[:held], expert_to_slot=slot_of, rank_by_expert=False)
                    given = (tokens.values, tokens.scales.view(torch.uint32), *plan._present_weight(weights[0], torch.device(D)), layout["order"], layout["tile_expert"], layout["layout_weights"], hq, h_sf)
                    ab.compare({n: (lambda i, k=k: k(*given)) for n, k in kernels.items()}, "served", lambda i: [hq, h_sf], count=1, states=("cold",), note=dict(note, experts=experts))
                continue
            strips = torch.empty((plan.num_strips, rows * TOPK, plan.strip_cols), dtype=torch.bfloat16, device=D)
            out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=D)

            def layer(waves, copied):
                for w in range(waves):
                    wave = torch.where(ids % waves == w, ids, -1)
                    into = Copied(plan, buffers[-1], strips, torch.where(wave >= 0, routes, -1)) if copied else strips
                    last, layout = plan.run_stripped_scatter(tokens, wave, routed, weights, into, _scatter_valid_routes_bf16, workspace=space, expert_to_slot=slot_of)
                    if copied:
                        into.copy(plan.num_strips - 1)
                for s in range(plan.num_strips):
                    last.combine(strips[s], {"route_pos": joined, "layout_weights": layout["layout_weights"]}, out, shared=shared, col_offset=s * plan.strip_cols)

            if mode == "agree":
                agree(plan, tokens, ids, routed, weights, space, shared, slot_of, out, layer, note)
                continue
            if mode == "steady":
                steady(plan, kernels, tokens, ids, routed, weights, space, shared, slot_of, out, layer, strips, joined, note)
                continue
            if mode == "copy":
                arms, written = {"base": lambda i: layer(2, False), "copied": lambda i: layer(2, True)}, [strips, out]
            elif mode == "discard":
                rest = dict(workspace=space, shared=shared, expert_to_slot=slot_of)
                arms = {"base" if n == "tickets" else n: lambda i, k=k: with_kernel(plan, k, tokens, ids, routed, weights, out, **rest) for n, k in kernels.items()}
                written = [out]
            else:
                assert plan.can_run_l2_ticket_direct(rows)
                tickets = lambda i: plan.run_l2_ticket_direct(tokens, ids, routed, weights, out, workspace=space, shared=shared, expert_to_slot=slot_of)
                arms, written = {"base": tickets, "strips": lambda i: layer(1, False), "strips_copied": lambda i: layer(1, True)}, [out]
            ab.compare(arms, "base", lambda i: written, count=1, states=("cold",), note=note)


main()
