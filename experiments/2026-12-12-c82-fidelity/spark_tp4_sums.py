"""Isolated TP4 experiment. No ordinary profile imports this module.

Use the real gate, activation scale, packed weights, kernels and row layout.
Keep the seven expert contributions in gate order. Only the diagnostic pays
for a spare down buffer, a torch sum and (for a wide fold) an FP32 collective.
"""
import copy
import importlib.abc
import importlib.machinery
import sys

MOE = "spark_ds41.tilelang.moe"
MODEL = "spark_ds41.model.moe"
LINEAR = "spark_ds41.tilelang.linear"
SP = "spark_ds41.model.sp_prefill"


def require(condition, reason):
    if not condition:
        raise RuntimeError(f"TP4 arithmetic diagnostic: {reason}")


def fp32(call):
    fn, args, kwargs = call
    return fn, args, dict(kwargs, out_dtype="float32")


def target(experts, topk):
    require((experts, topk) in {(384, 6), (128, 3)},
            f"unexpected expert layout {experts} / {topk}")
    return experts == 384


def mark_shared(module):
    layer = module.DeepseekV4MoE
    init = layer.__init__

    def construct(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if target(self.n_routed_experts, self.n_activated_experts):
            self.shared_experts.down_proj._sum_probe = True

    layer.__init__ = construct


def shared_projection(linear):
    declare = linear._declare_block32
    apply = linear._apply_block32
    torch = linear.torch

    def kernels(layer, *args, **kwargs):
        declare(layer, *args, **kwargs)
        if not getattr(layer, "_sum_probe", False):
            return
        n, k = layer.weight.shape
        require((n, k) == (5120, 576), f"shared W2 shape {n} x {k}")
        table = linear._block32_kernels(n, k)
        require(set(table) == {"decode", "prefill"}, f"shared W2 kernels {sorted(table)}")
        wide = {"decode": {height: fp32(call) for height, call in table["decode"].items()},
                "prefill": fp32(table["prefill"])}

        def bind():
            for name, kernel in linear._launch(wide).items():
                setattr(layer, "tilelang_" + name, kernel)

        linear.prepare.declare(lambda: linear._calls(wide), bind=bind)

    def project(layer, x, **kwargs):
        if not getattr(layer, "_sum_probe", False):
            return apply(layer, x, **kwargs)
        require(not kwargs and layer.tilelang_groups == 1, "unexpected shared W2 layout")
        y = torch.empty((*x.shape[:-1], 5120), device=x.device, dtype=torch.float32)
        linear._block32_linear(layer, x, y, linear.current_preallocated_workspace())
        return y

    linear._declare_block32 = kernels
    linear._apply_block32 = project


def routed_projection(plan, torch):
    kernels = plan.kernels
    run = plan.run_routed

    def calls(self):
        table = kernels(self)
        if not target(self.num_experts, self.topk):
            return table
        require((self.hidden, self.intermediate) == (5120, 576),
                f"routed W2 shape {self.hidden} x {self.intermediate}")
        require("down" in table, "missing routed W2")
        return {k: fp32(v) if k.endswith("down") else v for k, v in table.items()}

    def precise(self, *args, **kwargs):
        # Keep the original BF16 alias between the first GEMM and SwiGLU.
        # Only the last launch receives an independent, wider destination.
        if not target(self.num_experts, self.topk):
            return run(self, *args, **kwargs)
        wide = None

        def select(rows):
            gate, activation, down = self._kernels_for(rows)

            def project(*operands):
                nonlocal wide
                require(wide is None, "more than one routed W2 per dispatch")
                wide = torch.empty_like(operands[-1], dtype=torch.float32)
                down(*operands[:-1], wide)

            return gate, activation, project

        local = copy.copy(self)
        local._kernels_for = select
        dispatch, layout, narrow = run(local, *args, **kwargs)
        require(wide is not None and wide.shape == narrow.shape, "missing routed W2")
        return dispatch, layout, wide

    plan.kernels = calls
    plan.run_routed = precise


def sum_routes(y, positions, shared):
    """Accumulate the already-weighted rows in slot order and add shared last."""
    acc = None
    for indices in positions.unbind(1):
        contribution = y.index_select(0, indices.clamp_min(0)).float()
        contribution.masked_fill_((indices < 0).unsqueeze(1), 0)
        if acc is None:
            acc = contribution
        else:
            acc.add_(contribution)
    return acc.add_(shared.float())


def distribute(sp, project, rows, padded, shape, dtype, device, then, torch, group):
    # SP normally invokes project() on different slices in different rank
    # orders. Never issue collectives in those callbacks. Do one full sum
    # and hand the local rows back in the format expected by mHC.
    require(sp is not None and (sp.num_tokens, sp.padded_rows, sp.world_size)
            == (rows, padded, 4), f"SP rows={rows} padded={padded} outside TP4")
    require(dtype == torch.bfloat16 and tuple(shape) == (5120,), "unexpected SP output")
    partial = torch.empty((rows, *shape), device=device, dtype=torch.float32)
    project(0, rows, partial)
    if then is not None:
        then()
    local = sp.local_slice(group.all_reduce(partial).bfloat16())
    if not sp.unreduced:
        return local
    parts = local.new_zeros((4, *local.shape))
    parts[0].copy_(local)
    return parts


def scatter(module):
    def reduce(project, rows, padded_rows, row_shape, dtype, device, then=None):
        from vllm.distributed import get_tp_group
        return distribute(module.current(), project, rows, padded_rows, row_shape,
                          dtype, device, then, module.torch, get_tp_group())

    module.project_reduce_scatter_current = reduce


def attach(moe, arm):
    torch = moe.torch
    wide_experts, wide_rank = arm[1] == "1", arm[2] == "1"
    if wide_experts:
        routed_projection(moe.MoeExpertsV41Plan, torch)
    seen = set()
    original = moe.MoeDispatchV41Plan.combine

    def combine(self, y, layout, out, topk_weights=None, shared=None, start=0, stop=None):
        from vllm.distributed import get_tp_group

        if not target(self.num_experts, self.topk):
            return original(self, y, layout, out, topk_weights, shared, start, stop)
        dtype = torch.float32 if wide_experts else torch.bfloat16
        require(shared is not None and topk_weights is None and self.topk == 6,
                "expected six preweighted routes and a shared expert")
        require(y.dtype == shared.dtype == dtype,
                f"arm={arm} routed={y.dtype} shared={shared.dtype} expected={dtype}")
        pos = layout["route_pos"]
        stop = len(pos) if stop is None else stop
        require(0 <= start <= stop <= len(pos) and len(out) == stop - start,
                f"combine rows {start}:{stop} of {len(pos)} into {len(out)}")
        total = sum_routes(y, pos[start:stop], shared[start:stop])
        if wide_rank:
            require(start == 0 and stop == len(pos), "partial rank reduction")
            if out.dtype == torch.bfloat16:
                # The ordinary runner still all-reduces its BF16 output.
                # Place the complete sum on just one rank for that reduction.
                group = get_tp_group()
                require(group.world_size == 4, "expected TP4")
                result = group.all_reduce(total)
                if group.rank_in_group == 0:
                    out.copy_(result)
                else:
                    out.zero_()
            else:
                require(out.dtype == torch.float32, "unexpected wide destination")
                out.copy_(total)  # distribute() performs the reduction
        else:
            require(out.dtype == torch.bfloat16, "expected narrow fold")
            out.copy_(total)
        if not torch.cuda.is_current_stream_capturing():
            site = (len(pos) > 128, out.dtype)
            if site not in seen:
                seen.add(site)
                print(f"TP4_SUM arm={arm} rows={len(pos)} W2={dtype} out={out.dtype}", flush=True)
        return out

    moe.MoeDispatchV41Plan.combine = combine


class Monitor(importlib.abc.MetaPathFinder):
    def __init__(self, hooks):
        self.hooks = hooks

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.hooks:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        previous = spec.loader.exec_module

        def load(module):
            previous(module)
            self.hooks[fullname](module)

        spec.loader.exec_module = load
        return spec


def install(arm):
    require(len(arm) == 3 and set(arm) <= {"0", "1"}, f"invalid precision arm {arm!r}")
    if any(isinstance(item, Monitor) for item in sys.meta_path):
        return
    if arm[0] == "1":
        import spark_projection_check
        spark_projection_check.install()
    hooks = {MOE: lambda module: attach(module, arm)}
    if arm[1] == "1":
        hooks[MODEL] = mark_shared
        hooks[LINEAR] = shared_projection
    if arm[2] == "1":
        hooks[SP] = scatter
    require(not hooks.keys() & sys.modules.keys(), "monitor loaded too late")
    sys.meta_path.insert(0, Monitor(hooks))
