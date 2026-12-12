"""Separate four-way attention and expert reductions on the original 1017 Transformer.

Every arm reads the same unaltered prompts. The native arm retains the
checkpoint GEMMs. Compare it with a separate run before drawing conclusions.
No part of this experiment is imported by a serving profile.
"""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_answers
from hosted import require

# Each model copy chooses the point where a BF16 result becomes visible.
# The shared expert has the final slot in a rank-local MoE fold.
ARMS = {
    "native": ("whole", "whole"),
    "attention": ("early", "whole"),
    "experts": ("whole", "early"),
    "both": ("early", "early"),
    "late_local": ("early", "local"),
    "late_global": ("early", "global"),
    "wide_attention": ("global", "early"),
    "wide_both": ("global", "global"),
}


def parts(x, w):
    """Use the original quantized operands and block scaling on each quarter of K."""
    import torch
    import model
    import kernel

    m, k = x.shape
    n = w.size(0)
    fp4 = w.dtype == torch.float4_e2m1fn_x2
    require(k in (2304, 8192) and n == 5120 and w.size(1) == k // (2 if fp4 else 1)
            and (fp4 or w.dtype == torch.float8_e4m3fn), "unexpected projection layout")
    shard = k // 4
    fn = kernel.fp4_gemm_kernel if fp4 else kernel.fp8_gemm_kernel
    gemm = fn(n, shard, 32, out_dtype=kernel.FP32, scale_dtype=kernel.FE8M0)
    q, s = model.act_quant(x.contiguous(), 32, model.scale_fmt, model.scale_dtype)
    result = torch.empty(4, m, n, device=x.device, dtype=torch.float32)
    for y, a, scale, b, weight_scale in zip(result, q.chunk(4, 1), s.chunk(4, 1),
                                             w.chunk(4, 1), w.scale.chunk(4, 1), strict=True):
        packed = b.view(torch.uint8).contiguous().view(w.dtype)
        gemm(a.contiguous(), packed, y, scale.contiguous(), weight_scale.contiguous())
    return result


def add_ranks(p):
    require(len(p) == 4, "expected four rank contributions")
    return ((p[0] + p[1]) + p[2]) + p[3]


def combine(p, mode):
    """Input shape [route including shared, rank, row, hidden]."""
    require(mode in ("early", "local", "rank", "global"), f"unexpected fold {mode}")
    total = None
    for value in p:
        if mode in ("early", "rank"):
            value = value.bfloat16().float()
        total = value if total is None else total + value
    if mode in ("early", "local"):
        total = total.bfloat16().float()
    return add_ranks(total).bfloat16()


def route_report(changes):
    report = {}
    for n, items in changes.items():
        require(len(items) == 40, f"length {n}: incomplete gate trace")
        report[n] = {}
        # A change in the membership of a route can amplify a small
        # input difference. Order within the same six experts is irrelevant.
        for j, name in enumerate(ARMS):
            values = [rows[j] for rows in items]
            import torch
            different = torch.stack(values, dim=1).cpu().tolist()
            report[n][name] = [
                dict(first=next((k for k, v in enumerate(row) if v), None), changed=sum(row))
                for row in different
            ]
    return report


def setup(net, stack):
    import torch
    import model

    original = model.Linear.forward
    output = model.RowParallelLinear.forward
    partial = None
    count = len(ARMS)
    changes = {}

    def attention(layer, x):
        n = len(x) // count
        require(n * count == len(x) and layer.bias is None, "unaligned WO-B input batch")
        native = output(layer, x)
        y = []
        for batch, target, (mode, _) in zip(x.split(n), native.split(n), ARMS.values(), strict=True):
            if mode == "whole":
                y.append(target)
                continue
            p = parts(batch.reshape(-1, 8192), layer.weight)
            if mode == "early":
                p = p.bfloat16().float()
            y.append(add_ranks(p).bfloat16().view_as(target))
        return torch.cat(y)

    def linear(layer, x):
        nonlocal partial
        result = original(layer, x)
        if x.size(-1) == 2304 and layer.weight.size(0) == 5120:
            require(partial is None and x.ndim == 2 and layer.bias is None, "unexpected W2 call")
            partial = parts(x, layer.weight)
        return result

    def moe(layer, x, image_mask=None):
        # Keep the native dispatch, top-k and expert math. Keep the four
        # unrounded down-projection contributions as well, in gate slot order.
        nonlocal partial
        require(image_mask is None and layer.experts_start_idx == 0
                and layer.experts_end_idx == layer.n_routed_experts == 384, "unexpected expert plan")
        shape = x.shape
        x = x.view(-1, layer.dim)
        m = len(x) // count
        require(len(x) == count * m, "unaligned MoE input batch")
        weights, ids = layer.gate(x, None)
        if shape[1] > 1:
            routes = ids.view(count, -1, shape[1], ids.size(-1))[:, :, -1].sort(-1).values
            trace = changes.setdefault(shape[1], [])
            require(layer.layer_id == len(trace), "unexpected layer ordering")
            trace.append((routes != routes[:1]).any(-1))
        y = torch.zeros_like(x, dtype=torch.float32)
        topk = ids.shape[-1]
        pieces = torch.empty(topk + 1, 4, len(x), layer.dim, dtype=torch.float32, device=x.device)
        counts = torch.bincount(ids.flatten(), minlength=layer.n_routed_experts).tolist()
        for i, size in enumerate(counts):
            if size:
                idx, slot = torch.where(ids == i)
                y[idx] += layer.experts[i](x[idx], weights[idx, slot, None])
                require(partial is not None, f"missing W2 at expert {i}")
                pieces[slot, :, idx] = partial.transpose(0, 1)
                partial = None
        y += layer.shared_experts(x)
        require(partial is not None, "missing shared contribution")
        pieces[topk].copy_(partial)
        partial = None
        result = []
        for native, p, (_, mode) in zip(y.split(m), pieces.split(m, dim=2), ARMS.values(), strict=True):
            result.append(native.bfloat16() if mode == "whole" else combine(p, mode))
        return torch.cat(result).view(shape)

    stack.enter_context(patch.object(model.Linear, "forward", linear))
    stack.enter_context(patch.object(model.RowParallelLinear, "forward", attention))
    stack.enter_context(patch.object(model.MoE, "forward", moe))
    return list(ARMS), lambda: route_report(changes)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "standard", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    sys.exit(native_answers.run(args.snapshot, args.standard, args.out, setup=setup, arms=len(ARMS)))
