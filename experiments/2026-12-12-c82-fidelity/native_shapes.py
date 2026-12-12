"""Identify the affected native matmuls by changing only their leading batch dimension."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_answers
from hosted import require

# The first arm retains the exact group sizes of the independent batched replay.
ARMS = {
    "native": (),
    "hc": ("hc",),
    "wo_a": ("wo_a",),
    "router": ("router",),
    "hc_wo": ("hc", "wo_a"),
    "all": ("hc", "wo_a", "router", "head"),
}


def setup(net, stack):
    import torch
    import model
    original = model.F.linear
    einsum = torch.einsum
    observed = defaultdict(list)
    batch = width = start = 0

    def begin(_, args, kwargs):
        nonlocal batch, width, start
        start = kwargs.get("start_pos", 0)
        size, width = args[0].shape
        batch = size // len(ARMS)
        require(batch * len(ARMS) == size and batch in (8, 64), f"unexpected batch {size}")

    stack.callback(net.register_forward_pre_hook(begin, with_kwargs=True).remove)

    def partition(op, x, call):
        # Change only row grouping for a single matrix multiply. Keep each
        # request's sequence intact and use its actual row count at decode.
        result = []
        for v, separate in zip(x.chunk(len(ARMS)), ARMS.values(), strict=True):
            if op in separate:
                out = torch.cat([call(z) for z in v.chunk(batch)])
            else:
                out = call(v)
            if not result and start == 0:
                # A direct paired measurement on the native arm's input.
                # Reference 38 is item 4 among the 64 distractor histories.
                pos = 4 if batch == 64 else 0
                expected = call(v.chunk(batch)[pos])
                actual = out.chunk(batch)[pos]
                observed[width, op].append(torch.stack([
                    (expected != actual).sum().float(),
                    (expected.float() - actual.float()).abs().max()]))
            result.append(out)
        return torch.cat(result)

    def linear(x, w, bias=None):
        op = {(24, 20480): "hc", (384, 5120): "router", (129280, 5120): "head"}.get(tuple(w.shape))
        if op is None:
            return original(x, w, bias)
        require(x.numel() == len(ARMS) * batch * (1 if op == "head" else width) * w.shape[1],
                f"{op}: unexpected rows {tuple(x.shape)}")
        return partition(op, x, lambda z: original(z, w, bias))

    def grouped(equation, *args):
        if equation != "bsgd,grd->bsgr":
            return einsum(equation, *args)
        x, w = args
        return partition("wo_a", x, lambda z: einsum(equation, z, w))

    def finish():
        report = {}
        for (length, op), items in observed.items():
            nums = torch.stack(items).tolist()
            require(len(nums) == {"hc": 80, "router": 40, "wo_a": 40, "head": 1}[op],
                    f"length {length} {op}: incomplete observation")
            report.setdefault(length, {})[op] = dict(
                first=next((i for i, (n, _) in enumerate(nums) if n), None),
                calls=len(nums), affected=sum(n > 0 for n, _ in nums),
                changed=sum(int(n) for n, _ in nums), maximum=max(v for _, v in nums))
        require(all(set(report[n]) == {"hc", "wo_a", "router", "head"} for n in (15, 19)),
                "incomplete operation trace")
        return report

    stack.enter_context(patch.object(model.F, "linear", linear))
    stack.enter_context(patch.object(torch, "einsum", grouped))
    return list(ARMS), finish


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "standard", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    sys.exit(native_answers.run(args.snapshot, args.standard, args.out, setup=setup, arms=len(ARMS)))
