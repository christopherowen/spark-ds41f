"""Cross the remaining per-request reductions with the compressed-key projection."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_answers as answers
import native_shapes
from hosted import require

# Every arm keeps the four previously isolated matmuls per request.
ARMS = {
    "four": (),
    "compressor": ("compressor",),
    "reductions": ("mean", "sum"),
    "both": ("mean", "sum", "compressor"),
}


def setup(net, stack: ExitStack):
    import torch
    import model
    four = native_shapes.ARMS["all"]
    stack.enter_context(patch.object(native_shapes, "ARMS", dict.fromkeys(ARMS, four)))
    names, finish = native_shapes.setup(net, stack)
    linear = model.F.linear
    batch = width = 0

    def begin(_, args, kwargs):
        nonlocal batch, width
        n, width = args[0].shape
        batch = n // len(ARMS)
        require(n == batch * len(ARMS), "bad shape")

    stack.callback(net.register_forward_pre_hook(begin, with_kwargs=True).remove)
    counts = {}

    def partition(op, x, call):
        key = f"{op}-{width}-{x.shape[-1]}"
        counts[key] = counts.get(key, 0) + 1
        require(x.shape[0] == batch * len(ARMS), f"{op}: {x.shape}")
        parts = []
        for rows, separate in zip(x.chunk(len(ARMS)), ARMS.values(), strict=True):
            if op in separate:
                parts.append(torch.cat([call(t) for t in rows.chunk(batch)]))
            else:
                parts.append(call(rows))
        return torch.cat(parts)

    def compress(x, w, bias=None):
        if tuple(w.shape) != (512, 5120):
            return linear(x, w, bias)
        return partition("compressor", x, lambda z: linear(z, w, bias))

    def reduction(name):
        op = getattr(torch.Tensor, name)

        def evaluate(x, *args, **kwargs):
            dim = args[0] if args else kwargs.get("dim")
            if (dim == -1 and x.ndim >= 3 and x.shape[0] == batch * len(ARMS)
                    and x.shape[-1] in (512, 5120, 20480)):
                return partition(name, x, lambda z: op(z, *args, **kwargs))
            return op(x, *args, **kwargs)

        return evaluate

    stack.enter_context(patch.object(model.F, "linear", compress))
    for op in ("mean", "sum"):
        stack.enter_context(patch.object(torch.Tensor, op, reduction(op)))

    def summary():
        require({k.split("-")[0] for k in counts} == {"mean", "sum", "compressor"},
                f"incomplete intervention: {counts}")
        return dict(checks=finish(), calls=counts)

    return names, summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "standard", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    sys.exit(answers.run(args.snapshot, args.standard, args.out, setup=setup, arms=len(ARMS)))
