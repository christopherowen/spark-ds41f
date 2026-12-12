"""Audit expert and rank rounding at fixed single-request activations against FP64."""
import argparse
import hashlib
from contextlib import ExitStack
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
from hosted import require
import native_folds
import native_grid
import native_short
from native_trace import CASES


def table():
    # Packed E2M1. The first element occupies the low nibble.
    base = [0., .5, 1., 1.5, 2., 3., 4., 6.]
    values = base + [-x for x in base]
    return [[values[i % 16], values[i // 16]] for i in range(256)]


def reference(x, w, lut):
    import torch
    import model
    n, k = 5120, 2304
    require(x.shape == (1, k), f"unexpected W2 input {x.shape}")
    a, scales = model.act_quant(x.contiguous(), 32, model.scale_fmt, model.scale_dtype)
    vec = a.float().double().reshape(-1, 32) * scales.float().double().view(-1, 1)
    if w.dtype == torch.float4_e2m1fn_x2:
        require(w.shape == (n, k // 2) and w.scale.shape == (n, k // 32), "wrong FP4 geometry")
        mat = lut[w.view(torch.uint8).int()].view(n, k // 32, 32)
        mat.mul_(w.scale.float().double().unsqueeze(-1))
    else:
        require(w.dtype == torch.float8_e4m3fn and w.shape == (n, k)
                and w.scale.shape == (n // 32, k // 32), "wrong FP8 geometry")
        mat = w.float().double().view(n // 32, 32, k // 32, 32)
        mat.mul_(w.scale.float().double()[:, None, :, None])
    return mat.view(n, k).mv(vec.flatten())


def measure(block, data, lut):
    import torch
    import model
    layer = block.ffn

    def row(name):
        return data[f"{block.layer_id}.{name}"]

    x = row("feed_input")
    # Recover the gate's actual slot order on the original sequence length.
    weights, choices = layer.gate(x)
    sorted_ids, order = choices[-1].sort()
    require(torch.equal(sorted_ids.int(), row("choices")[-1]) and
            torch.equal(weights[-1].gather(-1, order), row("weights")[-1]), "router control changed")
    x = x[-1:]
    pieces, gold = [], []
    original = model.Linear.forward

    def observe(module, value):
        out = original(module, value)
        if value.shape[-1] == 2304 and module.weight.size(0) == 5120:
            pieces.append(native_folds.parts(value, module.weight))
            gold.append(reference(value, module.weight, lut))
        return out

    with patch.object(model.Linear, "forward", observe):
        outputs = [layer.experts[idx](x, w.view(1, 1)) for idx, w in
                   zip(choices[-1].tolist(), weights[-1], strict=True)]
        shared = layer.shared_experts(x)
    require(len(pieces) == len(outputs) + 1, "missing expert down projection")
    # The unmodified implementation adds experts in ID order, shared last.
    base = torch.zeros_like(x, dtype=torch.float32)
    for j in order.tolist():
        base += outputs[j]
    base += shared
    base = base.bfloat16()
    require(torch.equal(base[0], row("feed")[-1]), f"layer {block.layer_id}: native W2 sum changed")
    exact = torch.stack(gold).sum(0)
    require(bool(exact.isfinite().all()), "nonfinite dense result")
    stack = torch.stack(pieces)
    estimates = dict(whole=base)
    for (expert, rank), name in native_grid.MODES.items():
        estimates[f"{expert}{rank}"] = native_folds.combine(stack, name)
    stats = {}
    for key, value in estimates.items():
        diff = value[0].double() - exact
        stats[key] = dict(squared=float(diff.square().sum()), maximum=float(diff.abs().max()),
                          changed=int((value[0] != exact.bfloat16()).sum()))
    return dict(width=exact.numel(), energy=float(exact.square().sum()), stats=stats)


def summarize(rows):
    require(bool(rows), "empty expert study")
    n = sum(r["width"] for r in rows)
    energy = math.fsum(r["energy"] for r in rows)
    require(n > 0 and energy > 0, "missing expert values")
    totals = {}
    for arm in ("whole", "00", "01", "10", "11"):
        stats = [r["stats"][arm] for r in rows]
        squared = math.fsum(s["squared"] for s in stats)
        totals[arm] = dict(elements=n, rms=math.sqrt(squared / n), relative=math.sqrt(squared / energy),
                           maximum=max(s["maximum"] for s in stats),
                           improved=sum(r["stats"][arm]["squared"] < r["stats"]["00"]["squared"] for r in rows),
                           changed=sum(s["changed"] for s in stats))
    return totals


def run(snapshot, standard, out):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    canonical = native_grid.read(out.parent / "canonical.json")
    require(hashlib.sha256(standard.read_bytes()).hexdigest() == canonical["baseline"]
            and not out.exists(), "wrong input or nonempty output")
    native_grid.verify(canonical["rows"], fidelity.read(standard)["rows"])
    require(torch.cuda.device_count() == 1, "expected one isolated GPU")
    with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
        native_short.setup(snapshot, Path(work))
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        torch.set_default_dtype(torch.bfloat16)
        torch.set_num_threads(4)
        torch.manual_seed(33377335)
        weights = native_short.Weights(snapshot, stack)
        with torch.device("cuda"), torch.inference_mode():
            net = native_short.build(snapshot, tokenizer, weights)
            lut = torch.tensor(table(), dtype=torch.float64)
            rows = {}
            for i in CASES:
                path = out.parent / "trace" / f"{i}.safetensors"
                with safe_open(path, framework="pt", device="cuda:0") as capture:
                    require(capture.metadata()["history"] == canonical["rows"][i]["history"],
                            f"case {i}: incorrect activation history")
                    data = {k: capture.get_tensor(k) for k in capture.keys()}
                rows[i] = [measure(block, data, lut) for block in net.layers]
                require(len(rows[i]) == 40, "incomplete checkpoint")
                print("case", i, "layers", len(rows[i]), flush=True)
            totals = summarize([row for group in rows.values() for row in group])
            fidelity.save(out, dict(revision=fidelity.REVISION, rows=rows, totals=totals,
                                    peak=torch.cuda.max_memory_allocated()))
            for arm, summary in totals.items():
                print(arm, summary, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "standard", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.snapshot, args.standard, args.out)
