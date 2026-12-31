"""Compare the two policies with full four-stream projections on real token IDs."""

from screen import nearest
import json
import sys
import time
from types import SimpleNamespace

import torch
from safetensors import safe_open


def oracle(x, fn, scale, base, norm, dtype):
    x = x.to(dtype)
    h4 = x.repeat(1, 4)
    coeff = h4 @ fn.to(dtype).T
    coeff *= torch.rsqrt(h4.square().mean(1, keepdim=True) + 1e-20)
    coeff *= scale.to(dtype)[[0] * 4 + [1] * 4 + [2] * 16]
    coeff += base.to(dtype)
    pre, post, comb = coeff.split((4, 4, 16), dim=1)
    mix = comb.reshape(-1, 4, 4).softmax(-1) + 1e-6
    for i in range(20):
        if i:
            mix /= mix.sum(-1, keepdim=True) + 1e-6
        mix /= mix.sum(1, keepdim=True) + 1e-6
    target = torch.cat((pre.sigmoid() + 1e-6, 2 * post.sigmoid(), mix.flatten(1)), 1)
    y = x * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-20) * norm.to(dtype)
    return target, nearest(y) if dtype == torch.float64 else y.bfloat16()


def main():
    from vllm.v1.worker.workspace import init_workspace_manager
    from spark_ds41.tilelang import mhc
    from spark_ds41.tilelang.embedding_mix import build_table, entry

    device = torch.device("cuda:0")
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    init_workspace_manager(device)
    with safe_open(sys.argv[1], framework="pt", device="cpu") as f:
        rows = f.get_tensor("embed.weight").clone().to(device)
    with safe_open(sys.argv[2], framework="pt", device="cpu") as f:
        def read(name):
            return f.get_tensor("layers.0." + name).clone().to(device)

        fn, base, scale, norm = map(read, (
            "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "attn_norm.weight"
        ))
    cfg = SimpleNamespace(
        hidden_size=5120, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
        rms_norm_eps=1e-20,
    )
    op = mhc.TileLangMHC(cfg)
    broadcast = fn.view(24, 4, 5120).sum(1)
    whole = sys.argv[3] == "--vocabulary"
    if whole:
        ids = list(range(len(rows)))
    else:
        with open(sys.argv[3]) as f:
            ids = [t for seq in json.load(f) for t in seq["prompt_ids"] + seq["output_ids"]]
    unique = torch.tensor(list(dict.fromkeys(ids)), device=device, dtype=torch.int32)
    tables = {
        "math": build_table(lambda i: rows[i], len(rows), fn, scale, base),
        "reference": build_table(
            lambda i: rows[i], len(rows), fn, scale, base, reference_fp32=True, chunk=256
        ),
    }
    metrics = {}
    for chunk in unique.split(256):
        x = rows[chunk.long()]
        candidates = {"stock": op.pre(x, broadcast, scale, base, norm, None)}
        mhc.wait_sinkhorn(device)
        for key, table in tables.items():
            candidates[key] = entry(chunk, x, table, norm)
        for name, dtype in (("math", torch.float64), ("reference", torch.float32)):
            target, y = oracle(x, fn, scale, base, norm, dtype)
            for path, (_, post, mix, got, pre, _) in candidates.items():
                actual = torch.cat((pre, post, mix.flatten(1)), 1)
                diff = (actual.double() - target.double()).abs()
                row = metrics.setdefault(path + "_vs_" + name, dict(
                    unequal=0, bf16=0, absolute=0.0, maximum=0.0
                ))
                row["unequal"] += int((actual != target.float()).sum())
                row["bf16"] += int((got != y).sum())
                row["absolute"] += float(diff.sum())
                row["maximum"] = max(row["maximum"], float(diff.max()))
    for result in metrics.values():
        result["mae"] = result.pop("absolute") / (24 * len(unique))
    print(json.dumps(dict(metrics=metrics, tokens=len(ids), unique=len(unique))), flush=True)
    assert metrics["math_vs_math"]["unequal"] == metrics["math_vs_math"]["bf16"] == 0

    if whole:
        assert metrics["reference_vs_reference"]["unequal"] == 0
        assert metrics["reference_vs_reference"]["bf16"] == 0
        return

    # ABBA order. Record monotonic timestamps to pair with external GPU power samples.
    n = 512
    idx = torch.tensor(ids[:n], device=device, dtype=torch.int32)
    inp = rows[idx.long()]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        def launch(trial):
            if trial:
                result = entry(idx, inp, tables["math"], norm, write_bf16=False)
            else:
                result = op.pre(inp, broadcast, scale, base, norm, None, write_bf16=False)
            mhc.wait_sinkhorn(device)
            return result

        graphs = []
        for trial in (False, True):
            for _ in range(3):
                launch(trial)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                saved = launch(trial)
            graphs.append((graph, saved))
        stream.synchronize()
        for trial in (0, 1, 1, 0):
            graph = graphs[trial][0]
            count = 0
            start = time.monotonic()
            while time.monotonic() - start < 3:
                for _ in range(128):
                    graph.replay()
                stream.synchronize()
                count += 128
            end = time.monotonic()
            print("power", trial, start, end, (end - start) * 1e6 / count, flush=True)


if __name__ == "__main__":
    main()
