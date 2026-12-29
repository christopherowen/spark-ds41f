"""The drafter's 4-bit head without work on rows that do not exist.   head_rows.py wide|once|narrow [ROWS,ROWS...]

`wide`    the 256-row tile (129 rows and more) as served, against `skip` (no product for a quarter of the tile without rows), `beside` (the row blocks of one weight tile are
          launched next to each other, so that the second finds the weights in the L2 cache) and `both`.
`once`    the package's kernel, in which a block decides once, before its loop, whether all its quarters have rows, against the kernel of BASE_COMMIT. `products` leaves out only the
          products of the others, `once` their loads too, `beside` nothing (commit 6333caa8). `partial_first` and `apart`: the same two loops in another order in the code (549ca7c1).
          `unchecked`: a block whose last quarter has rows loads the other three without a check for each row.
`narrow`  the tiles up to 128 rows: the served 16, 32, 64 or 128 rows against heights nearer to the rows of a step (5 drafts a request).
The variants of `wide` are made from this checkout's vocab.py by replacing text, so nothing in the package has to change for the timing.
"""
import importlib.util
import inspect
import sys

import torch

from ab import compare, copies
from base import fit, load as base, sources
from spark_ds41.tilelang import vocab
from vllm.config import VllmConfig, set_current_vllm_config

K, DEVICE = 5120, "cuda"
SKIP = [(f"                T.mma_gemm_blockscaled(\n                    A_sh[{s}, :, :], B_sh[bs, :, :], C{c},", c) for c, s in ((1, 1), (2, 0), (3, 1))]


def variant(name, skip, beside):
    text = open(vocab.__file__).read()
    start = text.index("def drafter_mxfp4_lm_head_pp256_kernel(")
    end = text.index("    return vocab_drafter_mxfp4_lm_pp256", start)
    body = text[start:end]
    if skip:
        for head, quarter in SKIP:
            assert body.count(head) == 1, head
            a = body.index(head)
            b = body.index("\n                )\n", a) + len("\n                )\n")
            call = "".join("    " + line for line in body[a:b].splitlines(True))
            body = body[:a] + f"                if base_r + {quarter} * sub_M < M:\n" + call + body[b:]
    if beside:
        old = "with T.Kernel(num_tiles, T.ceildiv(M, block_M), threads=threads) as (bx, by):"
        assert body.count(old) == 1
        body = body.replace(old, "with T.Kernel(T.ceildiv(M, block_M), num_tiles, threads=threads) as (by, bx):")
    path = f"/tmp/vocab_{name}.py"
    open(path, "w").write(text[:start] + body + text[end:])
    full = f"spark_ds41.tilelang.vocab_{name}"
    spec = importlib.util.spec_from_file_location(full, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module.drafter_mxfp4_lm_head_pp256_kernel


def main():
    mode = sys.argv[1]
    chosen = [int(r) for r in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    bytes_ = lambda *shape, low=0, high=256: torch.randint(low, high, shape, generator=gen, device=DEVICE, dtype=torch.uint8)
    with set_current_vllm_config(VllmConfig()):
        if mode in ("wide", "once"):
            cases = [(32320, r) for r in (130, 160, 190, 195, 225, 256, 260, 290, 320)] + [(16160, r) for r in (160, 320)]
            head = base("vocab").drafter_mxfp4_lm_head_pp256_kernel if mode == "once" else vocab.drafter_mxfp4_lm_head_pp256_kernel  # run.sh: BASE_COMMIT
            new = lambda **o: lambda *a, **k: vocab.drafter_mxfp4_lm_head_pp256_kernel(*a, **k, **o)
            make = ({"served": head, "once": new(), "unchecked": new(unchecked=True)} if mode == "once" else
                    {"served": head, "skip": variant("skip", True, False), "beside": variant("beside", False, True), "both": variant("both", True, True)})
        else:
            # vocabulary on a node, rows, served height, heights to try
            cases = [(n, r) for n in (32320, 43094, 64640, 129280) for r in (5, 10, 20, 40, 80)]
            served = lambda r: next(h for h in (16, 32, 64, 128) if r <= h)
            heights = lambda r: {5: (), 10: (), 20: (24,), 40: (40, 48), 80: (80, 96)}[r]
            options = lambda h: dict(block_M=h, block_N=64, block_K=128, stages=2 if h > 64 else 4, threads=256 if h > 64 else 128)
        told = set()
        for n, rows in cases:
            if chosen and rows not in chosen:
                continue
            pad = -(-n // 64) * 64
            if mode in ("wide", "once"):
                kernels = {name: f(pad, K, block_N=64, block_K=128, threads=256) for name, f in make.items()}
            else:
                if not heights(rows):
                    continue
                kernels = {"served": vocab.drafter_mxfp4_lm_head_kernel(pad, K, **options(served(rows)))}
                for h in heights(rows):
                    try:
                        kernels[f"rows{h}"] = vocab.drafter_mxfp4_lm_head_kernel(pad, K, **options(h))
                    except Exception as error:  # a height the compiler cannot split among its warps
                        print(f"rows={rows} height={h}: {type(error).__name__} {str(error)[:200]}", flush=True)
            if tuple(kernels) not in told:
                told.add(tuple(kernels))
                print(fit(kernels), flush=True)
            weight, scales = bytes_(pad, K // 2), bytes_(pad // 64, K // 128, 64 * 4, low=124, high=131).view(torch.uint32)
            x = bytes_(rows, K, low=0, high=0x7F).view(torch.float8_e4m3fn)  # no NaN
            x_scales = bytes_(rows, K // 128 * 4, low=112, high=119).view(torch.uint32)
            out = torch.empty((rows, n), dtype=torch.bfloat16, device=DEVICE)
            sets = copies([x, x_scales, weight, scales, out], most=4)
            run = lambda kernel: lambda i: kernel(*sets[i])
            compare({name: run(kernel) for name, kernel in kernels.items()}, "served", lambda i: [sets[i][4]], count=len(sets),
                    served=lambda i: (sets[i][0].copy_(x), sets[i][1].copy_(x_scales)), note=dict(mode=mode, vocabulary=n, rows=rows, sources=sources(kernels)))
            del weight, scales, out, sets


main()
