"""The decode tiles of the 8-bit projections by rows, with the calls that engines on one and four Sparks make (list from 2026-12-28-mma-throughput):
the base commit's kernels against the changed ones. `gemm_rows.py one|four|rope`"""
import sys

import torch

from ab import compare
from base import fit, load, sources
from spark_ds41.tilelang import gemm as new
from tests.kernels.deepseek_v41_contracts import rope_table
from vllm.config import VllmConfig, set_current_vllm_config

DEVICE = "cuda"
tile = lambda n, k, m, **kw: ("mxfp8_gemm_decode", (n, k), dict(block_M=m, threads=128, padded_rows=True) | kw)
cast = lambda groups, m, **kw: ("mxfp8_grouped_cast_decode", (1024, 4096, groups), dict(shards=4, tile_contiguous=True, threads=128, block_M=m) | kw)
part = lambda m, **kw: ("mxfp8_gemm_partials", (1536, 5120, 5), dict(block_M=m, threads=128) | kw)
C = dict(groups=1, tile_contiguous=True)
ROPE = "mxfp8_gemm_rope_mxfp4_decode"
rope = lambda n, **kw: (ROPE, (n, 1280), dict(block_M=16, threads=128, padded_rows=True, block_N=32) | kw)
CASES = {
    "one": [
        (tile(32768, 1280, 16, block_N=32, block_K=256, num_stages=4, **C), (2, 6, 12, 16)),
        (tile(32768, 1280, 48, block_N=32, block_K=256, num_stages=3, **C), (36, 48)),
        (tile(5120, 8192, 16, block_N=32, block_K=256, num_stages=4, **C), (2, 6, 12, 16)),
        (tile(5120, 8192, 48, block_N=32, block_K=256, num_stages=3, **C), (36, 48)),
        (tile(4608, 5120, 16, block_N=64, block_K=256, num_stages=3, **C), (2, 6, 12, 16)),
        (tile(5120, 2304, 32, block_N=32, block_K=256, num_stages=3, **C), (18, 24, 32)),
        (cast(8, 16, block_N=32, num_stages=5, block_K=256, fast_epilogue=True), (2, 6, 12, 16)),
        (cast(8, 32, block_N=32, num_stages=4, block_K=256, fast_epilogue=True), (18, 24, 32)),
        (tile(25600, 6144, 16, block_N=64, block_K=128, num_stages=3, groups=1), (6,)),
        (tile(5120, 15360, 16, block_N=64, block_K=128, num_stages=3, groups=1), (6,)),
    ],
    "rope": [(rope(4096, block_K=128, num_stages=4, tile_contiguous=True), (1, 2, 6, 12, 16, 32, 48))],  # replicated: the same on one to four Sparks
    "four": [
        (tile(8192, 1280, 16, block_N=32, block_K=256, num_stages=4, **C), (6, 12, 16)),
        (tile(8192, 1280, 48, block_N=32, block_K=256, num_stages=3, **C), (36, 48)),
        (tile(5120, 2048, 32, block_N=32, block_K=256, num_stages=3, **C), (18, 24, 32)),
        (tile(5120, 2048, 48, block_N=32, block_K=256, num_stages=3, **C), (36, 48)),
        (tile(5120, 2048, 96, block_N=64, block_K=128, num_stages=2, **C), (66, 96)),
        (tile(1152, 5120, 16, block_N=32, block_K=256, num_stages=3, **C), (6, 12, 16)),
        (tile(1152, 5120, 48, block_N=64, block_K=256, num_stages=2, **C), (36, 48)),
        (tile(1792, 5120, 16, block_N=64, block_K=256, num_stages=2, groups=1), (1, 6, 12, 16)),
        (tile(1792, 5120, 32, block_N=64, block_K=256, num_stages=3, groups=1), (18, 24, 32)),
        (tile(448, 5120, 16, block_N=32, block_K=512, num_stages=4), (6, 16)),
        (cast(2, 16, block_N=32, num_stages=5, block_K=256, fast_epilogue=True), (1, 6, 12, 16)),
        (cast(2, 32, block_N=32, num_stages=4, block_K=256, fast_epilogue=True), (18, 24, 32)),
        (cast(2, 64, block_N=64, num_stages=2, block_K=128), (36, 48, 64)),
        (part(16, block_N=32, block_K=256, num_stages=3), (5, 6, 16)),
        (part(32, block_N=32, block_K=256, num_stages=2), (18, 24, 32)),
    ],
}


def main():
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    fp8 = lambda *shape: torch.randn(shape, generator=gen, device=DEVICE).to(torch.float8_e4m3fn)
    scales = lambda *shape: torch.randint(0x7C, 0x80, (*shape, 4), dtype=torch.uint8, generator=gen, device=DEVICE).view(torch.uint32).squeeze(-1)
    old, table = load("gemm"), rope_table()
    with set_current_vllm_config(VllmConfig()):
        for (function, args, options), row_counts in CASES[sys.argv[1]]:
            n, k, *rest = args
            groups = rest[0] if function == "mxfp8_grouped_cast_decode" else 1
            words = -(-k // 128)
            kernels = {"base": getattr(old, function)(*args, **options), "new": getattr(new, function)(*args, **options)}
            if function == ROPE:  # the block of the other decode tiles, with as much shared memory as now and with twice as much
                kernels |= {f"wide{stages}": getattr(new, function)(*args, **options | dict(block_K=256, num_stages=stages)) for stages in (2, 3, 4)}
            print(function, args, sources(kernels), fit(kernels), flush=True)
            size = groups * n * k
            count = max(1, min(8, (400 << 20) // size))
            shape = (size // 128, 128) if options.get("tile_contiguous") else (groups * n, k)
            weights = [(fp8(*shape), scales(groups * n // 32, words)) for _ in range(count)]
            for rows in row_counts:
                pad = -(-rows // options["block_M"]) * options["block_M"]
                x = [(fp8(pad, groups * k), scales(pad, groups * words)) for _ in range(count)]
                keep = [tuple(t.clone() for t in pair) for pair in x]
                if function == "mxfp8_grouped_cast_decode":
                    out = [(torch.empty((rows, groups * n), dtype=torch.float8_e4m3fn, device=DEVICE),
                            torch.empty((rows, groups * n // 32), dtype=torch.uint8, device=DEVICE)) for _ in range(count)]
                    call = lambda kernel, i: kernel(x[i][0][:rows], x[i][1][:rows], *weights[i], *out[i])
                elif function == ROPE:
                    out = [(torch.empty((rows, n // 2), dtype=torch.uint8, device=DEVICE), torch.empty((rows, n // 32), dtype=torch.uint8, device=DEVICE)) for _ in range(count)]
                    positions = [torch.randint(0, 4096, (rows,), generator=gen, device=DEVICE) for _ in range(count)]
                    call = lambda kernel, i: kernel(x[i][0], weights[i][0], x[i][1], weights[i][1], positions[i], table, *out[i])
                else:
                    first = (rest[0],) if function == "mxfp8_gemm_partials" else ()
                    out = [(torch.empty((*first, rows, n), dtype=torch.float32 if first else torch.bfloat16, device=DEVICE),) for _ in range(count)]
                    call = lambda kernel, i: kernel(x[i][0], weights[i][0], x[i][1], weights[i][1], *out[i])

                def served(i):
                    for t, saved in zip(x[i], keep[i]):
                        t.copy_(saved)

                run = lambda kernel: lambda i: call(kernel, i)
                compare({name: run(kernel) for name, kernel in kernels.items()}, "base", lambda i: list(out[i]), count=count, served=served,
                        note=dict(kernel=function.removeprefix("mxfp8_"), size=f"{groups}x{n}x{k}", tile=options["block_M"], rows=rows))
            del weights
            torch.cuda.empty_cache()


main()
