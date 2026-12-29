"""The grouped output projection (WO-A) of a prompt by rows: the served 128-row tile against the 64- and 96-row tiles. `wo_a_tiles.py one|split [ROWS...]`

`one`: one Spark, all eight groups, weights in tiles, rows of a whole chunk. `split`: a split prompt on two to four Sparks, where every Spark projects its share of the rows with
all eight groups; up to 128 rows it serves the 64-row tile. The kernels and their settings are those of wo.py; every one adds the same four parts in the same order, so the bytes are equal.
"""
import sys

import torch

import ab
from base import fit, sources
from spark_ds41.tilelang.gemm import mxfp8_grouped_cast, mxfp8_grouped_cast_tall, pack_weight_tiles, scale_words
from vllm.config import VllmConfig, set_current_vllm_config

N, K, GROUPS, DEVICE = 1024, 4096, 8, "cuda"
ROWS = {"one": (130, 192, 256, 384, 512, 768, 1024, 2048, 4096, 8192, 16384), "split": (64, 128, 130, 192, 256, 384, 512, 768, 1024, 2048, 4096, 8192)}


def main():
    where = sys.argv[1]
    tiled = where == "one"
    gen = torch.Generator(device=DEVICE).manual_seed(29)
    fp8 = lambda *shape: torch.randn(shape, generator=gen, device=DEVICE).to(torch.float8_e4m3fn)
    scales = lambda *shape: torch.randint(0x7C, 0x80, (*shape, 4), dtype=torch.uint8, generator=gen, device=DEVICE).view(torch.uint32).squeeze(-1)
    common = dict(shards=4, block_N=128, block_K=128, threads=256, group_outer=True, tile_contiguous=tiled)
    with set_current_vllm_config(VllmConfig()):
        kernels = {
            "served": mxfp8_grouped_cast(N, K, GROUPS, block_M=128, num_stages=2, swizzle_panel=8 if tiled else 0, prod_regs=32, cons_regs=224, fast_epilogue=True, **common),
            "tall64": mxfp8_grouped_cast_tall(N, K, GROUPS, block_M=64, num_stages=3, swizzle_panel=0, **common),
            "tall96": mxfp8_grouped_cast_tall(N, K, GROUPS, block_M=96, num_stages=3, swizzle_panel=0, **common),
        }
        print(where, sources(kernels), fit(kernels), flush=True)
        weight = fp8(GROUPS * N, K)
        weight = pack_weight_tiles(weight) if tiled else weight
        weight_scales = scales(GROUPS * N // 32, scale_words(K))
        for rows in [int(r) for r in sys.argv[2:]] or ROWS[where]:
            x, x_scales = fp8(rows, GROUPS * K), scales(rows, GROUPS * scale_words(K))
            out = (torch.empty((rows, GROUPS * N), dtype=torch.float8_e4m3fn, device=DEVICE), torch.empty((rows, GROUPS * N // 32), dtype=torch.uint8, device=DEVICE))
            # Every launch of a train has its own weights: in a prompt too they come from memory, because 40 layers of other weights lie between two launches.
            sets = ab.copies([x, x_scales, *out, weight, weight_scales], most=4)
            run = lambda kernel: lambda i: kernel(sets[i][0], sets[i][1], sets[i][4], sets[i][5], sets[i][2], sets[i][3])
            ab.compare({name: run(kernel) for name, kernel in kernels.items()}, "served", lambda i: sets[i][2:4], count=len(sets), states=("cold",), note=dict(where=where, rows=rows))
            del x, x_scales, out, sets
            torch.cuda.empty_cache()


main()
