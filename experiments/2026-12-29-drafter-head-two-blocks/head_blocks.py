"""The drafter's 4-bit head from 129 rows: one block an SM against two. `head_blocks.py [ROWS,ROWS...]`

5 drafts a request, up to 64 requests on four Sparks (a quarter of the vocabulary each) and on eight (an eighth). Fewer Sparks have at most 16 seats and never build this tile.
"""
import sys

import torch

from ab import compare, copies
from base import fit, sources
from spark_ds41.tilelang.vocab import drafter_mxfp4_lm_head_pp256_kernel
from vllm.config import VllmConfig, set_current_vllm_config

K, DEVICE = 5120, "cuda"
CASES = [(32320, r) for r in (130, 160, 175, 192, 200, 208, 224, 240, 256, 260, 280, 320)] + [(16160, r) for r in (130, 160, 240, 320)]


def main():
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    bytes_ = lambda *shape, low=0, high=256: torch.randint(low, high, shape, generator=gen, device=DEVICE, dtype=torch.uint8)
    chosen = [int(r) for r in sys.argv[1].split(",")] if len(sys.argv) > 1 else None
    with set_current_vllm_config(VllmConfig()):
        told = False
        for n, rows in CASES:
            if chosen and rows not in chosen:
                continue
            pad = -(-n // 64) * 64
            kernels = {name: drafter_mxfp4_lm_head_pp256_kernel(pad, K, block_N=64, block_K=128, threads=256, blocks_per_sm=blocks) for name, blocks in (("one", 1), ("two", 2))}
            if not told:
                told = True
                print(fit(kernels), flush=True)
            weight, scales = bytes_(pad, K // 2), bytes_(pad // 64, K // 128, 64 * 4, low=124, high=131).view(torch.uint32)
            x = bytes_(rows, K, low=0, high=0x7F).view(torch.float8_e4m3fn)  # no NaN
            x_scales = bytes_(rows, K // 128 * 4, low=112, high=119).view(torch.uint32)
            out = torch.empty((rows, n), dtype=torch.bfloat16, device=DEVICE)
            sets = copies([x, x_scales, weight, scales, out], most=4)
            run = lambda kernel: lambda i: kernel(*sets[i])
            compare({name: run(kernel) for name, kernel in kernels.items()}, "one", lambda i: [sets[i][4]], count=len(sets),
                    served=lambda i: (sets[i][0].copy_(x), sets[i][1].copy_(x_scales)), note=dict(vocabulary=n, rows=rows, sources=sources(kernels)))
            del weight, scales, out, sets
            torch.cuda.empty_cache()


main()
