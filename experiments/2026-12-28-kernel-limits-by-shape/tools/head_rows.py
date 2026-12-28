"""The drafter's 4-bit head by rows: the base commit's kernel against the changed one. `head_rows.py [FEWEST ROWS]`

5 drafts a request. One Spark holds the whole vocabulary (129,280 rows) and serves 8 requests; four Sparks hold a quarter each and serve 32.
"""
import sys

import torch

from ab import compare, copies
from base import fit, load, sources
from spark_ds41.tilelang import vocab as new
from vllm.config import VllmConfig, set_current_vllm_config

K, DEVICE = 5120, "cuda"
CASES = [(129280, r) for r in (5, 10, 15, 20, 30, 40)] + [(32320, r) for r in (5, 20, 35, 40, 45, 60, 80, 100, 130, 145, 160, 200, 240, 256)] + [(64640, 80), (43136, 80)]


def main():
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    bytes_ = lambda *shape, low=0, high=256: torch.randint(low, high, shape, generator=gen, device=DEVICE, dtype=torch.uint8)
    old = load("vocab")
    with set_current_vllm_config(VllmConfig()):
        for n, rows in CASES if len(sys.argv) < 2 else [c for c in CASES if c[1] >= int(sys.argv[1])]:
            pad = -(-n // 64) * 64
            weight, scales = bytes_(pad, K // 2), bytes_(pad // 64, K // 128, 64 * 4, low=124, high=131).view(torch.uint32)
            x = bytes_(rows, K, low=0, high=0x7F).view(torch.float8_e4m3fn)  # no NaN
            x_scales = bytes_(rows, K // 128 * 4, low=112, high=119).view(torch.uint32)
            out = torch.empty((rows, n), dtype=torch.bfloat16, device=DEVICE)
            height = next(h for h in (16, 32, 64, 128, 256) if rows <= h)
            make = lambda module: (module.drafter_mxfp4_lm_head_pp256_kernel(pad, K, block_N=64, block_K=128, threads=256) if height == 256 else
                                   module.drafter_mxfp4_lm_head_kernel(pad, K, block_M=height, **CONFIG.get(height, {})))
            kernels = {"base": make(old), "new": make(new)}
            if height == 256:
                big = lambda **skip: new.drafter_mxfp4_lm_head_pp256_kernel(pad, K, block_N=64, block_K=128, threads=256, **skip)
                kernels |= {"reads": big(skip_products=False), "products": big(skip_reads=False)}
                if rows in (130, 256):
                    print(fit(kernels), flush=True)
            if 32 < rows <= 48:  # seven to nine requests: a tile between 32 and 64 rows, which the engine does not build
                kernels["tile48"] = new.drafter_mxfp4_lm_head_kernel(pad, K, block_M=48)
            sets = copies([x, x_scales, weight, scales, out], most=4)
            run = lambda kernel: lambda i: kernel(*sets[i])
            compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: [sets[i][4]], count=len(sets),
                    served=lambda i: (sets[i][0].copy_(x), sets[i][1].copy_(x_scales)), note=dict(vocabulary=n, rows=rows, tile=height, sources=sources({k: v for k, v in kernels.items() if k != "tile48"})))
            del weight, scales, out, sets
            torch.cuda.empty_cache()


CONFIG = {128: dict(stages=2, threads=256)}  # as vocab.py builds them; the rest is the default
main()
