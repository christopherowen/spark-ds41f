"""Is the tile that a row count gets the fastest one? The 8-bit projections of one to four Sparks. `tiers.py SPARKS [NAME...]`

For each projection and row count: the kernel that the engine picks (`base`) against every other one it builds, and against tiles that other sizes of the same
projection have and this one lacks. All write the same bytes. fastest.py reads the result.
"""
import sys

import torch

import ab
from ab import compare
from spark_ds41.tilelang import gemm, linear
from vllm.config import VllmConfig, set_current_vllm_config

DEVICE = "cuda"
SIZES = {
    "query": {1: (32768, 1280), 2: (16384, 1280), 3: (12288, 1280), 4: (8192, 1280)},
    "output": {1: (5120, 8192), 2: (5120, 4096), 3: (5120, 3072), 4: (5120, 2048)},
    "gate_up": {1: (4608, 5120), 2: (2304, 5120), 3: (1536, 5120), 4: (1152, 5120)},
    "down": {1: (5120, 2304), 2: (5120, 1152), 3: (5120, 768), 4: (5120, 576)},
    "query_a": {4: (1792, 5120)}, "index_query": {4: (4096, 1280)},  # the same on every number of Sparks
    "drafter_main": {1: (5120, 15360), 2: (2560, 15360), 3: (1728, 15360), 4: (1280, 15360)},
    "engram": {1: (25600, 6144), 2: (12800, 6144), 4: (6400, 6144)},
}
FEW, MANY = (6, 12, 24, 36, 48, 64, 80, 96, 128), (128, 200, 512, 2048, 8192)
tall = lambda k, swizzle, **kw: dict(block_M=128, block_N=128, block_K=k, num_stages=4 if k == 64 else 2, threads=256, swizzle_panel=swizzle) | kw


def main():
    sparks, names = int(sys.argv[1]), sys.argv[2:]
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    fp8 = lambda *shape: torch.randn(shape, generator=gen, device=DEVICE).to(torch.float8_e4m3fn)
    scales = lambda *shape: torch.randint(0x7C, 0x80, (*shape, 4), dtype=torch.uint8, generator=gen, device=DEVICE).view(torch.uint32).squeeze(-1)
    make = lambda call: call[0](*call[1], **call[2])
    with set_current_vllm_config(VllmConfig()):
        for name, sizes in SIZES.items():
            if sparks not in sizes or (names and name not in names):
                continue
            n, k = sizes[sparks]
            table, wide = linear._block32_kernels(n, k), gemm.WIDE_DECODE.get((n, k), {})
            decode_rows = max(wide, default=gemm.DECODE_ROWS)
            tiled = {"tile_contiguous": True} if (n, k) in gemm.TILE_CONTIGUOUS_FP8 else {}
            layout = (n * k // 128, 128) if tiled else (n, k)
            words = -(-k // 128)
            many = max(2, min(8, (400 << 20) // (n * k)))
            weights = [(fp8(*layout), scales(n // 32, words)) for _ in range(many)]
            kernels = {f"tile{h}": make(c) for h, c in table["decode"].items()}
            repeated = {f"tile{h}": make(c) for h, c in table["decode_repeated"].items()}
            prefill = {"prefill": make(table["prefill"])}
            if k % 256 == 0:  # the tiles that most sizes of the few-row table have
                for height, stages in ((16, 4), (32, 3), (48, 3), (64, 3)):
                    own = gemm.fp8_decode_config(n, k, height)
                    if (own["block_N"], own["block_K"], own["num_stages"]) != (32, 256, stages) and n * k < 1 << 27:
                        kernels[f"narrow{height}"] = gemm.mxfp8_gemm_decode(n, k, block_M=height, block_N=32, block_K=256, num_stages=stages, threads=128, padded_rows=True, **tiled)
            more = {f"k{bk}_sw{sw}": gemm.mxfp8_gemm(n, k, **tall(bk, sw), **tiled) for bk in (64, 128) for sw in (0, 4, 8, 16) if n % 128 == 0}
            if not tiled and n % 256 == 0:
                more |= {f"wide{m}x{bn}{'_swap' if swap else ''}": gemm.mxfp8_gemm_prefill_wide(n, k, block_M=m, block_N=bn, block_K=128, num_stages=2, threads=256, m_tiles_per_cta=1,
                                                                                                swap_grid=swap) for m, bn in ((256, 128), (128, 256)) for swap in (False, True)}
            for rows in dict.fromkeys(FEW + MANY):
                pad = -(-rows // 384) * 384 if rows <= 384 else rows
                x = [(fp8(pad, k), scales(pad, words)) for _ in range(many)]
                out = [torch.empty((rows, n), dtype=torch.bfloat16, device=DEVICE) for _ in range(many)]
                arms = {}
                if rows <= 128:
                    for label, kernel in kernels.items():
                        height = int(label.strip("tilenarow"))
                        if rows > 2 * height and height < 32 or rows <= height // 2 and height > 32:
                            continue
                        kernel, held = repeated.get(label, kernel) if rows > height else kernel, -(-rows // height) * height
                        arms[label] = lambda i, kernel=kernel, held=held: kernel(x[i][0][:held], weights[i][0], x[i][1][:held], weights[i][1], out[i])
                if rows > 48:
                    for label, kernel in (prefill | more).items():
                        arms[label] = lambda i, kernel=kernel: kernel(x[i][0][:rows], weights[i][0], x[i][1][:rows], weights[i][1], out[i])
                chosen = "prefill" if rows > decode_rows else f"tile{gemm.decode_tile_rows(rows, wide)}"
                ab.BLOCKS, ab.PAIRS = (6, 4) if rows <= 200 else (4, 2)
                compare(arms, chosen, lambda i: [out[i]], count=many, note=dict(projection=name, sparks=sparks, size=f"{n}x{k}", rows=rows, chosen=chosen))
            del weights, kernels, repeated, prefill, more, x, out, arms
            torch.cuda.empty_cache()


main()
