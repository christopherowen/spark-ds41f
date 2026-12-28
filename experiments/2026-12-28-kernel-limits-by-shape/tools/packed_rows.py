"""The router's packed projection by rows: the search for weights outside the 12-bit window after the wait or before it. `packed_rows.py`

`warm` trains launch the kernel behind itself, so an early read overlaps the launch before, as it does behind another kernel in a decode step.
`outside` is about how many weights of a row lie outside the window (exceptions.py counts them in the checkpoint).
"""
import torch

from ab import bytes_in, compare, copies
from base import load, sources
from spark_ds41.tilelang import gemm as new
from spark_ds41.tilelang.vocab import pack_bf16_weight
from vllm.config import VllmConfig, set_current_vllm_config

N, K, DEVICE = 384, 5120, "cuda"


def main():
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    old, shards = load("gemm"), new.bf16_shards(N, K)
    with set_current_vllm_config(VllmConfig()):
        for outside in (0, 2, 8, 32):
            weight = (torch.randn((N, K), generator=gen, device=DEVICE).clamp(-3, 3) / 64)
            weight = torch.where(weight.abs() < 2.0**-16, 2.0**-16, weight)
            weight = torch.where(torch.rand((N, K), generator=gen, device=DEVICE) < outside / K, 2.0**-40, weight).bfloat16()
            packed = pack_bf16_weight(weight)
            for tile, row_counts in ((16, (1, 6, 12, 16)), (64, (24, 48, 64))):
                make = lambda module: module.packed_bf16_gemm_partials(N, K, shards, packed.exponent_base, block_M=tile, threads=256 if tile == 16 else 128, evict_first=True)
                kernels = {"base": make(old), "new": make(new)}
                print("packed", outside, tile, int(packed.exceptions), sources(kernels), flush=True)
                for rows in row_counts:
                    x, out = torch.randn((rows, K), generator=gen, device=DEVICE).bfloat16(), torch.empty((shards, rows, N), device=DEVICE)
                    entries = packed.exception_entries if packed.exceptions else packed.exception_entries[:0]
                    if not entries.numel():
                        entries = torch.zeros(1, dtype=torch.int32, device=DEVICE)
                    sets = copies([x, packed.values, entries, packed.row_offsets, out], most=16)  # each launch on weights of its own, as each layer has
                    run = lambda kernel: lambda i: kernel(*sets[i])
                    compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: [sets[i][4]], count=len(sets), each=bytes_in(sets[0]), served=lambda i: sets[i][0].copy_(x),
                            note=dict(kernel="packed_partials", outside=outside, tile=tile, rows=rows))


main()
