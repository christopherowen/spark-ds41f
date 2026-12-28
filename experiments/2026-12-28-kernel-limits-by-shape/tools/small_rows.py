"""Small kernels by rows: the base commit's against the ones that read their inputs before the first store. `small_rows.py`"""
import torch

from ab import compare
from base import load, sources
from spark_ds41.tilelang import engram as new_engram, mhc as new_mhc
from vllm.config import VllmConfig, set_current_vllm_config

H, DEVICE = 5120, "cuda"


def main():
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    f32 = lambda *shape: torch.randn(shape, generator=gen, device=DEVICE)
    bf16 = lambda *shape: f32(*shape).bfloat16()
    empty = lambda dtype, *shape: torch.empty(shape, dtype=dtype, device=DEVICE)
    old_mhc, old_engram = load("mhc"), load("engram")
    with set_current_vllm_config(VllmConfig()):
        mixes, mult, splits = new_mhc.MIXES, new_mhc.MULT, H // new_mhc.BLOCK_H
        for write in (True, False):
            make = lambda module: module.finalize_prefill(H, H * mult, 1e-6, 1e-6, 3, 1e-6, write_bf16=write)
            kernels = {"base": make(old_mhc), "new": make(new_mhc)}
            print("finalize_prefill", write, sources(kernels), flush=True)
            for rows in (32, 128, 200, 256, 300, 342, 512, 1024):
                outs = [empty(torch.float32, rows, mult), empty(torch.float32, rows, mult, mult), empty(torch.float32, rows, mult), empty(torch.bfloat16, rows, H),
                        empty(torch.float8_e4m3fn, rows, H), empty(torch.uint8, rows, 4 * new_mhc.scale_words(H))]
                args = [f32(rows, splits, mixes), f32(rows, splits).abs(), bf16(rows, H), f32(rows, splits).abs() * 100, f32(3), f32(mixes), bf16(H)]
                keep = [a.clone() for a in args[:4]]
                run = lambda kernel: lambda i: kernel(*args, *outs)
                compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: [o for o in outs if write or o is not outs[3]], count=1,
                        served=lambda i: [a.copy_(k) for a, k in zip(args, keep)], note=dict(kernel="finalize_prefill", bf16=write, rows=rows))
        make = lambda module: module.finalize(H, H * mult, 1e-6, 1e-6, 3, 1e-6)
        kernels = {"base": make(old_mhc), "new": make(new_mhc)}
        print("finalize", sources(kernels), flush=True)
        for rows in (1, 6, 12, 24, 48, 96, 192):
            outs = [empty(torch.float32, rows, mult), empty(torch.float32, rows, mult, mult), empty(torch.float32, rows, mult), empty(torch.bfloat16, rows, H),
                    empty(torch.float8_e4m3fn, rows, H), empty(torch.uint8, rows, 4 * new_mhc.scale_words(H))]
            args = [f32(splits, rows, 1, mixes), f32(splits, rows, 1).abs(), bf16(rows, H), f32(splits, rows).abs() * 100, f32(3), f32(mixes), bf16(H)]
            keep = [a.clone() for a in args[:4]]
            run = lambda kernel: lambda i: kernel(*args, *outs)
            compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: outs, count=1,
                    served=lambda i: [a.copy_(k) for a, k in zip(args, keep)], note=dict(kernel="finalize", rows=rows))
        for world in (1, 2, 4):
            columns = (mult + 1) * H // 8
            extra = {"world": world} if world > 1 else {}
            make = lambda module: module.engram_post_gate_blocked_kernel(mult, H, 1e-6, "int64", 8, columns, **extra)
            kernels = {"base": make(old_engram), "new": make(new_engram)}
            print("engram_post_gate", world, sources(kernels), flush=True)
            for rows in (1, 6, 12, 24, 48, 97, 200, 300):
                out = empty(torch.bfloat16, rows, mult, H)
                args = [bf16(rows, H) if world == 1 else bf16(world, rows, H), bf16(rows, mult, H), f32(rows, mult), f32(rows, mult, mult), bf16(8, rows, columns),
                        f32(mult, H), torch.arange(rows, device=DEVICE)]
                keep = [a.clone() for a in args[:5]]
                run = lambda kernel: lambda i: kernel(*args, out)
                compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: [out], count=1,
                        served=lambda i: [a.copy_(k) for a, k in zip(args, keep)], note=dict(kernel="engram_post_gate", ranks=world, rows=rows))


main()
