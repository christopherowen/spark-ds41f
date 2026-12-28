"""Small kernels by rows: the base commit's against the ones that read their inputs before the first store. `small_rows.py`"""
import sys

import torch

from ab import bytes_in, compare, copies
from base import fit, load, sources
from spark_ds41.tilelang import expert_offload as new_offload, mhc as new_mhc, norm as new_norm
from vllm.config import VllmConfig, set_current_vllm_config

H, DEVICE = 5120, "cuda"


def norm_call(module, *args, **options):
    """The kernel and the arguments that the module's own function launches."""
    seen, name = {}, "get_norm_forward_and_per_token_cast_kernel_cuda"
    make = getattr(module, name)

    def record(**config):
        seen["kernel"] = make(**config)
        return lambda *a: seen.update(args=a)

    setattr(module, name, record)
    try:
        module.norm_forward_and_per_token_cast_impl(*args, **options)
    finally:
        setattr(module, name, make)
    return seen["kernel"], seen["args"]


def norms_and_copies(gen):
    f32 = lambda *shape: torch.randn(shape, generator=gen, device=DEVICE)
    old_norm, old_offload = load("norm"), load("expert_offload")
    for hidden in (512, 1280, 5120):  # the attention front's values, its queries, a whole state
        for with_bf16 in (True, False):
            for rows in (1, 6, 12, 24, 48, 128, 1024, 8192):
                x, weight = f32(rows, hidden).bfloat16(), f32(hidden).bfloat16()
                options = dict(round_sf=True, use_packed_ue8m0=True, with_out_bf16=with_bf16, use_pdl=True)
                kernels, args = {}, None
                for name, module in (("base", old_norm), ("new", new_norm)):
                    kernels[name], own = norm_call(module, x, weight, 1e-6, "e4m3", 32, **options)
                    args = args or own
                if rows == 1:
                    print("norm", hidden, with_bf16, sources(kernels), flush=True)
                read = next(i for i, a in enumerate(args) if isinstance(a, torch.Tensor) and a.data_ptr() == x.data_ptr())
                written = [i for i in (1, 2, 3, 6) if args[i] is not None and i != read]
                sets = copies(args)
                run = lambda kernel: lambda i: kernel(*sets[i])
                compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: [sets[i][w] for w in written], count=len(sets), each=bytes_in(args),
                        served=lambda i: sets[i][read].copy_(args[read]), note=dict(kernel="norm_cast", hidden=hidden, bf16=with_bf16, rows=rows))
    kernels = {"base": old_offload.copy_valid_routes_kernel("bfloat16"), "new": new_offload.copy_valid_routes_kernel("bfloat16")}
    print("copy_valid_routes", sources(kernels), flush=True)
    for routes in (6, 36, 72, 288):
        for valid in (0.3, 1.0):
            src, out = f32(routes, H).bfloat16(), torch.empty((routes, H), dtype=torch.bfloat16, device=DEVICE)
            pos = torch.where(torch.rand(routes, generator=gen, device=DEVICE) < valid, torch.randperm(routes, generator=gen, device=DEVICE), -1).to(torch.int32)
            out.zero_()  # rows without a source stay as they are
            sets = copies([src, pos, out])
            run = lambda kernel: lambda i: kernel(*sets[i], 1)
            compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: [sets[i][2]], count=len(sets), each=bytes_in(sets[0]), served=lambda i: sets[i][0].copy_(src),
                    note=dict(kernel="copy_valid_routes", routes=routes, valid=valid))


def main():  # `small_rows.py [norms|mhc]`: both without a name
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    f32 = lambda *shape: torch.randn(shape, generator=gen, device=DEVICE)
    bf16 = lambda *shape: f32(*shape).bfloat16()
    empty = lambda dtype, *shape: torch.empty(shape, dtype=dtype, device=DEVICE)
    old_mhc = load("mhc")
    with set_current_vllm_config(VllmConfig()):
        if sys.argv[1:] != ["mhc"]:
            norms_and_copies(gen)
        if sys.argv[1:] == ["norms"]:
            return
        mixes, mult, splits = new_mhc.MIXES, new_mhc.MULT, H // new_mhc.BLOCK_H
        for write in (True, False):
            make = lambda module: module.finalize_prefill(H, H * mult, 1e-6, 1e-6, 3, 1e-6, write_bf16=write)
            kernels = {"base": make(old_mhc), "new": make(new_mhc)}
            print("finalize_prefill", write, sources(kernels), fit(kernels), flush=True)
            for rows in (32, 128, 200, 256, 300, 342, 512, 1024):
                outs = [empty(torch.float32, rows, mult), empty(torch.float32, rows, mult, mult), empty(torch.float32, rows, mult), empty(torch.bfloat16, rows, H),
                        empty(torch.float8_e4m3fn, rows, H), empty(torch.uint8, rows, 4 * new_mhc.scale_words(H))]
                args = [f32(rows, splits, mixes), f32(rows, splits).abs(), bf16(rows, H), f32(rows, splits).abs() * 100, f32(3), f32(mixes), bf16(H)]
                sets = copies([*args, *outs])
                run = lambda kernel: lambda i: kernel(*sets[i])
                compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: [o for j, o in enumerate(sets[i][len(args):]) if write or j != 3], count=len(sets), each=bytes_in(sets[0]),
                        served=lambda i: [a.copy_(k) for a, k in zip(sets[i], args[:4])], note=dict(kernel="finalize_prefill", bf16=write, rows=rows))
        make = lambda module: module.finalize(H, H * mult, 1e-6, 1e-6, 3, 1e-6)
        kernels = {"base": make(old_mhc), "new": make(new_mhc)}
        print("finalize", sources(kernels), fit(kernels), flush=True)
        for rows in (1, 6, 12, 24, 48, 96, 192):
            outs = [empty(torch.float32, rows, mult), empty(torch.float32, rows, mult, mult), empty(torch.float32, rows, mult), empty(torch.bfloat16, rows, H),
                    empty(torch.float8_e4m3fn, rows, H), empty(torch.uint8, rows, 4 * new_mhc.scale_words(H))]
            args = [f32(splits, rows, 1, mixes), f32(splits, rows, 1).abs(), bf16(rows, H), f32(splits, rows).abs() * 100, f32(3), f32(mixes), bf16(H)]
            sets = copies([*args, *outs])
            run = lambda kernel: lambda i: kernel(*sets[i])
            compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: sets[i][len(args):], count=len(sets), each=bytes_in(sets[0]),
                    served=lambda i: [a.copy_(k) for a, k in zip(sets[i], args[:4])], note=dict(kernel="finalize", rows=rows))

main()
