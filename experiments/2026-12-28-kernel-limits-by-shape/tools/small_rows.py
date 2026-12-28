"""Small kernels by rows: the base commit's against the ones that read their inputs before the first store. `small_rows.py`"""
import torch

from ab import bytes_in, compare, copies
from base import load, sources
from spark_ds41.tilelang import engram as new_engram, expert_offload as new_offload, mhc as new_mhc, norm as new_norm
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


def main():
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    f32 = lambda *shape: torch.randn(shape, generator=gen, device=DEVICE)
    bf16 = lambda *shape: f32(*shape).bfloat16()
    empty = lambda dtype, *shape: torch.empty(shape, dtype=dtype, device=DEVICE)
    old_mhc, old_engram = load("mhc"), load("engram")
    with set_current_vllm_config(VllmConfig()):
        norms_and_copies(gen)
        mixes, mult, splits = new_mhc.MIXES, new_mhc.MULT, H // new_mhc.BLOCK_H
        for write in (True, False):
            make = lambda module: module.finalize_prefill(H, H * mult, 1e-6, 1e-6, 3, 1e-6, write_bf16=write)
            kernels = {"base": make(old_mhc), "new": make(new_mhc)}
            print("finalize_prefill", write, sources(kernels), flush=True)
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
        print("finalize", sources(kernels), flush=True)
        for rows in (1, 6, 12, 24, 48, 96, 192):
            outs = [empty(torch.float32, rows, mult), empty(torch.float32, rows, mult, mult), empty(torch.float32, rows, mult), empty(torch.bfloat16, rows, H),
                    empty(torch.float8_e4m3fn, rows, H), empty(torch.uint8, rows, 4 * new_mhc.scale_words(H))]
            args = [f32(splits, rows, 1, mixes), f32(splits, rows, 1).abs(), bf16(rows, H), f32(splits, rows).abs() * 100, f32(3), f32(mixes), bf16(H)]
            sets = copies([*args, *outs])
            run = lambda kernel: lambda i: kernel(*sets[i])
            compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: sets[i][len(args):], count=len(sets), each=bytes_in(sets[0]),
                    served=lambda i: [a.copy_(k) for a, k in zip(sets[i], args[:4])], note=dict(kernel="finalize", rows=rows))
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
                sets = copies([*args, out])
                run = lambda kernel: lambda i: kernel(*sets[i])
                compare({k: run(v) for k, v in kernels.items()}, "base", lambda i: [sets[i][-1]], count=len(sets), each=bytes_in(sets[0]),
                        served=lambda i: [a.copy_(k) for a, k in zip(sets[i], args[:5])], note=dict(kernel="engram_post_gate", ranks=world, rows=rows))


main()
