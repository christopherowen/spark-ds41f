"""Share one gathered activation tile between two adjacent gate/up slabs.

Specialize only the experiment copy in a temporary module. The nine 128-wide
weight slabs, their scale-code layout and the SwiGLU rounding stay intact.
"""
import ast
import importlib.util
import sys
import tempfile
import textwrap
from pathlib import Path


def generate(source, paired, *, first_eight=False):
    start = source.index("def _grouped_fp8_fp4_gemm(")
    end = source.index("def grouped_fp8_fp4_gemm(", start)
    code = source[start:end]

    def change(old, new, count=1):
        nonlocal code
        assert code.count(old) == count, (old, count, code.count(old))
        code = code.replace(old, new)

    change("    cols = stripe_width or N", """    assert (N, K, block_M, block_N, topk) == (1152, 5120, 64, 128, 6)
    assert fuse_swiglu and gather and narrow_codes and not stripe_width
    cols = """ + ("512" if paired else "1024" if first_eight else "128"))
    address = "2 * col" if paired else "col" if first_eight else "8 + col"
    groups, slabs = (4, 2) if paired else (8, 1) if first_eight else (1, 1)
    first = 0 if paired or first_eight else 8
    # Compile-time guard for both split launches. Check the actual expression
    # passed to the generator against the entire interval it owns.
    assert address in ("2 * col", "col", "8 + col")
    offsets = [(2*col if address == "2 * col" else col if address == "col" else 8+col) + i
               for col in range(groups) for i in range(slabs)]
    assert offsets == list(range(first, 9 if first else 8))
    change("bx = col + first_column // block_N", "bx = " + address)
    if paired:
        # Keep the original N address stride for the packed weights. Only the
        # on-chip width, fragment shape and code staging double.
        change("    sfb_copies = tilelang.cdiv(block_N, threads)",
               "    sfb_copies = tilelang.cdiv(2 * block_N, threads)")
        change("(stages, block_N, block_K)", "(stages, 2 * block_N, block_K)")
        change("(stages, block_N, 1)", "(stages, 2 * block_N, 1)")
        change("(stages, block_N),", "(stages, 2 * block_N),", 2)
        change("C_local = T.alloc_fragment((block_M, block_N),",
               "C_local = T.alloc_fragment((block_M, 2 * block_N),")
        change("if j < block_N:", "if j < 2 * block_N:", 4)
        change("""            B_shared[s : s + 1, :, :],""", """            B_shared[s : s + 1, :block_N, :],
            barrier=loaded[s],
            eviction_policy=eviction_policy,
        )
        T.tma_copy(
            B[tile + k_full : tile + k_full + 1, 0:block_N, 0:block_K],
            B_shared[s : s + 1, block_N:2 * block_N, :],""")
        # A narrow slab consumes K/128 code rows. A wide one consumes twice
        # that many. Each half still has the original row width in memory.
        change("if tx < code_chunks8:", "if tx < 2 * code_chunks8:")
        change("SFB8[code_base + ko, tx * 16]",
               "SFB8[code_base + (tx // code_chunks8) * k_blocks + ko, (tx % code_chunks8) * 16]")
        change("if tx < code_chunks:", "if tx < 2 * code_chunks:", 2)
        change("code_base + 2 * ko + tx // code_chunks8,",
               "code_base + 2 * ((tx // code_chunks) * k_blocks + ko) + (tx % code_chunks) // code_chunks8,")
        # Reuse a single epilogue buffer. Each live 64-wide output slab
        # passes through exactly the same BF16 round and scale reduction.
        a = code.index("                    T.sync_threads()\n", code.index("                if fuse_swiglu:\n"))
        b = code.index("                else:\n                    # Only real rows", a)
        ep = code[a:b]
        assert ep.count("C_local[i, j]") == 1 and ep.count("                        bx,") == 1
        ep = ep.replace("T.Parallel(block_M, block_N)", "T.Parallel(block_M, 2 * block_N)")
        ep = ep.replace("if rows_shared[i] >= 0:", "if rows_shared[i] >= 0 and j // block_N == slab:")
        ep = ep.replace("C_shared[i, j]", "C_shared[i, j % block_N]")
        ep = ep.replace("                        bx,", "                        bx + slab,")
        code = code[:a] + "                    for slab in T.unroll(2):\n" + textwrap.indent(ep, "    ") + code[b:]
    result = source[:start] + code + source[end:]
    ast.parse(result)
    return result


def stage(folder, moe, paired, *, first_eight=False):
    name = "pair8" if paired else "singles8" if first_eight else "single9"
    path = folder / (name + ".py")
    path.write_text(generate(Path(moe.__file__).read_text(), paired, first_eight=first_eight))
    spec = importlib.util.spec_from_file_location(moe.__package__ + "." + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module._grouped_fp8_fp4_gemm


def check():
    source = (Path(__file__).resolve().parents[2] /
              "packages/spark_ds41/spark_ds41/tilelang/moe.py").read_text()
    for paired in (True, False):
        generate(source, paired)
    generate(source, False, first_eight=True)
    blocks = 40
    # Compare every 16-byte source interval in both packed scale layouts.
    for units in (1, 2):
        for first in range(0, 8, 2):
            for k in range(blocks):
                want = [(s*blocks*units+k*units+u, v) for s in (first, first+1)
                        for u in range(units) for v in range(8)]
                base = first*units*blocks
                got = [(base + units*((t//(8*units))*blocks+k) + (t % (8*units))//8, t%8)
                       for t in range(16*units)]
                assert got == want
    print("Both specializations and all paired code addresses passed")


def lower():
    from tiles import E, TOP, H, I, moe, torch
    import tilelang
    from tilelang import tvm
    p = moe.MoeExpertsV41Plan(E, TOP, H, I, swiglu_limit=10., idx_dtypes=(torch.int32,))
    fn, args, opts = p.kernels()["prefill_gate_up"]
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_121a"})
    with tempfile.TemporaryDirectory() as d:
        for name, impl, extra in (
            ("single", stage(Path(d), moe, False), {}),
            ("singles", stage(Path(d), moe, False, first_eight=True), dict(num_stages=2, threads=256)),
            ("pair128", stage(Path(d), moe, True), dict(num_stages=2, threads=128)),
            ("pair", stage(Path(d), moe, True), dict(num_stages=2, threads=256)),
        ):
            with target, tvm.transform.PassContext(opt_level=3, config=fn.pass_configs):
                tir = impl.get_tir(*args, **{**opts, **extra})
                result = tilelang.lower(tir, target=target)
            src = result.kernel_source
            print(name, "lowered", len(src), src.count("tma_load"), src.count("mma_"))
            for line in src.splitlines():
                if "extern __shared__" in line or "swiglu_epilogue<" in line:
                    print(line[:200])
            call, = [line for line in str(result.host_mod).splitlines()
                     if 'T.call_packed("moe_grouped' in line]
            print(call.strip())
            if name == "pair":
                for line in src.splitlines():
                    if "tma_load" in line or "expect_tx" in line or "mma_" in line:
                        print(line.strip()[:200])


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:] == ["lower"]:
        lower()
    else:
        raise SystemExit("use check or lower")
