"""Submit a band in one host call. Preserve both GPU kernels and scratch."""
import ast
import importlib.util
from pathlib import Path
import sys
import tempfile


def generate(source):
    # Reuse the exact two kernel bodies. Only the loop issuing them changes.
    fold = source[source.index("def moe_combine_band("):]
    fold = fold[fold.index("        with T.Kernel("):fold.index("\n    return combine_band")]
    i = source.index("    elif stripe_width:")
    j = source.index("    elif tail and coded_scales and narrow_codes:", i)
    original = source[i:j]
    assert original.count("first_col: T.int32,") == 1
    assert original.count("None, None, first_col)") == 1
    signature = original[original.index("        @T.prim_func"):original.index("            first_col:")]
    # Use the same destination offsets as band() in MoeExpertsV41Plan.run.
    out = source[:i] + """    elif stripe_width:
        assert (N, K, block_M, block_N, topk, stripe_width) == (5120, 576, 64, 128, 1, 128), (N, K, block_M, block_N, topk, stripe_width)
        # One down projection per route. The fold still combines six routes.
        width = block = 128

        @T.macro
        def reduce_stripe(Y, Pos, Shared, Send, first, dest):
""" + "".join("    " + line for line in fold.splitlines(True) if line.strip()) + "\n"
    out += signature + """            Pos: T.Tensor((tokens, 6), T.int32),
            Shared: T.Tensor((tokens, N), T.bfloat16),
            Send: T.Tensor((tokens, 1280), T.bfloat16),
            first_col: T.int32,
        ):
            for step in T.serial(10):
                body(A, SFA, B, BT, SFB, SFBase, Order, TileExpert, C, SFB8, Narrow,
                     None, None, first_col + step * 128)
                reduce_stripe(C, Pos, Shared, Send, first_col + step * 128, step * 128)

"""
    out = out[:i] + out[i:].replace("width // block, rows, threads=128", "width // block, tokens, threads=128")
    out += source[j:]
    ast.parse(out)
    return out


def stage(folder, moe):
    path = folder / "submit_band.py"
    path.write_text(generate(Path(moe.__file__).read_text()))
    spec = importlib.util.spec_from_file_location(moe.__package__ + ".submit_band", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module._grouped_fp8_fp4_gemm


def check():
    source = (Path(__file__).resolve().parents[2] /
              "packages/spark_ds41/spark_ds41/tilelang/moe.py").read_text()
    generated = generate(source)
    assert generated.count("for step in T.serial(10)") == 1
    assert [b + s*128 + c for b in range(0, 5120, 1280)
            for s in range(10) for c in range(128)] == list(range(5120))
    print("Both kernel bodies and column schedule checked")


def lower():
    from tiles import E, TOP, H, I, moe, torch
    import tilelang
    from tilelang import tvm
    p = moe.MoeExpertsV41Plan(E, TOP, H, I, swiglu_limit=10., idx_dtypes=(torch.int32,))
    fn, args, opts = p.kernels()["stripe_128"]
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_121a"})
    with tempfile.TemporaryDirectory() as d:
        impl = stage(Path(d), moe)
        with target, tvm.transform.PassContext(opt_level=3, config=fn.pass_configs):
            tir = impl.get_tir(*args, **opts)
            result = tilelang.lower(tir, target=target)
        host = str(result.host_mod)
        for line in host.splitlines():
            if "for " in line or "T.call_packed(" in line:
                print(line.strip()[:400])
        print("device code", len(result.kernel_source))
        assert host.count('T.call_packed("moe_grouped') == 2, "expected one down and one combine"
        assert "range(10)" in host, "ten sequential stripes required"


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:] == ["lower"]:
        lower()
    else:
        raise SystemExit("use check or lower")
