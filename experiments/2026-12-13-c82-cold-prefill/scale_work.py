"""Offline scale reduction and scale-load comparison for each fused gate height."""
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def exponent_check():
    """Enumerate BF16, including zeros, infinities, and every NaN bit pattern."""
    import numpy as np

    floor = np.float32(float.fromhex("0x1.a36e2eb1c432dp-14"))
    factor = np.float32(float.fromhex("0x1.24924ap-9"))
    words = np.arange(65536, dtype=np.uint32) << 16
    values = words.view(np.float32)
    # Model CUDA fmaxf ignoring a NaN if either input is a number.
    def code(mag):
        clamped = np.where(np.isnan(mag), floor, np.maximum(mag, floor))
        bits = (clamped * factor).view(np.uint32)
        return ((bits - 1) >> 23) + 1

    def check(x):
        m = np.abs(x)
        before = m
        for bit in (1, 2, 4, 8, 16):
            peer = before[:, np.arange(32) ^ bit]
            before = np.where(np.isnan(before), peer,
                              np.where(np.isnan(peer), before, np.maximum(before, peer)))
        after = np.max(code(m), axis=1, keepdims=True)
        assert np.all(code(before) == after)

    with np.errstate(invalid="ignore"):
        # On nonnegative BF16, max and the nondecreasing scale map commute.
        # The scale floor maps an all-NaN group to the minimum code.
        assert np.all(np.diff(code(values[:0x7f81]).astype(np.int32)) >= 0)
        assert np.array_equal(code(np.abs(values[:32768])), code(np.abs(values[32768:])))
        assert np.all(code(values[np.isnan(values)]) == code(np.zeros(1, np.float32))[0])
        x = np.full((65536, 32), np.nan, np.float32)
        x[np.arange(65536), np.arange(65536) % 32] = values
        check(x)
        x.fill(-0.0)
        x[np.arange(65536), 31 - np.arange(65536) % 32] = values
        check(x)
        check(np.random.default_rng(1017).permutation(values).reshape(-1, 32))
    print("scale map passed 65536 patterns, monotonicity and 133120 warps")


def staging_check():
    for stages in (2, 3, 4):
        for row in (-1, 0, 1999, 2000, 2047, 16383):
            slots = [None, None]
            for k in range(40 + stages - 1):
                if k < 40 and k % 4 == 0:
                    assert (max(row, 0) * 40 + k) * 4 % 16 == 0
                    slots[k//4 % 2] = [None if row < 0 else row*40 + k + j for j in range(4)]
                active = k - (stages - 1)
                if active >= 0:
                    assert slots[active//4 % 2][active%4] == (None if row < 0 else row*40 + active)
    print("aligned 16-byte source spans and 2/3/4-stage lifetimes passed")


def replace_once(s, before, after):
    assert s.count(before) == 1, (before, s.count(before))
    return s.replace(before, after)


def change_gate(source, *, redux, pack):
    if not redux:
        left = source.index("    // The UE8M0 scale map", source.index("_FUSED_SWIGLU_EPILOGUE_HEADER ="))
        right = source.index("    if (lane == 0)", left)
        assert source[left:right].count("__reduce_max_sync") == 1
        source = source[:left] + """    float amax = fabsf(val);
    #pragma unroll
    for (int shfl_s = 0; shfl_s < 5; ++shfl_s) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1 << shfl_s, 32));
    }
    const float sf = fmaxf(amax, 0x1.a36e2eb1c432dp-14f) * 0x1.24924ap-9f;
    const unsigned int bits = __float_as_uint(sf);
    const unsigned int biased_exp = ((bits - 1u) >> 23) + 1u;
""" + source[right:]
    if pack:
        # Keep the ordered MMA steps and the same unpacked scale input seen by each.
        assert source.count("a_row, sfa_row,") == 10
        source = source.replace("a_row, sfa_row,", "a_row, sfa_row, scale_pack,")
        source = replace_once(source, "            sfa_row = T.alloc_local((sfa_copies,), T.int32)",
                              """            sfa_row = T.alloc_local((sfa_copies,), T.int32)
            scale_pack = T.alloc_shared((2, block_M, 4), T.uint32)""")
        source = replace_once(source, "    a_rows = tokens if gather else tiles * block_M",
                              """    assert gather and fuse_swiglu and K % 512 == 0 and block_M <= threads and 2 <= num_stages <= 4
    a_rows = tokens if gather else tiles * block_M""")
        left = source.index("        # One scale word per row covers")
        right = source.index("        # Commit this stage's", left)
        source = source[:left] + """        # Load the next four K blocks into the unused slot each period.
        # Use the same row index domain as the producer of sfa_row.
        for c in T.unroll(sfa_copies):
            i = c * threads + tx
            if ko % 4 == 0 and i < block_M:
                T.ptx_cp_async(
                    T.access_ptr(scale_pack[(ko // 4) % 2, i, 0], "w", 4),
                    T.access_ptr(SFA[T.max(sfa_row[c], 0), ko], "r", 4),
                    4,
                    sfa_row[c] >= 0,
                )
""" + source[right:]
        source = replace_once(source, "        if coded_scales:\n            # Every thread expands",
                              """        if tx < block_M:
            SFA_shared[s, tx, 0] = scale_pack[(ko // 4) % 2, tx, ko % 4]
        if coded_scales:
            # Every thread expands""")
    return source


ARMS = {"base": (False, False), "redux": (True, False),
        "pack": (False, True), "both": (True, True)}


def stage(folder, moe, name):
    redux, pack = ARMS[name]
    if name == "redux":
        return moe._grouped_fp8_fp4_gemm
    path = folder / ("gate_" + name + ".py")
    path.write_text(change_gate(Path(moe.__file__).read_text(), redux=redux, pack=pack))
    spec = importlib.util.spec_from_file_location(moe.__package__ + "." + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module._grouped_fp8_fp4_gemm


def compile_gate(folder, name, src):
    import tilelang

    lib = Path(tilelang.__file__).resolve().parent
    path = folder / (name + ".cu")
    path.write_text(src)
    obj = path.with_suffix(".cubin")
    args = ["nvcc", "-std=c++17", "--cubin", "-arch=sm_121a", "-O3",
            "--expt-relaxed-constexpr", "-Xptxas=-v", "-I" + str(lib/"src"),
            "-I" + str(lib/"3rdparty/cutlass/include"), str(path), "-o", str(obj)]
    run = subprocess.run(args, text=True, capture_output=True)
    if run.returncode:
        print(run.stderr[:1050])
        raise RuntimeError(f"{name} compiler exit {run.returncode}")
    summary = {}
    for key, pattern in [
        ("registers", r"Used (\d+) registers"), ("spill_write", r"(\d+) bytes spill stores"),
        ("spill_read", r"(\d+) bytes spill loads"), ("stack", r"(\d+) bytes stack frame")]:
        found = re.search(pattern, run.stderr)
        if not found:
            print(run.stderr[-680:])
            raise RuntimeError(f"{name} missing {key}")
        summary[key] = int(found[1])
    # The lean image has the disassembler beside Triton's compiler.
    import triton
    reader = Path(triton.__file__).parent / "backends/nvidia/bin/nvdisasm"
    dis = subprocess.run([str(reader), "-c", str(obj)], text=True, capture_output=True)
    if dis.returncode:
        print(dis.stderr[:460])
        raise RuntimeError(f"{name} instruction listing exit {dis.returncode}")
    sass = dis.stdout
    ops = re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?[UP]+\d+\s+)?([A-Z][A-Z0-9_.]*)", sass)
    assert ops, sass[:500]
    summary["instructions"] = len(ops)
    for k in ("REDUX", "SHFL", "LDGSTS", "BAR", "HMMA", "QMMA", "MMA", "IMMA", "MUFU"):
        summary[k] = sum(x.split(".")[0] == k for x in ops)
    families = {k.split(".")[0] for k in ops if "MMA" in k or "REDUX" in k}
    for k in sorted(families):
        summary[k] = sum(x.split(".")[0] == k for x in ops)
    return summary


def run():
    exponent_check()
    staging_check()
    from test_tall import plan, moe
    import tilelang
    from tilelang import tvm

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_121a"})
    p = plan(16384)
    assert p._joint and p._wave and p.tile_height(2000) == 128
    trials = [(p, "tall_gate_up"), (p, "mid_gate_up"), (p, "late_gate_up"),
              (plan(16384, 768), "prefill_gate_up")]
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        variants = {name: stage(folder, moe, name) for name in ARMS}
        for config, key in trials:
            _, args, opts = config.kernels()[key]
            assert opts["fuse_swiglu"] and args[3]
            sources = {}
            for name, fn in variants.items():
                with target, tvm.transform.PassContext(opt_level=3, config=fn.pass_configs):
                    result = tilelang.lower(fn.get_tir(*args, **opts), target=target)
                code = result.kernel_source
                call, = [l.strip() for l in str(result.host_mod).splitlines()
                         if 'T.call_packed("moe_grouped' in l]
                data = compile_gate(folder, name, code)
                data["smem"] = int(call.rsplit(", ", 1)[1].split(")")[0])
                data["stage"] = opts["num_stages"]
                data["width"] = args[0]
                data["height"] = args[4]
                data["case"] = name
                print("compiled", json.dumps(data, sort_keys=True), flush=True)
                sources[name] = data
            for old, new in (("base", "redux"), ("pack", "both")):
                a, b = sources[old], sources[new]
                assert a["smem"] == b["smem"] and a["QMMA"] == b["QMMA"] > 0
                assert a["SHFL"] == 5 * b["REDUX"] > 0 and not b["SHFL"]
                assert all(row["smem"] <= 99 * 1024 for row in (a, b))


if __name__ == "__main__":
    run()
