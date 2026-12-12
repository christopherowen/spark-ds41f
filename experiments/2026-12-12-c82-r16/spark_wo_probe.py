"""Diagnostic only. Preserve FP32 up to the existing WO quantizers on both schedules."""
import hashlib
import os
from pathlib import Path
import sys
import textwrap
import spark_arithmetic_probe as probe

GEMM = "spark_ds41.tilelang.gemm"
MLA = "spark_ds41.tilelang.sparse_mla"
HASHES = {
    GEMM: "8f9f6b8ddbe17361bda38d0691a55fbce7366c7bf09ec25de3d11971c6adbcdb",
    MLA: "b85e0a0521a696ca522ca636c2ad3cd97f163a51b29059d31cf8e4b74daf2653",
}


def edits(name, raw):
    if name == GEMM:
        # Split decode and in-kernel accumulation use the same summation order.
        return [
            ("            for r, e in T.Parallel(block_M * blocks, 32):\n"
             "                X[r, e] = T.Cast(T.float32, T.Cast(T.bfloat16, X[r, e]))\n", ""),
            ("C_shared = T.alloc_shared((block_M, block_N), T.bfloat16)\n"
             "            C_local = T.alloc_fragment((block_M, block_N), T.float32)\n"
             "            C_total = T.alloc_fragment(",
             "C_shared = T.alloc_shared((block_M, block_N), T.float32)\n"
             "            C_local = T.alloc_fragment((block_M, block_N), T.float32)\n"
             "            C_total = T.alloc_fragment("),
        ]
    # Extend and decode always receive BF16 output after the MXFP8 round trip.
    start = raw.index("                # WO-A's input, staged")
    end = raw.index("                        T.reduce_absmax(X", start)
    old = raw[start:end]
    # Keep the original attention tile and reduction order. Only stage
    # the independent heads consumed by one output quantization iteration.
    # A full 16-head FP32 temporary took 103744 B including the other
    # shared buffers, above the SM121 launch limit.
    rotate = old[old.index("                for h, i in T.Parallel(block_H, half_rope)"):
                 old.index("                for h_step in T.serial")]
    rotate = (rotate.replace("block_H, half_rope", "h_chunk, half_rope")
              .replace("h0 + h < heads", "h0 + h_base + h < heads")
              .replace("T.bfloat16, T.ieee_fmaf", "T.float32, T.ieee_fmaf")
              .replace("Q_shared", "wo_acc"))
    convert = old[old.index("                        for r, e in T.Parallel"):]
    convert = convert.replace("Q_shared", "wo_acc").replace("h_base + r //", "r //")
    widen = """                for h_step in T.serial(block_H // h_chunk):
                    h_base = h_step * h_chunk
                    if h0 + h_base < heads:
                        T.sync_threads()
                        for h, d in T.Parallel(block_H, D):
                            if h // h_chunk == h_step:
                                wo_acc[h % h_chunk, d] = T.fmul(acc_o[h, d], L[h])
                        T.sync_threads()
""" + textwrap.indent(rotate, "        ") + convert
    helper = raw[raw.index("def wo_input("):raw.index("    _reference_roundtrip(O_shared,")]
    return [
        ("            acc_o = T.alloc_fragment([block_H, D], accum_dtype)",
         "            acc_o = T.alloc_fragment([block_H, D], accum_dtype)\n"
         "            wo_acc = T.alloc_shared([h_chunk, D], accum_dtype)"),
        (old, widen),
        ("O_shared = T.alloc_shared([1, D], dtype)", "O_shared = T.alloc_shared([1, D], accum_dtype)"),
        (helper, helper.replace("T.bfloat16, T.ieee_fmaf", "T.float32, T.ieee_fmaf")),
    ]


def setup(name, path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[name]:
        raise RuntimeError(f"unrecognized {name}")
    probe.ARMS[name] = (name, HASHES[name], edits(name, raw.decode()))


class Loader(probe.Control):
    def __init__(self, name):
        self.module = self.arm = name

    def exec_module(self, module):
        setup(self.module, module.__file__)
        super().exec_module(module)


def install():
    if any(isinstance(c, Loader) for c in sys.meta_path):
        return
    # The prepare index hashes the installed package on disk. This probe
    # substitutes sources at import time, so include both external sources
    # in the index provenance before any worker imports the model.
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(probe.__file__).read_bytes())
    os.environ["SPARK_DS41F_R16_PROBE_HASH"] = digest.hexdigest()
    for name in HASHES:
        if name in sys.modules:
            raise RuntimeError(f"{name} already loaded")
        sys.meta_path.insert(0, Loader(name))
    sys.meta_path.insert(0, probe.Control("activation"))


if __name__ == "__main__":
    for name in HASHES:
        path = Path("packages/spark_ds41", *name.split(".")).with_suffix(".py")
        setup(name, path)
        source = probe.source(path, name)
        compile(source, str(path), "exec")
        print(name, hashlib.sha256(source.encode()).hexdigest())
