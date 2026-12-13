"""Preserve all four-chunk folds and try overlapping loads and the two GEMMs."""
import json
from pathlib import Path
import sys
import tempfile

import mla
from mixed import time_calls
from mla import torch


def specialize(src, mode):
    # Only for the TP4 extend kernel with four full chunks per segment.
    assert mla.ref.SEGMENT_CHUNKS == 4
    start = src.index("                    for c in T.serial(G):")
    end = src.index("                    # Fold the segment", start)
    loop = src[start:end]
    body = loop[loop.index("                        if chunk < chunks:"):]
    stage = body[body.index("                            if chunk + 1"):]
    stage = stage[:stage.index("                            chunk_update(")]
    update = body[body.index("                            chunk_update("):]
    assert body.count(stage) == 1 and body.count(update) == 1
    extra = ""
    if mode == "ahead":
        raw = src[src.index("            staged_swa = T.alloc_shared("):
                  src.index("            slots = T.alloc_shared(")]
        extra = raw.replace("staged_", "next_")
        prime = ("                if active_end > 1:\n"
                 "                    stage_chunk(SwaRecords, IdxRecords, 1, slots, BI,\n"
                 "                                next_swa, next_idx, copy_slot)\n")
        body = body.replace("T.ptx_wait_group(0)", """if chunk + 1 < active_end:
                                T.ptx_wait_group(1)
                            else:
                                T.ptx_wait_group(0)""")
        body = body.replace(stage, stage.replace("chunk + 1", "chunk + 2"))
        src = src[:start] + src[end:]
        src = src.replace("                for seg in T.serial(active_segs):",
                          prime + "                for seg in T.serial(active_segs):", 1)
    else:
        src = src[:start] + src[end:]
    if mode == "pair":
        # Reuse the first KV tile for the epilogue once all warps are done.
        src = src.replace("            Q_shared = T.alloc_shared([block_H, D], dtype)",
                          "            Q_reg = T.alloc_fragment([block_H, D], dtype)", 1)
        src = src.replace("                load_q(Q, row, h0, Q_shared)", "                load_q(Q, row, h0, Q_reg)", 1)
        extra = """            KV_other = T.alloc_shared([BI, D], dtype)
            s_other = T.alloc_fragment([block_H, BI], accum_dtype)
"""
        lo = src.index("                # WO-A's input")
        hi = src.index("    @T.prim_func", lo) if "    @T.prim_func" in src[lo:] else len(src)
        src = src[:lo] + src[lo:hi].replace("Q_shared", "KV_shared") + src[hi:]
        lo = src.index("    @T.macro\n    def chunk_update(")
        hi = src.index("    @T.macro\n    def clear_segment", lo)
        macro = src[lo:hi]
        dot = macro[macro.index("        T.gemm("):macro.index("        for h, i in T.Parallel")]
        src = src[:lo] + macro.replace(dot, "").replace("chunk_update(", "consume(") + src[lo:]
        body = body.replace(update, """                            T.gemm(Q_reg, KV_shared, acc_s, transpose_B=True,
                                   policy=T.GemmWarpPolicy.FullRow, clear_accum=True)
""")
    pair = "                    for pair in T.serial(2):\n"
    for j in (0, 1):
        block = body
        if mode == "ahead" and j:
            block = body.replace("staged_", "next_")
        if mode == "pair" and j:
            block = body.replace("KV_shared", "KV_other").replace("acc_s", "s_other")
        pair += substitute(block, j)
    if mode == "pair":
        pair += """                        consume(Q_reg, KV_shared, slots, (seg*G + pair*2)*BI,
                                P_shared, acc_s, acc_g, m_g, l_g, m_prev, alpha, row_sum)
                        consume(Q_reg, KV_other, slots, (seg*G + pair*2 + 1)*BI,
                                P_shared, s_other, acc_g, m_g, l_g, m_prev, alpha, row_sum)
"""
    return src.replace("            slots = T.alloc_shared(", extra + "            slots = T.alloc_shared(", 1
                       ).replace("                    # Fold the segment", pair + "                    # Fold the segment", 1)


def substitute(block, j):
    import re
    return re.sub(r"\bchunk\b", f"(seg * G + pair * 2 + {j})", block)


def run(native=False):
    torch.manual_seed(1017)
    src = Path(mla.ref.__file__).read_text()
    with tempfile.TemporaryDirectory() as folder:
        mods = {"base": mla.ref}
        installed = "lookahead: bool" in src
        if installed:
            mods["ahead"] = mla.ref
        else:
            for name in (("two", "ahead") if native else ("two", "ahead", "pair")):
                mods[name] = mla.variant(Path(folder), name, specialize(src, name))
        for page in (128, 256):
            kernels = {}
            for name, mod in mods.items():
                try:
                    kernels[name] = mod.sparse_mla_fwd_v41(
                        16, 128, 512, page, "extend", swa_page_size=128, block_H=16, threads=128,
                        **({"lookahead": name == "ahead"} if installed else {}))
                except Exception as exc:
                    print("compile-failed", page, name, type(exc).__name__, str(exc)[-640:])
                    if name == "base":
                        raise
            assert len(kernels) > 1
            cases = (
                (128, 512, True, True), (1024, 4096, True, True), (2000, 2048, True, False),
                (2560, 32768, False, False), (16192, 16384, False, False),
                (2000, 131072, False, False), (512, 262144, False, True),
                (512, 524288, False, False), (512, 1048576, False, True),
            )
            if native:
                cases = [(2560 if e < 16384 else 16192, e, False, False)
                         for e in (2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)]
                if page == 256:
                    cases.append((16192, 1048576, False, False))
            if installed and native:
                cases.extend([(128, 512, True, True), (1024, 4096, True, True),
                              (2000, 2048, True, False), (512, 262144, False, True)])
            for n, extent, partial, holes in cases:
                args = mla.case(n, extent, page, partial, holes)
                out = {k: torch.empty_like(args[0]) for k in kernels}

                def launch(k):
                    kernels[k](*args, out[k])

                def verify(k):
                    assert torch.isfinite(out[k]).all(), (k, page, n)
                    assert torch.equal(out[k].view(torch.int16), out["base"].view(torch.int16)), (k, page, n)

                us, med = time_calls(launch, list(kernels), verify, False)
                print("record", json.dumps(dict(rows=n, extent=extent, page=page, partial=partial,
                      holes=holes, exact=True, peak=torch.cuda.max_memory_allocated(), us=us, med=med)))
                print("median", page, n, extent, med)
                del out, args
    print("SUCCESS")


if __name__ == "__main__":
    run(sys.argv[1:] == ["native"])
