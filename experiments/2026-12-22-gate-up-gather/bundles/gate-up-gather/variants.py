"""Today's gate/up kernel with only its activation loads changed.

Each variant is built from the source of ``moe_ws_gate_up_fused_96`` in the image, with the
few edits below, so nothing else can differ. An edit whose text is not there exactly once
stops the test.

- ``landed``: the same 16-byte copies, but the stage is handed over when they land
  (``cp.async.mbarrier.arrive``) and the producers no longer wait for them;
- ``gather``: 24 gathers of four rows instead of 768 copies, handed over the same way.

In both, a second K step can be loading while the first still is. The regular arrive stays:
it publishes the scale words, which plain stores write.
"""

import importlib.util
import inspect
import tempfile
from pathlib import Path

import tilelang

from spark_ds41.tilelang import moe

_HEADER = """\
from spark_ds41.tilelang import moe as _moe

globals().update({k: v for k, v in vars(_moe).items() if not k.startswith("__")})
from gather4 import gather4  # noqa: E402


"""

_NO_WAIT = ("                        T.ptx_wait_group(0)\n", "")

LANDED = (
    # Two arrivals a producer: its copies have landed; its stores are visible.
    ("full = T.alloc_barrier([128] * stages)", "full = T.alloc_barrier([256] * stages)"),
    ("T.ptx_commit_group()", "T.cp_async_barrier_noinc(full[s])"),
    _NO_WAIT,
)

# The copies, from the first line to the last, and the gathers that replace them.
_COPIES = (
    """\
                        if half_tile_fastpath and (is_half != 0):
                            for c in T.unroll(half_copies):
""",
    "                        T.ptx_commit_group()\n",
)
_GATHERS = """\
                        if half_tile_fastpath and (is_half != 0):
                            if ptx == 0:
                                T.mbarrier_expect_tx(full[s], half_M * block_K)
                            if ptx < half_M // 4:
                                gather4(
                                    A, A_shared, s, ptx * 4, ko * block_K,
                                    [a_row[0], a_row[1], a_row[2], a_row[3]], full[s],
                                )
                        else:
                            if ptx == 0:
                                T.mbarrier_expect_tx(full[s], block_M * block_K)
                            if ptx < block_M // 4:
                                gather4(
                                    A, A_shared, s, ptx * 4, ko * block_K,
                                    [a_row[0], a_row[1], a_row[2], a_row[3]], full[s],
                                )
"""
GATHER = (
    ("with T.sblock(\"ws_gemm\"):", "if True:"),
    ("a_row = T.alloc_local((a_copies,), T.int32)", "a_row = T.alloc_local((4,), T.int32)"),
    # An empty tile row loads row 0. Its scale is zero and no output row is written for it.
    (
        """\
                    for c in T.unroll(a_copies):
                        seg = c * 128 + ptx
                        a_row[c] = rows_shared[seg // 8]
""",
        """\
                    for c in T.unroll(4):
                        a_row[c] = T.max(
                            rows_shared[T.min(ptx, block_M // 4 - 1) * 4 + c], 0
                        )
""",
    ),
    (_COPIES, _GATHERS),
    _NO_WAIT,
)


def edited(source, edits):
    for old, new in edits:
        first, last = old if isinstance(old, tuple) else (old, None)
        assert source.count(first) == 1, f"{source.count(first)} matches of {first!r}"
        start = source.index(first)
        end = start + len(first)
        if last is not None:
            assert source.count(last) == 1, f"{source.count(last)} matches of {last!r}"
            end = source.index(last, end) + len(last)
        source = source[:start] + new + source[end:]
    return source


def build(name, edits):
    """The jitted kernel factory of one variant, with the signature of today's."""
    source = edited(inspect.getsource(moe._build_moe_ws_gate_up_fused_96), edits)
    # TileLang reads a kernel's source from its file, so the variant needs one.
    path = Path(tempfile.mkdtemp()) / f"gate_up_{name}.py"
    path.write_text(_HEADER + source.replace("ws_gate_up_96", f"ws_gate_up_{name}"))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return tilelang.jit(
        pass_configs={
            **moe._WS_GATE_UP_PASS_CONFIGS,
            tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 3,
        },
    )(module._build_moe_ws_gate_up_fused_96)
