"""Regression tests for Engram CTRL_ROWS_SEQ publish-visibility hardening (#1531)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
READER_C = ROOT / "packages" / "spark_ds41" / "spark_ds41" / "engram_rows" / "_reader.c"
TILELANG_ENGRAM = ROOT / "packages" / "spark_ds41" / "spark_ds41" / "tilelang" / "engram_rows.py"
ROWS_PY = ROOT / "packages" / "spark_ds41" / "spark_ds41" / "engram_rows" / "rows.py"


def _load_rows_failure_fn():
    """Extract EngramRows.failure logic without importing torch/CUDA bindings."""
    text = ROWS_PY.read_text(encoding="utf-8")
    assert "lost mapped-host wake-up: reader already published target step" in text
    assert "((last_published - failed) & 0xFFFFFFFF) < 0x80000000" in text
    return text


def test_reader_c_drains_ctrl_rows_seq_to_full_system_on_arm64() -> None:
    text = READER_C.read_text(encoding="utf-8")
    pattern = (
        r"dmb sy.*?"
        r"__atomic_store_n\(&reader->control\[CTRL_ROWS_SEQ\],\s*step\.sequence,\s*__ATOMIC_RELEASE\);.*?"
        r"dsb sy.*?"
        r"control_store\(reader,\s*CTRL_PHASE,\s*PHASE_IDLE\);"
    )
    assert re.search(pattern, text, re.S), (
        "Expected ARM64 dmb sy -> stlr (CTRL_ROWS_SEQ) -> dsb sy -> PHASE_IDLE ordering"
    )


def test_tilelang_wait_has_pre_trap_recheck_and_slow_poll_backoff() -> None:
    text = TILELANG_ENGRAM.read_text(encoding="utf-8")
    wait_start = text.index("engram_wait_rows_cta(void *control)")
    wait_end = text.index("engram_wait_rows(void *control)")
    body = text[wait_start:wait_end]

    # Pre-trap fence + final re-check only on timeout (not on reader failure).
    assert "if (phase != ENGRAM_PHASE_FAILED)" in body
    assert 'asm volatile("fence.sc.sys;" ::: "memory");' in body
    assert "if ((int)(seen - target) >= 0)" in body
    # Periodic fence and backoff inside the slow-poll branch only.
    assert "if ((polls & 4095u) == 0u)" in body
    assert 'asm volatile("fence.acq_rel.sys;" ::: "memory");' in body
    assert 'asm volatile("nanosleep.u32 64;");' in body
    # Fast path (polls == 1) remains a single acquire load + compare.
    fast_path = body[: body.index("if ((polls & 63u) == 0u)")]
    assert "nanosleep" not in fast_path
    assert "fence." not in fast_path


def test_engram_rows_failure_flags_lost_wakeup_only_when_idle_and_published() -> None:
    _load_rows_failure_fn()

    class _FakeNative:
        CTRL_FAILED_SEQ = 34
        CTRL_WAITED_US = 33
        CTRL_PHASE = 48
        CTRL_PHASE_SEQ = 49
        CTRL_ROWS_SEQ = 16

        @staticmethod
        def status(_reader):
            return {"failure": None}

    class _FakeRows:
        native = _FakeNative()
        _reader = object()

        def __init__(self, ctrl: np.ndarray) -> None:
            self._control = ctrl

    # Load failure() body using exec on minimal namespace matching rows.py PHASES.
    spec_text = ROWS_PY.read_text(encoding="utf-8")
    phases_match = re.search(r"PHASES = \{.*?\}", spec_text, re.S)
    fn_match = re.search(r"(    def failure\(self\).*?)(?=\n    def raise_if_failed)", spec_text, re.S)
    assert phases_match and fn_match
    ns: dict[str, object] = {}
    src = phases_match.group(0) + "\nclass _C:\n" + fn_match.group(1) + "\n"
    exec(src, ns)
    failure_fn = ns["_C"].failure

    # Case 1: reader idle and already published target step -> lost wake-up tag.
    ctrl = np.zeros(64, dtype=np.uint32)
    ctrl[34] = 170459
    ctrl[33] = 30000009
    ctrl[48] = 0
    ctrl[49] = 170459
    ctrl[16] = 170459
    msg = failure_fn(_FakeRows(ctrl))
    assert "lost mapped-host wake-up" in msg

    # Case 2: reader idle and behind target step -> no lost wake-up tag.
    ctrl[16] = 170458
    msg_behind = failure_fn(_FakeRows(ctrl))
    assert "lost mapped-host wake-up" not in msg_behind

    # Case 3: cyclic uint32 wraparound (failed=0xFFFFFFFF, published=1) -> lost wake-up tag.
    ctrl[34] = 0xFFFFFFFF
    ctrl[16] = 1
    msg_wrap = failure_fn(_FakeRows(ctrl))
    assert "lost mapped-host wake-up" in msg_wrap

    # Case 4: reader failed (phase=3) -> no lost wake-up tag.
    ctrl[48] = 3
    msg_failed = failure_fn(_FakeRows(ctrl))
    assert "lost mapped-host wake-up" not in msg_failed


def test_rows_py_parses_cleanly() -> None:
    assert importlib.util.spec_from_file_location("_rows_syntax_check", ROWS_PY) is not None
    compile(ROWS_PY.read_text(encoding="utf-8"), str(ROWS_PY), "exec")
