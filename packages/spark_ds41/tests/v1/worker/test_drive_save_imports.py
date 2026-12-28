# SPDX-License-Identifier: Apache-2.0
"""A transfer of the Python drive engine imports nothing on its own thread.

The engine asks whether experts or Engram rows are being read before it writes. That
question once imported both packages on the transfer's thread. An import gives up the
interpreter's lock at every file it touches, and beside a caller that polls without a
pause each return of the lock takes a switch interval (5 ms): one save of 48 KiB took
236 seconds."""

import subprocess
import sys
from types import SimpleNamespace

from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
from spark_ds41.kv_offload import worker

SAVE = """
import ctypes, sys, time
from spark_ds41.kv_offload.worker import _PortableRingEngine

def imported():
    return sorted(m for m in sys.modules if m.startswith(("spark_ds41.expert_slots", "spark_ds41.engram_rows")))

assert not imported(), "the test no longer shows anything: something imports these before a save"
engine = _PortableRingEngine(sys.argv[1], 4, 8192, 12288, 7, True)
block = ctypes.create_string_buffer(b"x" * 8192, 8192)
engine.submit(1, True, [ctypes.addressof(block)], [8192], [0], [1], [1])
while not (done := engine.poll_finished()):
    time.sleep(0.001)
engine.close()
assert done[0].success
assert not imported(), imported()
"""


def test_a_save_imports_nothing(tmp_path):
    run = subprocess.run(
        [sys.executable, "-c", SAVE, str(tmp_path / "ring.bin")],
        capture_output=True, text=True, timeout=300,
    )
    assert run.returncode == 0, run.stderr[-2000:]


def test_a_pool_that_is_there_is_seen(monkeypatch):
    monkeypatch.setattr(GlobalExpertSlotPool, "_active_pool", None)
    assert not worker._default_cotenant_active()[0]
    pool = SimpleNamespace(_w2_pending=[1], _prefill_demand_depth=0)
    monkeypatch.setattr(GlobalExpertSlotPool, "_active_pool", pool)
    assert worker._default_cotenant_active()[0] and worker._default_expert_io_busy()
