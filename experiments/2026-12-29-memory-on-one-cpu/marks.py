#!/usr/bin/env python3
"""Write PyTorch's own numbers for every step of 1,000 rows and more to the engine's log: marks.py CACHE.PY

Changes the unpacked copy that a boot uses, the same way in every arm. If /cache/ds41_kv_nvme/snapshot-wanted exists, the
second step of 3,500 to 4,095 rows also records every allocation, and the snapshot is written beside it.
"""
import sys

path = sys.argv[1]
text = open(path).read()
before = "        self.pause_first_fill()\n        if rows >= prompt_memory.BODY_ROWS:\n"
assert text.count(before) == 1, text.count(before)
text = text.replace(before, "        _memory_marks(rows, self)\n" + before)
text += '''

_marks = {"rows": 0, "middle": 0, "recording": False}
_KEEP = "/cache/ds41_kv_nvme/"


def _memory_marks(rows, pool):
    if rows < 1000 and _marks["rows"] < 1000:
        return
    stats = torch.cuda.memory_stats()
    if _marks["rows"] >= 1000:
        logger.info(
            "[memory_marks] step of %d rows: PyTorch peak %.0f MiB, reserved at most %.0f, afterwards %.0f in use and %.0f reserved; %d slots",
            _marks["rows"], stats["active_bytes.all.peak"] / 2**20, stats["reserved_bytes.all.peak"] / 2**20,
            stats["active_bytes.all.current"] / 2**20, stats["reserved_bytes.all.current"] / 2**20, pool.mapped_slots,
        )
    if _marks["recording"]:
        torch.cuda.memory._dump_snapshot(_KEEP + "snapshot.pickle")
        torch.cuda.memory._record_memory_history(enabled=None)
        _marks["recording"] = False
    if 3500 <= rows < 4096:
        _marks["middle"] += 1
        if _marks["middle"] == 2 and os.path.exists(_KEEP + "snapshot-wanted"):
            torch.cuda.memory._record_memory_history(max_entries=200000, stacks="python")
            _marks["recording"] = True
    if rows >= 1000:
        logger.info(
            "[memory_marks] before a step of %d rows: %.0f MiB in use and %.0f reserved; %d slots, %.0f MiB available, %.0f on this CPU's list",
            rows, stats["active_bytes.all.current"] / 2**20, stats["reserved_bytes.all.current"] / 2**20, pool.mapped_slots,
            _mem_available_bytes() / 2**20, (globals().get("cpu_list_bytes") or _cpu_list_bytes)(ctypes.CDLL(None).sched_getcpu()) / 2**20,
        )
        torch.cuda.reset_peak_memory_stats()
    _marks["rows"] = rows
'''
compile(text, path, "exec")
open(path, "w").write(text)
