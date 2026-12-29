#!/usr/bin/env python3
"""Write PyTorch's own numbers for every step of 1,000 rows and more to the engine's log: marks.py CACHE.PY

Changes the unpacked copy that a boot uses, the same way in every arm.
"""
import sys

path = sys.argv[1]
text = open(path).read()
before = "        if self.memory_slots == 0 or not self._allocated:\n            return\n        self.pause_first_fill()\n"
assert text.count(before) == 1, text.count(before)
text = text.replace(before, "        _memory_marks(rows, self)\n" + before)
text += '''

_marks = {"rows": 0}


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
