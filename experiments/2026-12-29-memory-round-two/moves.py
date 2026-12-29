#!/usr/bin/env python3
"""Write to the engine's log how many slots lose and get memory, when, and how long it takes: moves.py CACHE.PY

Changes the unpacked copy that a boot uses, the same way in both arms. Shows how soon the lent slots come back after a long prompt.
"""
import sys

path = sys.argv[1]
text = open(path).read()
text += '''

def _log_moves(name):
    import functools

    move = getattr(GlobalExpertSlotPool, name, None)
    if move is None:
        return

    @functools.wraps(move)
    def logged(self, *args, **kwargs):
        before, began = self.mapped_slots, time.perf_counter()
        try:
            return move(self, *args, **kwargs)
        finally:
            if self.mapped_slots != before:
                logger.info(
                    "[memory_marks] %s: %d to %d of %d slots in %.0f ms, %.2f GiB available",
                    name, before, self.mapped_slots, self.total_slots, 1e3 * (time.perf_counter() - began), _mem_available_bytes() / 2**30,
                )

    setattr(GlobalExpertSlotPool, name, logged)


for _name in ("_release_memory", "_lend_to_step", "_take_memory_back"):
    _log_moves(_name)
'''
compile(text, path, "exec")
open(path, "w").write(text)
