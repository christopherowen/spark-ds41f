#!/usr/bin/env python3
"""own_references.py: what the swap of a page does to Python's objects in it, in a process of its own.

malloc keeps Python's larger objects, types among them, in the memory where the remains of freed
programs lie. This hands `move_programs_to_file` such pages, each with one type of ctypes that its own
calls use, and looks at the type's reference count. Runs in the image, without a GPU."""
import ctypes
import gc
import mmap
import os
import sys

from spark_ds41.worker import program_copies

PAGE = os.sysconf("SC_PAGESIZE")
folder = sys.argv[1] if len(sys.argv) > 1 else "/dev/shm"
argument = type(ctypes.byref(ctypes.c_int()))
types = {t.__name__: t for t in (argument, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_long)}


def place(address):
    with open("/proc/self/maps") as f:
        for line in f:
            first, last = (int(x, 16) for x in line.split()[0].split("-"))
            if first <= address < last:
                return " ".join(line.split()[1:2] + line.split()[5:]) or "no name"


def swaps(page, count):
    """The references of every type before the first and after the last of ``count`` swaps of ``page``."""
    gc.collect()
    gc.disable()
    program_copies.find_programs = lambda: [(page, page + PAGE)]
    before = [sys.getrefcount(t) for t in types.values()]
    for _ in range(count):
        program_copies.move_programs_to_file(folder)
    after = [sys.getrefcount(t) for t in types.values()]
    gc.enable()
    return dict(zip(types, (b - a for a, b in zip(before, after))))


print(f"Python {sys.version.split()[0]}, pages of {PAGE >> 10} KiB")
count = int(sys.argv[2]) if len(sys.argv) > 2 else 20
own = mmap.mmap(-1, 4 * PAGE)
own.write(b"x" * (4 * PAGE))
elsewhere = ctypes.addressof(ctypes.c_char.from_buffer(own)) // PAGE * PAGE + PAGE
swaps(elsewhere, 2)
usual = swaps(elsewhere, count)
print(f"references that {count} swaps of a page of their own leave: {usual}")
for name, t in types.items():
    got = swaps(id(t) // PAGE * PAGE, count)
    print(f"the page of {name}, {place(id(t))}: lost {usual[name] - got[name]} of its references in {count} swaps", flush=True)
