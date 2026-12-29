"""The tests of packing and unpacking alone, with the C code but without the reader."""
# Beside it: packed.py and _packed.h of spark_ds41/expert_slots, test_packed_tiles.py, and new.so and old.so (the same code before the limit for damaged pieces), each from
#   gcc -O3 -shared -fPIC -I. -o new.so -x c - < packed_shim.c
import ctypes, re, sys, types
import numpy as np
src = open("packed.py").read().replace("from . import _native\n", "_native = None\n"); packed = types.ModuleType("packed"); sys.modules["packed"] = packed; exec(compile(src, "packed.py", "exec"), packed.__dict__)
root = types.ModuleType("spark_ds41"); slots = types.ModuleType("spark_ds41.expert_slots"); slots.packed = packed; root.expert_slots = slots; sys.modules["spark_ds41"], sys.modules["spark_ds41.expert_slots"] = root, slots
ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
class Reader:
    def __init__(self, so): self.lib = ctypes.CDLL(so); self.lib.pack.restype = ctypes.c_size_t
    def pack_tiles(self, table, one, tiles, out):
        table, sizes, at = np.frombuffer(table, np.uint16), [], 0
        for i in range(0, len(tiles), 1 << 20):
            x = tiles[i : i + (1 << 20)]; d = np.zeros(len(x), np.uint8); used = self.lib.pack(ptr(table), int(one), ptr(x), ctypes.c_size_t(len(x)), ptr(d), ctypes.c_size_t(len(x) - 4096)); n = (used + 4095) // 4096 * 4096 if used else len(x)
            out[at : at + n] = d[:n] if used else x; sizes.append(n); at += n
        return tuple(sizes)
    def unpack_tiles(self, table, src, out):
        if len(src) == len(out): out[:] = src
        else: self.lib.unpack(ptr(np.frombuffer(table, np.uint16)), ptr(src), ptr(out), ctypes.c_size_t(len(out)))
text = open("test_packed_tiles.py").read(); text = re.sub(r"from \.test_native[^\n]*\n", "", text); text = text[: text.index("class _PackedPool")]
import pytest
space = {}; exec(compile(text.replace("@pytest.fixture\ndef reader", "def unused").replace("(monkeypatch, disk)", "()"), "t", "exec"), space)
for so in ("./old.so", "./new.so"):
    r = Reader(so); print(so)
    t = space["_tiles"](np.random.default_rng(1), 1 << 20); print([sum(r.pack_tiles(packed.fit_tables(t, k).tobytes(), not k, t, np.zeros(1 << 20, np.uint8))) / (1 << 20) for k in (False, True)])
    for n in (1 << 20, (1 << 20) + (256 << 10), 5 * (1 << 20) // 8):
        for sign in (False, True): space["test_tiles_are_the_same_after_packing"](r, n, sign); 
    for kind in ("random", "half-zero"): space["test_tiles_that_do_not_suit_the_form_stay_as_they_are"](r, kind)
    print(" same after packing, plain where it does not suit")
    for n in (1 << 20, 256 << 10):
        try: space["test_a_damaged_piece_is_read_within_its_plain_size"](r, n); print(" damaged piece within its size", n)
        except AssertionError as e: print(" damaged piece", n, "FAILS")
