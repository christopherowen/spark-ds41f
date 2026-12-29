"""usage: layers.py RECORDING.inputs OUT_DIR    The router inputs of the recorded positions sorted by layer: xLL.npy, [position, 6 rows, width], the bits of BF16."""
import sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
src, out = sys.argv[1:3]
z = np.load(f"{out}/steps.npz"); at, shape = z["input"], tuple(z["inputs_shape"]); rec = int(np.prod(shape)) * 2
L, rows, W = shape = tuple(int(v) for v in shape); files = [np.lib.format.open_memmap(f"{out}/x{l:02d}.npy", "w+", np.int16, (len(at), 6, W)) for l in range(L)]
def part(a):
    with open(src, "rb", buffering=0) as f:
        for p in range(a, min(a + 128, len(at))):
            f.seek(int(at[p]) * rec); x = np.frombuffer(f.read(rec), np.int16).reshape(shape)
            for l in range(L): files[l][p] = x[l, :6]
with ThreadPoolExecutor(12) as pool: list(pool.map(part, range(0, len(at), 128)))
for f in files: f.flush()
print("layers written", len(at), shape)
