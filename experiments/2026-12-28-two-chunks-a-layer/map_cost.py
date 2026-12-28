"""usage (in the image, on a free GPU): map_cost.py

How long it takes to move the slots' memory: map and unmap 526, 679 and 1,205 slots of 17 MiB."""
import time

import torch

from spark_ds41.expert_slots.cache import _MappedDeviceArray

SLOT = 17 << 20
torch.zeros(1, device="cuda")
array = _MappedDeviceArray(1305 * SLOT, [100 * SLOT, 779 * SLOT], 0)
for turn in range(3):
    for slots in (779, 1305, 779, 100, 1305, 100):
        before = array.end
        t = time.perf_counter()
        array.map_to(slots * SLOT)
        torch.cuda.synchronize()
        print(turn, f"{(array.end - before) / 2**30:+6.1f} GiB {1e3 * (time.perf_counter() - t):7.1f} ms", flush=True)
for slots in (526, 1205):
    t = time.perf_counter()
    held = [torch.empty(SLOT * slots // 8, dtype=torch.uint8, device="cuda") for _ in range(8)]
    torch.cuda.synchronize()
    a = time.perf_counter()
    del held
    torch.cuda.empty_cache()
    print(f"PyTorch, 8 pieces of {slots} slots: allocate {1e3 * (a - t):.1f} ms, empty_cache {1e3 * (time.perf_counter() - a):.1f} ms")
