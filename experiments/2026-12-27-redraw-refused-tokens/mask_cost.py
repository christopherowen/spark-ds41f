#!/usr/bin/env python3
"""The grammar mask alone, off the engine: host copy and kernel by number of masks.

Runs inside the serving image on one GPU. ``shard`` masks a rank's quarter of the
vocabulary from the same words.
"""

import statistics as st
import time

import numpy as np
import torch

from spark_ds41.sampling import tilelang_structured
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool

VOCAB, STRIDE = 129280, 8
WORDS = VOCAB // 32
device = torch.device("cuda")


def main():
    pool = UvaBufferPool((1, WORDS), torch.int32)
    keys_pool = UvaBufferPool(1, torch.int32)
    print("masks  part   allowed   copy ms  kernel ms (median of 30)")
    for reqs in (1, 8, 16, 32, 64):
        rows = reqs * 6
        logits = torch.zeros((rows, VOCAB), dtype=torch.bfloat16, device=device)
        cu = torch.arange(0, rows + 1, 6, dtype=torch.int32, device=device)
        keys = [r * STRIDE + p for r in range(reqs) for p in range(6)]
        for name, fill in (("all", -1), ("none", 0)):
            words = np.full((len(keys), WORDS), fill, dtype=np.int32)
            for part in ("full", "shard"):
                copies, kernels = [], []
                for i in range(40):
                    t0 = time.perf_counter()
                    k = keys_pool.copy_to_uva(keys)
                    b = pool.copy_to_uva(words)
                    t1 = time.perf_counter()
                    target = logits
                    if part == "shard":
                        b, target = b[:, : WORDS // 4], logits[:, : VOCAB // 4]
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    tilelang_structured.apply_grammar_bitmask(
                        target, k, cu, None, None, b, STRIDE
                    )
                    e1.record()
                    e1.synchronize()
                    if i >= 10:
                        copies.append(1000 * (t1 - t0))
                        kernels.append(e0.elapsed_time(e1))
                print(f"{len(keys):5d}  {part:<6} {name:<7} {st.median(copies):8.3f}"
                      f"  {st.median(kernels):8.3f}", flush=True)


if __name__ == "__main__":
    main()
