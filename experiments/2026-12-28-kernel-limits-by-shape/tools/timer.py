"""Checks ab.py's timer: one launch at a time against trains, for kernels of known, slightly different length. `timer.py`

A kernel spins N rounds of arithmetic. Its single-launch time minus that of the shortest kernel must rise as the train's time does, not in steps.
"""
import statistics

import torch

import ab
import tilelang
import tilelang.language as T


@tilelang.jit
def spin(rounds: int):
    @T.prim_func
    def spin(Out: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128) as bx:
            tx = T.get_thread_binding()
            v = T.alloc_var(T.float32, init=T.cast(tx, T.float32))
            for i in T.serial(rounds):
                v = v * T.float32(0.999) + T.float32(1.0)
            Out[tx] = v

    return spin


ab.buffers.extend(torch.empty(size, dtype=torch.uint8, device="cuda") for size in (ab.FLUSH, 1 << 20))
out, first = torch.empty(128, device="cuda"), None
for rounds in range(1000, 5000, 400):
    kernel = spin(rounds)
    launch = lambda i: kernel(out)
    for _ in range(20):
        ab.timed(launch, 64, "warm", None)
    train = statistics.fmean(ab.timed(launch, 100, "warm", None) for _ in range(20))
    one = ab.middle([ab.timed(launch, 1, "warm", None) for _ in range(320)])
    first = first or (train, one)
    print(f"rounds {rounds}: a launch of a train {train:6.2f} us, more than the first {train - first[0]:5.2f}; one launch {one:6.2f} us, more than the first {one - first[1]:5.2f}", flush=True)
