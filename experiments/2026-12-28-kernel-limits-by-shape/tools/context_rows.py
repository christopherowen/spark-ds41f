"""The drafter's three-layer context front by rows: the base commit's kernel against the one that reads its inputs up front. `context_rows.py`

Timed alone and behind a chained kernel that writes its input (`chained`). Before the timing, 300 chained pairs a row count with new input each time:
the writer lets the front start at once and writes late, so a front that reads before its wait, or reads its input as constant memory, writes stale records.
"""
import torch

import tilelang
import tilelang.language as T
from ab import compare
from base import load
from spark_ds41.tilelang import front as new, pdl
from spark_ds41.tilelang.cache_writer import RECORD_BYTES
from vllm.config import VllmConfig, set_current_vllm_config

PAGE, PAGES, POSITIONS, DEVICE = 128, 1024, 65536, "cuda"
ROWS = (1, 2, 3, 6, 12, 16, 24, 48, 96, 192, 512, 4608)


@tilelang.jit
def late_writer(columns: int, spins: int):
    """Copies Source to Target behind `spins` rounds of arithmetic, after it has let the next kernel start."""
    rows = T.dynamic("rows")

    @T.prim_func
    def late_writer(Source: T.Tensor((rows, columns), T.bfloat16), Target: T.Tensor((rows, columns), T.bfloat16)):
        with T.Kernel(T.ceildiv(rows, 4), threads=128) as bx:
            pdl.chain()
            tx = T.get_thread_binding()
            wait = T.alloc_var(T.float32, init=T.cast(tx, T.float32))
            for i in T.serial(spins):
                wait = wait * T.float32(0.999) + T.float32(1.0)
            for r in T.serial(4):
                for c in T.serial(columns // 128):
                    if bx * 4 + r < rows:
                        # the sum is below 1e30, so the comparison only keeps the loop alive
                        Target[bx * 4 + r, c * 128 + tx] = T.Select(wait < T.float32(1e30), Source[bx * 4 + r, c * 128 + tx], T.cast(0.0, T.bfloat16))

    return late_writer


def main():
    gen = torch.Generator(device=DEVICE).manual_seed(28)
    random = lambda *shape: torch.randn(shape, generator=gen, device=DEVICE)
    old = load("front")
    table, latent = random(POSITIONS, new.ROPE_DIM), new.KV_LATENT
    caches = [torch.zeros((PAGES, PAGE * RECORD_BYTES["swa"]), dtype=torch.uint8, device=DEVICE) for _ in range(3)]
    weights = [(random(latent) * 0.3 + 1).bfloat16() for _ in range(3)]
    with set_current_vllm_config(VllmConfig()):
        writer, quick = late_writer(3 * latent, 20000), late_writer(3 * latent, 1)
        for rows in ROWS:
            x = (random(rows, 3 * latent) * 3).bfloat16()
            source = [(random(rows, 3 * latent) * 3).bfloat16() for _ in range(4)]
            slots = (torch.randperm(PAGES, generator=gen, device=DEVICE)[: rows // PAGE + 1, None] * PAGE + torch.arange(PAGE, device=DEVICE)).reshape(-1)[:rows]
            positions = torch.arange(rows, device=DEVICE)
            front = lambda module: module.context_kv_front_3layer(x.split(latent, dim=1), weights, 1e-6, positions, table, caches, [slots] * 3, PAGE)
            many = 1 if rows > 96 else 24  # trains of launches: rows and slots of their own
            xs = [x.clone() for _ in range(many)]
            places = [torch.roll(slots, 0) if i == 0 else (torch.randperm(PAGES, generator=gen, device=DEVICE)[:1, None] * PAGE + torch.arange(PAGE, device=DEVICE)).reshape(-1)[:rows]
                      for i in range(many)]
            each = lambda module: lambda i: module.context_kv_front_3layer(xs[i].split(latent, dim=1), weights, 1e-6, positions, table, caches, [places[i]] * 3, PAGE)
            for module, name in ((old, "base"), (new, "new")):
                want = []
                for s in source:
                    x.copy_(s)
                    torch.cuda.synchronize()
                    front(old)
                    torch.cuda.synchronize()
                    want.append([c.clone() for c in caches])
                stale = 0
                for i in range(300 if rows <= 512 else 40):
                    writer(source[i % 4], x)
                    front(module)
                    torch.cuda.synchronize()
                    stale += not all(torch.equal(a, b) for a, b in zip(caches, want[i % 4]))
                print(f"rows={rows} {name}: {stale} chained launches wrote other records", flush=True)
            compare({"base": each(old), "new": each(new)}, "base", lambda i: caches, count=many,
                    served=lambda i: xs[i].copy_(source[0]), note=dict(kernel="context_front", rows=rows))
            both = lambda module: lambda i: (quick(source[0], x), front(module))
            compare({"base": both(old), "new": both(new)}, "base", lambda i: caches, count=1, states=("warm",), note=dict(kernel="writer+front", rows=rows))


main()
