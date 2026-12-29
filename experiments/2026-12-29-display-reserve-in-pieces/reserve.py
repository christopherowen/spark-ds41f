"""What the display's reserve has free, and how one Spark's tables fit into it. No engine, no weights.

reserve.py                     the free blocks, with their offsets
reserve.py CODE.py [SCREEN]    then the tables as CODE.py (a display_carveout.py) places them;
                               SCREEN = OFFSET:MIB first holds that much there, as a screen would
"""

import importlib.util
import sys

import torch

from spark_ds41.worker import display_carveout as driver

MIB = 1 << 20
blocks = []
rm_alloc = driver._rm_alloc


def recorded(fd, client, parent, handle, kind, params):
    result = rm_alloc(fd, client, parent, handle, kind, params)
    if kind == driver._NV01_MEMORY_SYSTEM:
        blocks.append((params.offset // MIB, params.size // MIB))
    return result


def piece(nbytes):
    try:
        return driver._reserve_piece(nbytes, device_index=0, cacheable=True)
    except OSError as error:
        assert "0x51" in str(error), error


def free_blocks():
    """Take everything, largest blocks first, and give it back."""
    blocks.clear()
    held, size = [], 2048 * MIB
    while size:
        taken = piece(size)
        if taken is None:
            size = size // 2 // driver._GRANULE * driver._GRANULE
        else:
            held.append(taken)
    for taken in held:
        taken.release()
    found = []
    for start, mib in sorted(blocks):
        if found and sum(found[-1]) == start:
            found[-1][1] += mib
        else:
            found.append([start, mib])
    return found


def show(text):
    found = free_blocks()
    print(f"{text}: {sum(mib for _, mib in found)} MiB free, blocks (offset, MiB): {found}", flush=True)


def tables(path):
    spec = importlib.util.spec_from_file_location("tested", path)
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    code._REQUIRED = True
    new = hasattr(code, "_reserve_piece")
    packed, spill = ({"packed": True}, {"spill": True}) if new else ({}, {})
    rows, width, held = 129280, 4096, {}

    def note(name, table):
        in_reserve = 0 if table is None else code.holds(table)
        held[name] = table
        print(f"  {name:22} {'in the reserve' if in_reserve else 'NOT in the reserve'}, "
              f"{code.total_bytes() / MIB:.0f} MiB of it in use", flush=True)

    embedding = code.allocate((rows, width), torch.bfloat16, "cuda:0", **packed)
    embedding.fill_(1)
    view = embedding.view(torch.uint8).reshape(-1)[: rows * width * 3 // 2].view(rows, -1)
    del embedding
    view = code.compact(view)
    note("embedding, packed", view)
    del view
    note("head, packed", code.allocate((rows, width * 3 // 2), torch.uint8, "cuda:0", optional=True, **spill))
    note("head's screening table", code.allocate((rows, width), torch.uint8, "cuda:0", optional=True, cacheable=False))
    note("drafter's table", code.allocate((rows, 1792), torch.bfloat16, "cuda:0", optional=True, **spill))
    for name, table in held.items():
        if table is not None:
            table.view(torch.uint8).fill_(len(name))
    for name, table in held.items():
        if table is not None:
            assert bool((table.view(torch.uint8) == len(name)).all()), name
    print("  pieces:", [len(getattr(c, "pieces", "1")) for c in code._carveouts], flush=True)
    held.clear()
    for carveout in list(code._carveouts):
        carveout.close()


driver._rm_alloc = recorded
torch.cuda.init()
torch.empty(1, device="cuda")
show("reserve")
if len(sys.argv) > 1:
    screen = None
    if len(sys.argv) > 2:
        offset, mib = map(int, sys.argv[2].split(":"))
        first = free_blocks()[0][0]
        below = piece((offset - first) * MIB) if offset > first else None
        screen = piece(mib * MIB)
        if below:
            below.release()
        show("with the pretended screen")
    tables(sys.argv[1])
    if screen:
        screen.release()
    show("afterwards")
