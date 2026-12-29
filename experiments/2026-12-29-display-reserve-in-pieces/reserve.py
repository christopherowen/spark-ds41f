"""What the display's reserve has free, and how one Spark's tables fit into it. No engine, no weights.

reserve.py                          the free blocks, with their offsets
reserve.py CODE.py                  then the tables as CODE.py (a display_carveout.py) places them
reserve.py CODE.py before AT:MIB    with that much of the reserve taken first, as by a screen
reserve.py CODE.py after MIB        a picture of that size is wanted when the tables are in place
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


def joined(found):
    out = []
    for start, mib in sorted(found):
        if out and sum(out[-1]) == start:
            out[-1][1] += mib
        else:
            out.append([start, mib])
    return out


def show(text):
    """Take all that is free, largest blocks first, and give it back."""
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
    found = joined(blocks)
    blocks.clear()
    print(f"{text}: {sum(mib for _, mib in found)} MiB free, the largest block "
          f"{max((mib for _, mib in found), default=0)} MiB; (offset, MiB): {found}", flush=True)
    return found


def load(path):
    spec = importlib.util.spec_from_file_location("tested", path)
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    code._rm_alloc = recorded
    code._REQUIRED = True
    return code


def tables(code):
    """One Spark's tables in the order of a start: {name: (tensor, buffer)}."""
    new = hasattr(code, "_reserve_piece")
    packed, spill = ({"packed": True}, {"spill": True}) if new else ({}, {})
    rows, width, held = 129280, 4096, {}

    def note(name, table):
        buffer = None if table is None else next((c for c in code._carveouts if code._holds(c, table)), None)
        where = "NOT in the reserve"
        if buffer is not None:
            held[name] = (table, buffer)
            pieces = [p.nbytes // MIB if p.reserve else f"{p.nbytes // MIB} ordinary" for p in buffer.pieces] if new else [buffer.nbytes // MIB]
            where = f"in the reserve, pieces of {pieces} MiB"
        print(f"  {name:22} {where}; {code.total_bytes() // MIB} MiB of it in use", flush=True)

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
    return held


def main():
    driver._rm_alloc = recorded
    torch.cuda.init()
    torch.empty(1, device="cuda")
    found = show("reserve")
    if len(sys.argv) == 1:
        return
    code, when = load(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else ""
    screen = None
    if when == "before":
        at, mib = map(int, sys.argv[3].split(":"))
        below = piece((at - found[0][0]) * MIB)
        screen = piece(mib * MIB)
        below.release()
        show("with the pretended screen")
    held = tables(code)
    for name, (table, _) in held.items():
        table.view(torch.uint8).fill_(len(name))
    for name, (table, _) in held.items():
        assert bool((table.view(torch.uint8) == len(name)).all()), name
    show("with the tables")
    if when == "after":
        screen = piece(int(sys.argv[3]) * MIB)
        print(f"a picture of {sys.argv[3]} MiB {'fits' if screen else 'does NOT fit'}", flush=True)
    held.clear()
    for carveout in list(code._carveouts):
        carveout.close()
    if screen:
        screen.release()
    show("afterwards")


if __name__ == "__main__":
    main()
