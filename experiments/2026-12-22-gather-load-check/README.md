# Do gather loads work on this GPU, and are they as fast as our copies?

**Status: not compiled, not measured on a GPU.** Base commit: `31c4a3e2690`, on candidate-88's r4 image.

**One variable:** the instruction that fills an activation tile. The tile and its bytes are the same.

## Why

The routed experts' gate/up kernel reads its 96 activation rows from all over a prefill chunk. It issues 768 copies of 16 bytes for every 128 columns, and its producer threads then wait for them to land.

A gather load (`cp.async.bulk.tensor` with `tile::gather4`) names four rows in one instruction, so the same tile takes 24. The hardware then marks the tile ready by itself.

NVIDIA's PTX manual lists the form we need for this GPU's architecture. TileLang's own test of it does not cover this architecture, so it needs a check here before a kernel relies on it.

## Change

`gather4.py` emits the instruction into any four rows of a larger tile. It uses intrinsics TileLang already has, so neither TileLang nor production code changes.

`bench.py` fills the gate/up kernel's tile, in its swizzled layout, both ways:

- **Bytes:** every byte of 1,152 tiles against the source, ten times. The row lists are ascending ones like prefill's, and random ones with repeats.
- **Speed:** the same loads alone, two tiles in flight, from memory (18,432 rows) and from a warm L2 (2,048 rows).

## Risks

- A wrong swizzle would put the right bytes in the wrong place. The byte check covers all eight row positions of the pattern.
- From memory, both ways may only show the memory's speed. The warm L2 case shows the cost of issuing the loads.
- Rows past the end of the matrix are not tested. The kernels here never ask for one.

## To run

`kernel.json` runs the bundle on dgx1 and dgx4. It needs no build.

**Pass:** no wrong byte on either node, and gather at least as fast as the copies in both speed cases. Then run [the gate/up test](../2026-12-22-gate-up-gather/README.md). Otherwise stop here.

## Results (`r5`, `dgx1` & `dgx4`)

- **Byte parity:** `0` wrong bytes across all `1,152` tiles × `10` runs for both `routed` (ascending) and `random` (with repeats) row lists at `18,432` and `2,048` rows (`dgx1` and `dgx4` agree).
- **Cold DRAM (`18,432` rows):** `copies = 2,415.3 us` (`234.4 GB/s`) -> **`gather = 1,751.8 us` (`323.2 GB/s`, `+37.9%` faster)**.
- **Warm L2 (`2,048` rows):** `copies = 534.3 us` (`1,059.8 GB/s`) -> **`gather = 374.6 us` (`1,511.6 GB/s`, `+42.6%` faster)**.
- **Conclusion: passed; proceed to `2026-12-22-gate-up-gather`.**
