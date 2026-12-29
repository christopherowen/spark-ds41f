# The experts' result rows of a prompt are written in place

**Status: tested and timed alone on 29 December 2026, no engine yet.** 63 unit tests passed, among them equal bits in two and three waves and the order of launches; a layer in two waves loses 2.5% of its time at 2,048 rows, 9.5% at
8,192 and 13% at 32,816 to the copy that is now gone. Next: one boot on one Spark, together with the read-ahead for the next chunk. Base: `09ae09fccde` (`exp/2026-12-29-proven-next`).

**One variable:** in a prompt step from 2,048 rows on, whose layer reads experts, the down kernel writes into the buffer that the join reads. Before, it wrote into a buffer of its own and a second
kernel, `copy_valid_routes`, copied every row onto the same row number of the other buffer. There is no switch.

## Why the copy did nothing

The 96-row tiles have `route_output`: the dispatch writes `Order[pos] = r` and `RoutePos[tok, slot] = r`, and the down kernel stores a row at `Order[...]`. So its output lies in route order already,
and the copy read row `RoutePos[r]` = `r` to write row `r`. Both buffers have the same shape, one BF16 row of 2,560 columns a route. The down kernel stores real rows only, so a wave leaves the rows of
the others alone. The 64-row tiles and shorter steps lie in the layout's order and keep the copy.

It came with `39d4544332f` (19 December), when the join was moved behind all waves.

## What it can bring (calculated, see `2026-12-29-room-in-prompt-kernels`)

One prompt of 120,000 tokens on one Spark, 38.2 s to the first token: 544 of these copies took 1.56 s of GPU time. While the drive holds the passes up, about 0.21 s of it can show in the time to the
first token; the less a pass waits for the drive, the more of the 1.56 s. The change also takes 1 GB of reads and 1 GB of writes off the memory for each strip that holds all routes.

## The order of launches

This is the part that could go wrong. The copy had neither a wait nor a trigger (`tilelang/pdl.py`): it started only when everything before it had ended, and the next kernel only when the copy's
blocks had ended. It stood behind each strip as a full barrier. Now the kernels meet directly:

| Launch | May start when | Reads and writes only after | Reads | Writes |
|---|---|---|---|---|
| Gate and up | everything before has ended; it is no chained kernel | | tokens, slots, `Order`, `TileExpert`, weights of the layout | `hq`, `h_sf` |
| Down, strip 1 | gate and up's blocks have ended | gate and up has ended | `hq`, `h_sf`, slots; `Order` and `TileExpert` before its wait | strip 1 |
| **Down, strip 2** | **the blocks of strip 1's kernel are past their products** | **strip 1's kernel has ended** | the same | strip 2 |
| **Join, strip 1** | **the blocks of strip 2's kernel are past their products** | **strip 2's kernel has ended** | strip 1, shared rows; `RoutePos` and the layout's weights before its wait | output, first half |
| Join, strip 2 | the join of strip 1 is past its wait | the join of strip 1 has ended | strip 2 | output, second half |
| **After a wave that is not the last** | | | | |
| masks of the next wave (PyTorch) | everything before has ended | | routes | routes of the wave |
| shared experts' gate and up, once a layer | everything before has ended; not chained | | tokens | their own buffers |
| the event that the host waits for before it lets the drive write into slots | | everything before has ended | | |

Bold: what the copy stood between before.

**What the down kernel and the join share:** strips 1 and 2 of `y_strips`, nothing else. Down writes them, the join reads them.

- Join 1 reads strip 1. Strip 2's kernel lets it start only after its own wait, so strip 1's kernel has ended by then.
- Join 2 reads strip 2. It starts after join 1's wait, which is over only when strip 2's kernel has ended.
- What the join reads before its wait, `RoutePos` and the layout's weights, no down kernel writes. `RoutePos` is made before the first wave (`combine_route_pos`), the weights come from the last wave's
  dispatch, which had ended before gate and up started.

**What two down kernels share:** `hq`, `h_sf`, `Order`, `TileExpert` and the slots. Both only read them.

**What a down kernel and the next wave share:** the next dispatch writes `Order` and `TileExpert`, and the next gate and up writes `hq`. In the engine a PyTorch kernel lies between, which starts only when
the down kernel has ended. Without it, as in the test, the dispatch waits before it writes.

**Blocks of empty tiles** return before their wait. That is safe as long as the wave has one route: a kernel lets the next one start only when all its blocks have triggered or ended, and the blocks with
rows wait. Every wave has one, because it holds only experts that the chunk uses. A wave without any row would write nothing, and everything before it has ended when its gate and up starts, so it would
be safe too. The condition stands in the comment of `run_stripped_scatter`, and a test runs the case nearest to it: a last wave of one expert with one route.

## Tests

In `tests/kernels/moe/test_tilelang_moe_column_strips.py`, one Spark's sizes with 64 experts of very different row counts:

- `test_tall_tiles_write_each_wave_in_place`: two and three waves at 2,048, 8,192 and 32,816 rows, and two waves whose last one is a single route. The reference is the old way: one kernel at a time, a buffer of its own for each wave, then a copy.
  Every row of both strips and of the join has the same bits in five runs back to back. Rows that no wave holds keep the pattern they were filled with.
- `test_nothing_uses_what_a_down_kernel_beside_it_writes`: the launches of two waves and the join, recorded. Down follows down and the join follows down directly, and no kernel that may overlap a down
  kernel takes an address that this one writes.
- The plugin `tests.kernels.deepseek_v41_pdl_sources` over the whole file: every chained kernel waits before it names a buffer, but for the ones listed there.

The copy path of 64-row tiles stays covered by `test_multi_wave_run_stripped_scatter_no_overwrite_and_tall_512_agreement`, and `test_tall_tiles_give_the_same_bits_from_slots` compares 96-row tiles in
place with 64-row tiles through the copy.

**Run:** dgx1, 29 December, 05:59 UTC, on `8bc2c100624` (`exp/2026-12-29-room-in-prompt-kernels`, this branch with the timing tools): 63 passed. The plugin saw 123 kernels launched, 112 of them chained, 18 inputs written by the kernel just
before, and no violation. Output: `runs/tests.txt`.

## The copy, timed

One layer of one Spark in two waves with its join, the checkpoint's experts, all experts in memory, no drive. dgx2, 29 December, 05:48 UTC, one run, each time the kernels as they are now against the same with the copy put back (`expert_kernels.py copy` in
`2026-12-29-room-in-prompt-kernels`). Both strips and the output had the same bytes.

| Rows | Now, ms | With the copy, ms | Slower with the copy | Now against itself |
|---:|---:|---:|---|---|
| 2,048 | 30.4 | 31.2 | 2.5% [+2.4, +3.0] | -0.1% [-1.2, +1.2] |
| 8,192 | 43.5 | 47.8 | 9.5% [+8.2, +10.2] | +0.5% [-0.1, +1.2] |
| 32,816 | 116.4 | 134.1 | 13.2% [-14.9, +13.6] | -0.1% [-0.2, -0.0] |

The first range at 32,816 rows starts at -14.9% because at least one of the five blocks of pairs went the other way; a repeat is not done.

At a full chunk the two copies of a wave take 8.9 ms here. In the trace of the 120,000-token prompt they took 5.7 ms a wave (1.56 s for 272 waves). Why they were shorter there was not looked at.

## The memory this frees: a change of its own, not here

The plan's own output buffer is unused on this path: 32,816 x 6 x 2,560 x 2 bytes = 961 MiB. It does not become slots by itself. `prefill_scratch_bytes` adds the plan's whole scratch and the
strips, and `borrow_scratch` lends as many slots as that takes. What a change needs:

1. The strips begin where the plan's output buffer begins, which is the last part of its scratch. The size is then the larger of the plan's scratch and of the plan's scratch without that buffer plus
   the strips: 2,454 instead of 3,415 MiB at 32,816 rows. A layer that runs in one wave uses the plan's buffer and no strips.
2. `_split_prefill_workspace` cuts the same way, only from 2,048 rows on and only where the experts live in slots.
3. A test that no part of the layout, `hq` or `h_sf` lies in the strips.

`borrow_scratch` counts in the gate and up part of a slot, 11.25 MiB. So 219 instead of 304 slots are lent, **85 more keep their experts during a prompt**. (The first estimate in
`2026-12-29-room-in-prompt-kernels` said 55; it divided by the size of a whole slot.) That is about 2.9% of the 2,970 experts a pass reads, about 0.15 s a pass, calculated.

## Boot

Not done; its unit tests, the condition for it, have passed. It is worth most on top of the read-ahead for the next chunk, because then the drive holds the passes up less.

## Cluster shapes

| Shape | Acts |
|---|---|
| One Spark | prompt steps from 2,048 rows on, in every layer that has to read experts |
| Two Sparks | the same, where a layer has to read experts; not booted |
| Three, four and more Sparks | never: all experts are in memory, and no layer runs in waves |
