# The display's reserve in pieces: room for the tables beside a connected screen

Base: `ae5f6e51511` (candidate-91 r15); candidate-91 r16 (`3e4970b73d0`) is merged. One variable: how `worker/display_carveout.py` takes its memory
from the display's reserve. Runs on dgx1 (a screen on HDMI-A-1, 800x600) and dgx2 (no screen), 29 December 2026, 01:36 to 02:03 UTC, image
`spark-ds41f:exp-candidate-91-r12`. An engine started with it on dgx1 the same night, see "In an engine".

## Cause

DGX Spark keeps about 2 GiB at the top of its memory for the display. With `display_carveout_weights` the vocabulary tables lie there and cost no
ordinary memory. With the same image, one Spark had 0.5 GiB less available on dgx1 than on dgx2:

| Node | Screen | Start's log | Weights in ordinary memory |
| --- | --- | --- | --- |
| dgx2 | none | holds 1956.9 MiB in 3 buffers | 8.93 GiB |
| dgx1 | HDMI-A-1, 800x600 | overflowed 1968 MiB cap (`language_model.lm_head.weight`) | 9.44 GiB |

The screen itself needs only 2 MiB. But its block lies inside the reserve, the driver gives out contiguous blocks only, and every table was one block.
Enough was free in total, but not in one piece. A refused table went to ordinary memory, and the log did not say how much that was.

## Change

- A table may consist of several blocks of the reserve behind one address.
- 64 MiB stay free for a screen, the picture it already shows included. The rest of them, at least 32 MiB, is kept in one block, because a larger
  picture needs one too.
- If the reserve has too little room, only the missing end of a table goes to ordinary memory, and a warning in the start's log says how many bytes.
- `close()` waits for the GPU before the memory goes.

## Room for one Spark's tables

`reserve.sh` places the tables in the order of a start, without an engine. The three tables of the profile are 758 MiB (embedding), 758 MiB (head) and
442 MiB (drafter).

| Node and screen | Code | Outside the reserve | Free afterwards, largest block |
| --- | --- | --- | --- |
| dgx1, its real screen | before | drafter's table, 442 MiB | 526 MiB, 256 MiB |
| dgx1, its real screen | after | nothing; drafter's table in 4 pieces | 84 MiB, 64 MiB |
| dgx2, no screen | before and after | nothing | 86 MiB, 64 MiB |
| dgx2, 2 MiB pretended | before | the head; its 506 MiB screening table took the room | |
| dgx2, 2 MiB pretended | after | nothing; head in 2 pieces, drafter's table in 5 | largest 64 MiB |
| dgx2, 32 MiB pretended (3840x2160) | after | nothing | largest 32 MiB |
| dgx2, 64 MiB pretended | after | 10 MiB of the drafter's table | largest 32 MiB |
| dgx2, tables first, then a picture of 32 MiB | before and after | nothing, the picture fits | |

Which table fell out before depends on where the free blocks lie: the engine on dgx1 lost the head, this test on dgx1 the drafter's table.

## In an engine

One Spark on dgx1, its screen connected, build `cf5b716ca9b` (this change, the memory of the start and the order of victims on the proven branch), two starts:

- The log: "holds 1960.0 MiB of streamed weights in 3 buffers (8 pieces)", with the embedding, the head and the drafter's table, and no line about ordinary memory.
- Weights in ordinary memory: 8.93 GiB instead of 9.44, as on a node without a screen.
- 46 of 46 answers at temperature 0 as recorded, no errors.

The record of these starts is `experiments/2026-12-29-second-boot` on `exp/2026-12-29-second-boot`.

## Can a screen write into the tables?

No, by this test. `screen.sh` on dgx1 at 02:02 UTC filled the three tables with a pattern and compared all 512,983,040 words after every step, after
overwriting the GPU's cache. No word changed in 19 comparisons.

| Step, with the tables' memory held | Tables | Screen |
| --- | --- | --- |
| tables taken while a picture is shown | as written | the picture and the console unchanged |
| 200 lines of text; `/dev/fb0` filled three times | unchanged | |
| another terminal and back; dark and on again | unchanged | |
| the screen's one resolution, 800x600, set again | unchanged | the picture unchanged |
| connector off and on in software, twice | unchanged | connected again |
| two more pictures of 3840x2160, 31 MiB each, on the screen | unchanged | the pictures as written |
| a third one | unchanged | refused: "Cannot allocate memory"; the driver takes nothing from us |

Afterwards the connector, resolution and terminal were as before. The same script without the screen's steps on dgx2, 01:54 UTC: no word changed, the
third picture refused as well.

Not tested: a mode above 800x600, which this screen does not offer (the large pictures were shown through that mode), and a cable pulled by hand. The
driver gives our process no offsets, only zeros, so the place of the screen's block is not known, only its size.

No warning in `doctor` for a connected screen: with this change it costs at most its own few MiB.

## Unit tests

`test_display_carveout.py` and `test_direct_loader_cuda.py` at `5e13a3d8015`: 78 passed. The tests pretend a smaller and a split reserve.

```
reserve.sh                      the tables with the code before and after
reserve.sh before AT:MIB        with a pretended screen; reserve.sh after MIB: a picture that comes later
screen.sh                       on a node with a screen and no container
screen.sh no-screen
```

## Cluster shapes

- Acts on: shapes with `display_carveout_weights`. One Spark for the packed head, which one block could not hold beside a screen; two and three Sparks
  have smaller tables in the same reserve and fell back to ordinary memory just as silently. Off for four Sparks and more.
- Measured on: one Spark, two starts of an engine with a screen connected.
- To test: two and three Sparks, one start each, best with a screen on one node.
