# Packed experts: fewer bytes from the drive

One Spark reads about 1 GB of experts per decode step. This experiment stores the 4-bit codes of
the experts in fewer bytes, reads those, and lets the GPU unpack them on their way into a slot.

- Base: `exp/2026-12-29-round-seven` (03b3418d993). Node dgx2 unless named otherwise.
- The one variable: a packed file (`layer_NNN.bin.packed`) stands beside the prepared one and is
  used when it was made from it. The prepared file and the checkpoint stay as they are.
- State: prototype. No engine has run with it, and only layer 20 has been packed on a node.

## The form

`_packed.h` describes it. Every 16 bytes (32 weights with one scale) take the shortest of four
prefix codes, at most 12 bits for a byte. The code 8 (-0) becomes 0 (+0). A piece of 1 MiB that
gets less than 4 KiB smaller stays as it is.

| Form, real experts | Smaller by |
|---|---|
| tiles only, one zero | 7.85% |
| tiles only, every sign kept | 5.00% |
| whole file of layer 20, one zero | 7.66% |

These include rounding every piece up to 4 KiB. One set of tables for all layers did as well as
one per layer or per expert. For the drive that means about 260 GB beside the 282 GB (44 files) of
prepared files, calculated from layer 20. The time to pack all layers has not been measured.

A CRC-32 of each expert is in the file, and packing unpacks and compares every expert. Reading
does not check the CRC. A damaged piece gives wrong weights, as it does in a prepared file; the
unpackers stay within its plain size (that limit is newer than all runs below and not yet tested).

## -0 as +0

`test_zeros_without_a_sign.py` ran 8 real experts of each of the 40 layers and of the 2 drafter
layers through the experts' own kernels, with 19 row counts from 1 to 2,048 (4700ae2da0c,
07:49 UTC). All 42 cases passed: the bits of the float32 outputs are the same with the plain
codes, without -0, and from a packed file that the GPU unpacked.

## A visit to one layer

`arrive.py` lets a layer's kernels run while missing experts arrive through the real reader.
Milliseconds per visit, layer 20. The outputs were equal in every visit.

### Against an equally fresh plain file (07:54, `MOST=4 ROWS=4`, 40 turns)

"Prepared" is the file of 19 December, "fresh" a copy of it written minutes before, "packed" and
"again" are two packed files, also minutes old. `results/arrive-4-rows.txt` has the means.

| Missing | Prepared | Fresh | Packed | Again |
|---|---|---|---|---|
| 0 | 1.773 | 1.719 | 1.717 | 1.718 |
| 1 | 2.337 | 2.338 | 2.644 | 2.618 |
| 2 | 3.528 | 3.048 | 3.318 | 3.208 |
| 3 | 4.902 | 4.427 | 4.149 | 4.132 |
| 5 | 7.915 | 7.236 | 6.776 | 6.777 |
| 8 | 12.464 | 11.631 | 10.994 | 10.917 |
| 12 | 18.299 | 17.106 | 16.059 | 16.020 |

Against the fresh file packing saves about 6% from 3 missing experts on. It costs 0.3 ms with one
and 0.2 to 0.3 ms with two.

A step misses about 56 experts over 40 layers, 1.4 a layer on average, so the loss with one and two
may outweigh the gain. That depends on how the misses are spread over the layers, which is still to
be counted. An earlier replay that gave +4 to +4.7% did not know this loss.

### Earlier runs, against the prepared file (07:51 to 07:54)

They overstate packing: about half of their gain is that the packed file was new. Plain → packed:

| Missing | one piece a launch, first grid, 6 rows | 4 a launch, 6 rows | 8 a launch, 6 rows | 4 a launch, 3 rows |
|---|---|---|---|---|
| 1 | 2.76 → 3.49 | 2.67 → 2.98 | 2.75 → 2.92 | 2.01 → 2.21 |
| 2 | 3.42 → 4.30 | 3.29 → 3.61 | 3.49 → 3.87 | 3.50 → 2.91 |
| 3 | 5.00 → 5.47 | 4.80 → 4.46 | 4.94 → 4.28 | 4.83 → 4.11 |
| 5 | 8.15 → 7.53 | 7.81 → 6.77 | 7.72 → 6.72 | 7.77 → 6.74 |
| 8 | 12.24 → 10.77 | 12.11 → 10.56 | 12.22 → 10.65 | 12.45 → 10.90 |
| 12 | 18.21 → 15.93 | 18.02 → 15.64 | 18.08 → 15.81 | 18.06 → 15.76 |

The first grid had 48 blocks a piece. The present one (16 blocks of 256 threads) with one piece a
launch was slower than plain: 2.70 → 3.79 with 1 missing, 18.05 → 18.72 with 12.

## New files read faster

`drive_age.py`, direct reads of whole experts in pieces of 1 MiB (07:57), GB/s:

| File | Written | 17 at a time | 34 | 102 |
|---|---|---|---|---|
| prepared, layer 20 | 19 Dec | 8.21 | 9.21 | 11.13 |
| prepared, layer 5 | 19 Dec | 8.11 | 9.24 | 11.08 |
| prepared, layer 30 | 19 Dec | 8.04 | 9.19 | 11.13 |
| prepared, layer 39 | 28 Dec | 8.06 | 9.15 | 11.20 |
| copy of layer 20 | minutes before | 8.98 | 10.02 | 12.06 |
| packed layer 20 | minutes before | 8.94 | 9.89 | 11.93 |
| copy of the packed one | minutes before | 8.61 | 10.04 | 11.98 |

The cause is open and gets an experiment of its own.

## Do copies wait behind kernels?

`copy_waits.py` on dgx1 (07:37), with 32 and with 8 hardware queues
(`results/copy-waits-*-queues.txt`). A copy of 1 MiB takes 0.019 ms alone and 1.5 ms (32 queues) or
2.05 ms (8 queues) beside a long train of 0.5 ms kernels that saturate memory. A running kernel
does not block it: the copies fall from about 55 to about 10 GB/s. In the pattern of a layer, one
kernel and one or two arriving experts, an expert is ready about 0.02 ms after its last piece with
a kernel of up to 0.93 ms. With kernels of 1.8 to 3.7 ms it is ready 0.16 ms (one expert) or
0.32 ms (two) after the kernel's end.

## Choice per visit

By calculation, reading everything packed costs 1 to 3% with one request on prose and code. Plain
files with one or two missing and packed ones from three on gain 1.2 to 5.6%, depending on the load.
The code for that choice is written and has never been compiled or run. `HANDOFF.md` has the table,
the commands and the order of the next steps.

## Open

- How long unpacking waits in a real step. That needs an engine with every layer packed.
- Unpacking before the layer's own kernels, and CPU cores as helpers when the GPU is busy.
- A faster kernel: `unpack_forms.py` compares forms on one expert (`one_packed.py` takes it out of
  a packed file). Not run yet.
- The kernel is compiled when the engine starts, not ahead.
