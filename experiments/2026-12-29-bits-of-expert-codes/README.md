# How many bits do the experts' codes really need?

**Status: measured, nothing built into the engine here.** `exp/2026-12-29-packed-experts` builds on it. Branch: `exp/2026-12-29-bits-of-expert-codes`. Weights: 80 routed experts of the 1214 checkpoint (1.4 GB).

On one Spark a decode step waits for about 56 experts from the drive, 17.7 MB and about 1.1 ms each. Fewer bytes for each expert would shorten that. The codes are 4 bits a weight: a sign and
one of eight sizes (0, 0.5, 1, 1.5, 2, 3, 4, 6). Each block of 32 weights has a scale. The scales are under 1% of what the engine reads, so only the codes matter.

## How much a perfect code could save

`expert_bits.py`, `dependence.py`; `results/contexts.txt`, `results/dependence.txt`:

| What the code may know | Bits a weight | Smaller by |
|---|---:|---:|
| nothing but how common each code is | 3.895 | 2.6% |
| the block's scale | 3.793 | 5.2% |
| the size a weight should have by its row and column | 3.790 | 5.2% |
| the same and the weight to the left | 3.779 | 5.5% |
| each block of 32 names one of 8 tables, names counted | 3.732 | **6.7%** |
| the same with 8 classes of size | 3.710 | **7.3%** |

- Position in the block and the weight above add nothing. The signs are random. All 41 experts of one layer together show no more than 0.03 bits of dependence between the weights of a row.
- **The sign of zeros takes 2.9% of the size.** Written as 0, a -0 changes no product and no sum except the sign of a zero. The forms below marked "-0 as 0" use that. The experts'
  kernels gave the same bits for 8 experts of every layer (`exp/2026-12-29-packed-experts`).
- Packed whole numbers save 0.4%, a 3-bit code with exceptions is 11.6% larger.

## Forms that unpack block by block

Tables belong to the expert. Everything is counted: tables, names, start positions. `block_forms.py`, `range_forms.py`; `results/block-forms.txt`, `results/range-forms.txt` (16 experts):

| Form | Every code exact | -0 as 0 |
|---|---:|---:|
| ideal code with 4 tables for blocks of 32 | 6.7% | 9.6% |
| prefix code for pairs of weights, 4 tables, a start position every 256 weights | 4.6% | 7.5% |
| the same really packed, with positions of 16 bits and codes of at most 12 | - | **6.9%** |
| arithmetic code (rANS), really packed, chunks of 512 weights | 4.4% | 7.3% |
| chunks of 1,024 | 5.4% | **8.3%** |
| chunks of 2,048 | 5.9% | 8.8% |
| chunks of 4,096 | 6.1% | 9.0% |
| fixed places, 11 weights in 43 bits | - | 2.3% |

## What unpacking costs

**On the GPU** (`dgx1`, 07:11 to 07:27 UTC, GPU otherwise idle; `unpack.py`, `unpack_range.py`; `results/unpack-gpu-*.txt`). Every result was compared with the codes.

| Form | One expert from GPU memory | A piece of 1 MiB |
|---|---:|---:|
| prefix code, 6.9% | 0.25 to 0.27 ms | about 0.03 ms |
| arithmetic code, chunks of 1,024, 8.3% | 0.34 to 0.36 ms | 0.16 ms |
| chunks of 2,048, 8.8% | 0.58 ms | 0.22 ms |
| chunks of 4,096, 9.0% | 1.10 ms | 0.34 ms |
| plain copy of the 4-bit codes, from pinned memory | 0.31 ms | 0.02 ms |

**Beside other kernels** (`beside.py`, `results/beside.txt`; pieces arrive as the drive delivers them, one expert every 1.1 ms):

- With an idle GPU the expert is there 0.054 ms after its last piece, copied or unpacked by the prefix code.
- Beside a queue of 600 kernels the unpacking gets almost no turn until that queue is empty: the expert came 15 to 20 ms late. A stream with priority changes nothing. In a step the queue
  is only the layer's own kernels, so what matters is how much of the 38 ms in which the GPU idles in a step is left for it.
- Beside that queue even today's plain copies in pieces of 1 MiB come 1.5 ms after the last piece, and 0.3 ms in pieces of 4 MiB. That is not what happens in a layer (`copy_waits.py`, dgx1,
  07:37, 32 and 8 hardware queues, `results/copy-waits-*.txt`): with one kernel of up to 0.93 ms an arriving expert is ready about 0.02 ms after its last piece, with kernels of 1.8 to 3.7 ms
  0.16 ms after the kernel's end, two experts 0.32 ms. A running kernel does not block copies. They fall from about 55 to about 10 GB/s beside kernels that saturate memory.

**On CPU cores** (`unpack_cpu.c`, `dgx2`, `results/unpack-cpu.txt`): a large core unpacks 3.0 billion codes a second, a small one 1.8, six together 12.1. All 20 would need about 41 ms for 1 GB by
calculation. The drive delivers 32 billion codes a second, so 13 or more cores would have to work to keep pace.

**Packed in memory as well:** does not pay. Each use of an expert would cost 0.25 ms, and a step uses more than 300.

## Commands

    python3 take_experts.py SNAPSHOT LAYER:EXPERT... | tar x -C real        # on a node with the checkpoint
    python3 expert_bits.py real contexts.json 6;  python3 block_forms.py real forms.json 6;  python3 range_forms.py real range.json 6
    python3 unpack.py real 20:2 33:142;  python3 unpack_range.py real 20:2;  python3 beside.py real 20:2;  python3 copy_waits.py     # in the image, on an idle GPU

## Cluster shapes

Measured for one Spark, where most of a step's waiting is for the drive. Two Sparks read experts too; three and four hold them all, so there it can only shorten the start.
