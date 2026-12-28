# Memory of one Spark for expert slots

Status: open, nothing promoted.

- Base commit: `3110838d417` (candidate-91, build r10), shape tp1 on a 4 KiB kernel,
  profile `experiments/2026-12-27-candidate-91/tp1-4k.json` with 5,472 expert slots.
- Question: which of the memory that one Spark holds beside the experts can be freed
  without changing any output, and how much faster is the engine with that memory as
  expert slots?
- The one intended variable: the number of expert slots, at the same MemAvailable while
  serving. Every part that frees memory is a commit of its own and is measured in GiB for
  itself before the slots are raised.

An expert slot takes 17 MiB, so 1 GiB is 60 slots. Out of scope: the KV memory
(worked on in `exp/2026-12-28-kv-memory-for-experts`).

## Rule, written before the runs

Keep it if both boots with it beat both without it in one-request decode, nothing else is
slower beyond the spread, and all answers at temperature 0 are identical.

Changed on 2026-12-28, after the first memory measurements and before any timed run: there
is no minimum gain. Every part that frees memory for good counts, however few slots it
gives, as long as nothing else gets slower. Each part is a commit that merges alone. A part
that costs something is not dropped before a variant without the cost has been looked for.

Final runs: two boots with and two without, alternating, on one node: 5,472 slots against
the raised number, with MemAvailable while serving never below the base's lowest. One
request (prose and code), four requests, and prompts of about 30K and 120K tokens. Decode
speed counts from the first token; time to first token is separate. At most 30 minutes a
boot.

## Where the memory is before any change

From the recorded r10 boots on one node (MemTotal 123.2 GiB, 118.4 available with the
engine stopped, 4.5 while serving):

| what | GiB |
|---|---:|
| expert slots (5,472) | 91 |
| other weights | 11.4 |
| KV cache | 2.56 |
| CUDA graphs, 52 captures | 1.5 |
| engine workspace | 0.7 |
| engine process, host memory | 3.4 |
| API server process, host memory | 1.0 |

Parts looked at, in the order they are tried:

1. The unused quarter of the two packed vocabulary tables (630 MiB by arithmetic). Both
   tables are packed from 16 to 12 bits in place after loading, and the freed end stays
   inside the weight arena.
2. Host memory of the engine: a 646 MiB anonymous area that is mostly zero pages and a
   1,155 MiB heap.
3. CUDA graphs: 36 of the 52 captures are for the secondary selectors.
4. Token embedding rows read from the drive (947 MiB after part 1, less a row cache).
5. The exact output head beside its 8-bit screening copy.

## Tools

- `breakdown.py`: memory of a serving node by owner (root, on the node).
- `heap.py PID [MIN_MIB]`: what the heap and the large anonymous areas of a live process
  hold (root, on the node).

## Runs

All on spark-0014, in the image `spark-ds41f:exp-candidate-91-r6`.

Boots for the memory lists, with 5,100 slots so that the lists themselves have memory:

| boot | commit | lowest MemAvailable while serving | captures | capture memory |
|---|---|---:|---:|---:|
| `heap-base` | r10's package | 10.18 GiB | 52 | 1.80 GiB |
| `heap-change` | `c0f577cb541` | 12.85 GiB | 28 | 1.59 GiB |

`base-0` (r10, 5,472 slots, `a20a9c5180e`) was stopped by the memory guard after six timed
requests: `heap.py` held a copy of the heap while the engine served. Its numbers do not
count. The tool now reads in pieces and only runs in boots with fewer slots.

What the engine's host memory holds (found with `heap.py` and `areas.py`):

- The mostly-zero area is the Engram row reader's: two buffers of 192 MiB for rows on
  their way into the row cache, zeroed at the start and nearly never used, beside the row
  caches (2 x 64 MiB), the readers' io_uring buffers (2 x 32 MiB) and the lanes' (4 x 16).
- 882 MiB are compiled GPU programs: 1,249 copies of 782 different ones (430 MiB). Most
  are torch's and cuBLAS's own, loaded whole at an operation's first use.

Reading token rows from a mapping of the checkpoint file (`mapped_table.py`): as fast as
GPU memory once the rows are in the page table and marked as used (5 rows 20 us, 4,096
rows 0.6 ms). A row that is not there costs the GPU 0.3 to 1 ms. `MADV_POPULATE_READ`
alone does not avoid that (4,096 rows: 355 ms after it); loads by the CPU do.
