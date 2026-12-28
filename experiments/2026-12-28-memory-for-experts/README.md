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
(measured on `exp/2026-12-28-lend-kv-memory` and rejected there).

## Rule, written before the runs

Keep it if both boots with it beat both without it in one-request decode, nothing else is
slower beyond the spread, and all answers at temperature 0 are identical.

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

None yet.
