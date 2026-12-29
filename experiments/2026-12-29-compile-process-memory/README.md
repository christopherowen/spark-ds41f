# How much memory a compile process needs

**Question.** A first start compiles its kernels in up to 9 processes, one for each core they may use. On one Spark the memory allowed only 4 to 6,
because the rule keeps 8 GiB and counts 1.5 GiB for each process. How much does a process take, and how much shorter is a start with 9?

**What a process takes: 0.7 GiB most of the time, up to 0.96 GiB.** From the recordings of `2026-12-29-memory-on-one-cpu` (dgx4, one Spark, empty kernel
cache, ten readings a second) while the 378 kernels of the model compile. "Free" is `MemAvailable` and what waits on the CPUs' lists:

| Start | Processes | Free before, MiB | Free, median | Free, lowest | A process, median | at the lowest | Lowest `MemAvailable` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `old-1` | 4 | 18,138 | 15,228 | 14,193 | 728 | 986 | 12,671 |
| `new-1` | 6 | 18,197 | 13,731 | 12,700 | 744 | 916 | 10,781 |
| `new-2` | 6 | 18,172 | 13,723 | 12,780 | 742 | 899 | 10,514 |

The lists hold up to 2.8 to 3.3 GiB while the processes run, because each one that ends leaves its memory on its CPU's list.

**The change.** `_PROCESS_COMPILE_MEM_PER_WORKER_GIB` in `tilelang/prepare.py` from 1.5 to 1.0. The 8 GiB that stay free do not change, and neither
does the limit of one process for each core. The rule for threads (`_COMPILE_MEM_PER_WORKER_GIB`, 3 GiB) is another one and stays.

Base: `exp/2026-12-29-memory-on-one-cpu` with candidate-91 r15 merged in. That branch gives the memory on the CPUs' lists back before the
processes are counted; this one builds on it.

**Expected (calculated, not measured):** 9 processes where 5 to 6 ran, 6 to 7 GiB available at the lowest point of the compiling (17.7 GiB less 9 times 0.9,
less 2.8 to 3.3 on the lists; the guard stops a start below 3), and about a minute less of 345 s for a first start. A start with a filled kernel cache compiles nothing and does not change.

## Results

To run: a start on one Spark with an empty kernel cache.

| Start | Processes | First log line to ready, s | Lowest available while compiling, GiB |
|---|---|---:|---:|
| `old-1` of `memory-on-one-cpu` | 4, then 5 and 4 | 408 | 12.4 |
| `new-1` of `memory-on-one-cpu`, the base here | 6, then 5 | 345 | 10.5 |
| `new-2` of `memory-on-one-cpu`, the base here | 6, then 5 | 346 | 10.3 |

## Cluster shapes

- **Acts on:** the first start of a build on every shape, where memory and not the number of cores sets the number of processes: one and two Sparks.
  Three and four have memory for a process on every core with the old rule too (22 and 39 GiB available after the weights are loaded, by the numbers in
  `test_process_compile_workers_ignore_max_jobs`).
- **Measured on:** nothing yet.
- **To test on two:** a start with an empty kernel cache, the number of processes from the line "TileLang process compile" and the lowest
  `MemAvailable` (`experiments/2026-12-29-memory-on-one-cpu/start_memory.sh`).
