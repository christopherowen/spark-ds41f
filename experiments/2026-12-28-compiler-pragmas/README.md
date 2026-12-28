# Which compiler pragmas our kernels should use

- Base commit: `3110838d417` (candidate-91 r10). Image for compiling and timing: `spark-ds41f:exp-candidate-91-r7` with r10's `spark_ds41` package mounted.
- Compiler: nvcc and ptxas 13.5.79, PTX ISA 9.5, target `sm_121a`, TileLang 0.1.16.
- Question: which pragmas does the CUDA compiler offer, and where should our kernels use one and do not, or use one badly?
- One variable per timing: one compiler setting on one kernel. The arithmetic, tile sizes and schedules stay as they are.
- `mma_throughput` is timed in its own experiment (`2026-12-28-mma-throughput`). It is listed here and not timed here.

## Rule, written before any timing

A setting stays only if, for that kernel at the shapes we serve,

1. every byte the kernel writes is the same as without it,
2. it is at least 1% faster in alternating pairs, on a cold and on a warm L2 cache, and
3. the whole spread is above zero: the slowest of the ten blocks of eight pairs is still faster.

At a shape we serve where a setting is slower with the whole spread below zero, it is dropped for that kernel, whatever it gains elsewhere.
A winner is written into the kernel source, without a switch. At most ten kernels are timed in this stage.

## Every pragma

Sources: PTX ISA 9.5, sections 11.5 and 12; CUDA Programming Guide 13.5, sections 5.4 and 5.5; the nvcc 13.5 manual, section 4.2; TileLang's code generation at `640fdcae3cd9`.

### PTX `.pragma` strings

These five are all that the PTX manual documents.

| Pragma | What it does | Where we use it | Where it could help | Verdict |
|---|---|---|---|---|
| `"nounroll"` | ptxas does not unroll the loop (or any loop of the function or module) | nowhere | kernels in which ptxas unrolls a loop and thereby takes registers a further block per SM needs | see the survey |
| `"used_bytes_mask"` | says which bytes of the next load are used, so ptxas may load less | nowhere | loads that read more than they use | does not apply: our loads use every byte. The mask affects a single load instruction and saves no memory traffic below a cache sector |
| `"enable_smem_spilling"` | registers that do not fit are kept in shared memory first, then in local memory | nowhere | kernels that spill | does not apply today, see "Shared-memory spilling" |
| `"frequency n"` | tells ptxas how often a basic block runs | nowhere | rare branches inside hot loops: stop checks, exception rows, empty tiles | see the survey; `[[likely]]`/`__builtin_expect` is the C++ form |
| `"mma_throughput"` | loop optimizations for matrix-multiply instructions | nowhere | 48 kernel families with matrix-multiply instructions | timed in `2026-12-28-mma-throughput` |

### CUDA C++ pragmas

| Pragma | What it does | Where we use it | Where it could help | Verdict |
|---|---|---|---|---|
| `#pragma unroll` | unrolls the next loop fully if its trip count is a constant | about 160 in our embedded C++, and one for every `T.unroll` of TileLang (about 700 calls) | loops left plain that should be unrolled, and unrolled loops that cost registers | see the survey |
| `#pragma unroll N` | unrolls by N; 0 or 1 forbids unrolling | once (`vocab.py`, the drafter's 12-bit dot product, 4) | hot loops with a trip count not known to the compiler | see the survey |
| `#pragma nv_mma_throughput` | the C++ form of `"mma_throughput"`, placed before the kernel | nowhere | as above | timed in `2026-12-28-mma-throughput` |
| `#pragma nv_abi` | how many registers a separately compiled or indirectly called function keeps | nowhere | nothing: our kernels are one translation unit and call nothing indirectly | does not apply |
| `#pragma nv_diag_*`, `nv_diagnostic` | which front-end messages are shown | nowhere | nothing: no effect on the code | does not apply |

### What TileLang can emit

| TileLang | Emits | Where we use it |
|---|---|---|
| `T.unroll(n)` | `#pragma unroll` | about 700 loops |
| `T.unroll(n, annotations={"pragma_unroll_factor": k})` | `#pragma unroll k` | nowhere |
| `T.serial(n)` | a plain loop; nvcc and ptxas decide | 334 loops |
| anything else | no other pragma. A PTX pragma needs an `asm volatile(".pragma ...")` statement in the kernel or a change to TileLang | |

### Neighbours: settings that change the code but are not pragmas

| Setting | What it does | Where we use it | Verdict |
|---|---|---|---|
| `__launch_bounds__(threads, blocks)` | limits registers so that this many blocks fit on an SM. If a kernel needs fewer, the compiler may use more registers up to the limit | TileLang writes it for every kernel, with `blocks` = 1 unless told otherwise. Three kernels say otherwise (`norm.py` 5, `indexer.py` 15 and `min_blocks`) | the main lever: with 1 the compiler may use all 255 registers, also where two or three blocks could run |
| `__maxnreg__(n)` | the same limit as a number; cannot be combined with launch bounds | nowhere | same lever; only needed where a block count is too coarse |
| `setmaxnreg` | moves registers between warps while the kernel runs | every 384-thread expert kernel | needed there; it also rules out `enable_smem_spilling` and `__maxnreg__` |
| `.maxnctapersm`, `.minperctamemory`, `.abi_preserve`, `.noreturn` | deprecated upper limit; stack size; calls | nowhere | nothing to gain: no calls, no stack |
| `__restrict__` | pointers do not overlap, so loads may move past stores | TileLang marks every buffer; the helpers in `vocab.py`, `indexer.py` and `moe.py` do too | see the survey |
| `[[likely]]`, `__builtin_expect`, `__builtin_assume`, `__builtin_assume_aligned` | facts for the optimizer | not in kernels | as `"frequency"` |
| `ptxas --opt-level` | default 3 | default | highest already |
| `--fmad=false`, `--use_fast_math` | change rounding or special values | default | ruled out: results change |
| `--extra-device-vectorization`, `--restrict`, `--allow-expensive-optimizations` | more passes in the front end or in ptxas (the last one is on from level 2) | default | whole-build options: TileLang passes one set of flags to all kernels |
| `--def-load-cache`, `--force-load-cache` and the store forms | default cache behaviour of loads and stores | default | our kernels name the cache behaviour on each load that matters |

## Shared-memory spilling

`"enable_smem_spilling"` helps only a kernel that spills. It has three conditions in PTX ISA 9.5 (12.3): no dynamically allocated shared memory, no `setmaxnreg`, and whole-program compilation.

- TileLang declares every kernel's shared memory as dynamic (`extern __shared__ uchar buf_dyn_shmem[]`), so its kernels are ruled out as they are generated today.
- The 384-thread expert kernels also use `setmaxnreg`.
- We have no hand-written kernels outside TileLang. The three fixed `__shared__` arrays in `moe.py` are inside TileLang kernels that also have dynamic shared memory.
- None of the 48 matrix-multiply families spills.

Whether the compiler refuses, warns or ignores it is checked by the survey.

**Would it change our design?** No. Four earlier results decide it:

| Record | What spilled | With spilling to shared memory, as TileLang is | If TileLang had fixed-size shared memory |
|---|---|---|---|
| `2026-10-25-softmax-fix` | 512×4 threads with two blocks per SM (337 µs against 258), 1024×4 in BF16 (209–210 against 199–202) | not possible | softer spills at best. The same layout without any spills only ties the one we chose |
| `2026-12-07-c80-real-rows-decode` | a register array indexed at run time (`B_reg[3][2][16]`), up to 37 MB a layer | not possible | no change: that is a stack array, not a register spill. The fix removed the indexing, 156 to 144 registers |
| `2026-12-18-tilelang-prefill` | the expert combine (14.24 ms a layer, 13.40 without spills); gate/up with direct weight loads (16.50 against 11.44) | not possible, and gate/up uses `setmaxnreg` | no room: these kernels already hold 89.9 and 90.4 of 99 KiB. The combine no longer spills |
| `2026-11-21-decode-indexer-multirow-kpool` | nothing; it kept queries in shared memory to save registers: four blocks per SM instead of two | the idea by hand | it was 19% to 63% slower than three rows in registers. Reading values back from shared memory cost more than the extra blocks gave |

Our large kernels are limited by shared memory and by memory bandwidth, not by registers. They fill shared memory with tiles, so there is nothing left to spill into.
