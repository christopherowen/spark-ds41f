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

### Timing short kernels

The first timing run was stopped after two test files and its numbers are not used (`runs/first`). It timed one launch after the 64 MiB write, and the timer reads such a launch in steps of 1 to 2 µs: 5.82, 7.87 or 9.95 µs and nothing between (`tools/timer_steps.py`). That turned a difference of a few nanoseconds into "35% faster".
Since then a cold sample is up to 16 launches, each on its own cold copy of the arguments, and a block compares means without the lowest and the highest sample. Warm launches are queued behind the same write and one untimed launch, because an idle GPU runs short kernels at the host's launch rate, about 6 µs each. The rule is unchanged.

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
| `__launch_bounds__(threads, blocks)` | limits registers so that this many blocks fit on an SM. If a kernel needs fewer, the compiler may use more registers up to the limit | TileLang writes it for every kernel, with `blocks` = 1 unless told otherwise. Three kernels say otherwise: `norm.py` 5, and in `indexer.py` 15 for the candidate scorer and 4 or 5 for the prefill scorer | the main lever: with 1 the compiler may use all 255 registers, also where two or three blocks could run |
| `__maxnreg__(n)` | the same limit as a number; cannot be combined with launch bounds | nowhere | same lever; only needed where a block count is too coarse |
| `setmaxnreg` | moves registers between warps while the kernel runs | every 384-thread expert kernel | needed there; it also rules out `enable_smem_spilling` and `__maxnreg__` |
| `.maxnctapersm` | upper limit on blocks per SM (deprecated) | nowhere; `mhc.py` reaches the same with 24 KiB of unused shared memory in the long-prefill collapse, because fewer blocks read faster there | keep the reserve: the directive is deprecated |
| `.minperctamemory`, `.abi_preserve`, `.noreturn` | stack size; calls | nowhere | nothing to gain: no calls, no stack |
| `__restrict__` | pointers do not overlap, so loads may move past stores | five kernels mark buffers (`T.annotate_restrict_buffers`), and the C++ helpers in `vocab.py`, `indexer.py` and `moe.py` do | see the survey |
| `[[likely]]`, `__builtin_expect`, `__builtin_assume`, `__builtin_assume_aligned` | facts for the optimizer | once: the exception branch in `gemm.py` | as `"frequency"` |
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

## Earlier experiments that a pragma could change

From the kernel records under `experiments/`, the measured dead ends in `TODO.md` and the pushed experiment branches. A recorded result stays as it is; a revisit would be a new experiment. Nothing here was run again.

Shares are of summed kernel time: decode on four Sparks from the candidate-73 trace (one stream), prefill from the records named. There is no per-kernel record for one Spark yet; `2026-12-28-one-spark-step-time` takes one.

### Worth a revisit, by what they could gain

| # | Experiment | What was tried, recorded result | Setting that could change it, and why | Kernel's share |
|---|---|---|---|---|
| 1 | `2026-11-21-decode-indexer-multirow-kpool` | Four query rows in registers: 174 registers, two blocks per SM. Dropped for three rows (158 registers, three blocks) | `min_blocks` 3. The limit for three blocks is 168, six registers less. The compiler was asked for one block, so it had no reason to save them | `indexer_score` 0.25% of decode with one stream; it grows with context and rows |
| 2 | `2026-11-06-mhc-project-finalize` | Stream 0 of `fn` loaded ahead: level at decode and at 6,144 rows, +135 to +155 µs of 12,100 (1.2%) at 16,384, "adds register pressure" | `min_blocks` 2 to keep two blocks, or `mma_throughput` (that session) | 3.8% of decode. In prefill the kernel already runs at 95 to 99% of memory bandwidth, so at most the 1.2% comes back |
| 3 | `2026-12-22-indexer-eight-queries` | Eight rows a block instead of six in the prefill scorer: 14% slower at 16K, 0.8% at 256K | `min_blocks` 3. The scorer asks for four blocks above four rows, which caps it at 128 registers; the record does not say what eight rows needed | 1.6% of prefill, so under 0.5% to win |

### For the `mma_throughput` session

| Experiment | What was tried, recorded result | Kernel's share |
|---|---|---|
| `2026-12-18-tilelang-prefill` | decode expert kernel, unpacking in two steps instead of three: +1.1 to +2.2% and +2.2 to +3.8% | expert kernels 24% of decode |
| same | tiles of 96×384 in the expert kernels: 11.87 against 11.75 ms a layer (+1%) | gate/up about 20% of prefill |
| `TODO.md` | 32-row expert tiles: +1%; the same fused: no gain | expert kernels 24% of decode |
| `2026-11-08-pack12-unconditional-loads-swar` | two or four accumulator chains: 0.91 to 1.00 times. The setting does the same reordering without extra registers in our source | packed BF16 heads, about 2 to 3% of decode |
| `2026-11-06-mhc-project-finalize` | as row 2 above | 3.8% of decode |

### Not worth it

| Experiment | What was tried, recorded result | Why no setting changes it |
|---|---|---|
| `2026-11-21-decode-indexer-multirow-kpool` | six rows in registers: 208 registers, two blocks, +17 to +78% | three blocks would need 40 registers less: that means spills |
| same | queries in shared memory: 128 registers, four blocks, +19 to +63% | more blocks did not help; the shared-memory reads cost more |
| `2026-10-25-kv-zeroing` | five ways to clamp the scorer's extent | the version kept (127 registers, four blocks) already solved it |
| `2026-10-25-softmax-fix` | wider thread layouts, two of which spill | without spills the layout only ties the one we chose |
| `2026-12-07-c80-real-rows-decode` | a register array in local memory | run-time indexing, not a spill; already removed |
| `2026-12-18-tilelang-prefill` | the combine with spills; gate/up with direct weight loads | the combine is fixed; gate/up has no free shared memory and uses `setmaxnreg` |
| `2026-11-15-c59-prefill` | an eight-row path beside others in one kernel: registers rose in all of them | solved since by separate kernels |
| `2026-11-08-vocab-head-128tile-greedy` | 128-row tiles: 195 registers | solved in that experiment (97 to 100 registers) by unrolling fewer drains |
| `2026-11-08-hw-e2m1x2-indexer-gemm-quant` | `#pragma unroll 1` on the epilogue | removed there: the compiler's own choice was 4 to 5% faster |
| `2026-10-25-kernel-audit` | page loop with a run-time bound: 6.5 against 3.2 µs | solved there by a constant trip count, which lets the loop unroll |
| same | the residual streams' `fn` tiles loaded ahead | more loads in flight before the block's own columns; reverted for decode at every size |
| `2026-11-06-ced-local-projection` | 128×128 tiles with 128 threads | needs 384 registers for its accumulators alone |
| `2026-10-26-tp3-budget-memory` | 128-row expert tiles | too large for shared memory as well |
| `2026-12-22-mhc-prefill-read-ahead` | reading 48 rows ahead into L2: 6 to 36 µs slower a launch | extra memory traffic, no spills |
| `2026-12-22-prefill-gate-up-pipeline`, `2026-12-22-gate-up-gather` | other loading orders | memory order and the copy engine |
| `TODO.md`, residual streams with less shared memory | 17.7 and 18.9 against 15.5 µs | extra barriers |
| `2026-12-22-prefill-weight-reuse`, `2026-12-22-head-screen-4bit`, `2026-12-24-six-bit-head-screen`, `2026-12-22-prefill-paired-expert-read`, `2026-12-22-unpacked-router-gate`, branch `exp/2026-12-17-prefill-moe-banded-w2` | dropped for bytes read, other bytes written, or communication | not a compiler matter |
