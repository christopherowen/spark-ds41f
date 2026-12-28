# Which compiler pragmas our kernels should use

- Base commit: `3110838d417` (candidate-91 r10). Image for compiling and timing: `spark-ds41f:exp-candidate-91-r7` with r10's `spark_ds41` package mounted.
- Compiler: nvcc and ptxas 13.5.79, PTX ISA 9.5, target `sm_121a`, TileLang 0.1.16.
- Question: which pragmas does the CUDA compiler offer, and where should our kernels use one and do not, or use one badly?
- One variable per timing: one compiler setting on one kernel. The arithmetic, tile sizes and schedules stay as they are.
- `mma_throughput` is timed in its own experiment (`2026-12-28-mma-throughput`). It is listed here and not timed here.

## Result

Nothing is switched on: no setting passes the rule below, and the kernel sources are those of the base commit.

- **Best candidate, dropped by the rule:** the long-context index scorer with four query rows a block (`indexer_score_blockmax`), launch bounds for four blocks instead of five. With 48 or more rows from 128K tokens, and with 24 rows at 256K, it is 4 to 12% faster (up to 95 µs a launch of 1,614). At shorter contexts it is mostly level. At 24 rows and 4K tokens it was 0.5% slower with the whole spread below zero in one run of four, and level in the others.
- **A trap:** marking inputs with `__restrict__` made the drafter's context front 5 to 23% faster at 1 to 192 rows, but it is not allowed there. The compiler then reads the inputs as constant memory, while the kernel before may still be writing them. See "`__restrict__` and early launches".
- **Shared-memory spilling** cannot be used: the compiler refuses it for TileLang's kernels, and no kernel spills.
- Most of our GPU time is in kernels that are limited by shared memory or memory bandwidth. Pragmas and launch bounds change registers and instruction order, so they do not reach it.

## Rule, written before any timing

A setting stays only if, for that kernel at the shapes we serve,

1. every byte the kernel writes is the same as without it,
2. it is at least 1% faster in alternating pairs, on a cold and on a warm L2 cache, and
3. the whole spread is above zero: the slowest of the ten blocks of eight pairs is still faster.

At a shape we serve where a setting is slower with the whole spread below zero, it is dropped for that kernel, whatever it gains elsewhere.
A winner is written into the kernel source, without a switch. At most ten kernels are timed in this stage.

### Timing short kernels

The first timing run was stopped after two test files and its numbers are not used (`runs/first`). It timed one launch after the 64 MiB write, and the timer reads such a launch in steps of 1 to 2 µs: 5.82, 7.87 or 9.95 µs and nothing between (`tools/timer_steps.py`). That turned a difference of a few nanoseconds into "35% faster".
Since then a cold sample is up to 16 launches, each on its own cold copy of the arguments, and a block compares means without the lowest and the highest sample. Warm launches are queued behind the same write and one untimed launch, because an idle GPU runs short kernels at the host's launch rate, about 6 µs each. The rule is unchanged. One more pass over the first tests, with warm launches on an idle GPU, was overwritten by the final one; no result used here comes from it.

## Every pragma

Sources: PTX ISA 9.5, sections 11.5 and 12; CUDA Programming Guide 13.5, sections 5.4 and 5.5; the nvcc 13.5 manual, section 4.2; TileLang's code generation at `640fdcae3cd9`.

### PTX `.pragma` strings

These five are all that the PTX manual documents.

| Pragma | What it does | Where we use it | Where it could help | Verdict |
|---|---|---|---|---|
| `"nounroll"` | ptxas does not unroll the loop (or any loop of the function or module) | nowhere | kernels in which ptxas unrolls a loop and thereby takes registers a further block per SM needs | dropped. It changes 22 of 241 families and frees no block in any large one. Timed on the expert combine, where it removes most instructions (8,544 to 6,104): 0.8 to 1.7% slower |
| `"used_bytes_mask"` | says which bytes of the next load are used, so ptxas may load less | nowhere | loads that read more than they use | does not apply: our loads use every byte. The mask affects a single load instruction and saves no memory traffic below a cache sector |
| `"enable_smem_spilling"` | registers that do not fit are kept in shared memory first, then in local memory | nowhere | kernels that spill | cannot be used, see "Shared-memory spilling" |
| `"frequency n"` | tells ptxas how often a basic block runs | nowhere | rare branches inside hot loops: stop checks, exception rows, empty tiles | not timed: those branches sit outside the inner loops of the kernels with a share. `[[likely]]`/`__builtin_expect` is the C++ form |
| `"mma_throughput"` | loop optimizations for matrix-multiply instructions | nowhere | 46 kernel families with matrix-multiply instructions; it changes the machine code of 69 | timed in `2026-12-28-mma-throughput` |

### CUDA C++ pragmas

| Pragma | What it does | Where we use it | Where it could help | Verdict |
|---|---|---|---|---|
| `#pragma unroll` | unrolls the next loop fully if its trip count is a constant | about 160 in our embedded C++, and one for every `T.unroll` of TileLang (about 700 calls) | loops left plain that should be unrolled, and unrolled loops that cost registers | keep as it is. The compiler already unrolls short loops without being told, see the next row |
| `#pragma unroll N` | unrolls by N; 0 or 1 forbids unrolling | once (`vocab.py`, the drafter's 12-bit dot product, 4) | hot loops with a trip count not known to the compiler | no use found. `#pragma unroll 1` on every loop without a pragma changes 132 families; on the router it is 31 to 77% slower. So the loops left plain are not a gap |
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
| `__launch_bounds__(threads, blocks)` | limits registers so that this many blocks fit on an SM. If a kernel needs fewer, the compiler may use more registers up to the limit | TileLang writes it for every kernel, with `blocks` = 1 unless told otherwise. Three kernels say otherwise: `norm.py` 5, and in `indexer.py` 15 for the candidate scorer and 4 or 5 for the prefill scorer | the main lever, and the one that was timed most. The three limits we set stay, see "Timings" |
| `__maxnreg__(n)` | the same limit as a number; cannot be combined with launch bounds | nowhere | same lever; only needed where a block count is too coarse |
| `setmaxnreg` | moves registers between warps while the kernel runs | every 384-thread expert kernel | needed there; it also rules out `enable_smem_spilling` and `__maxnreg__` |
| `.maxnctapersm` | upper limit on blocks per SM (deprecated) | nowhere; `mhc.py` reaches the same with 24 KiB of unused shared memory in the long-prefill collapse, because fewer blocks read faster there | keep the reserve: the directive is deprecated |
| `.minperctamemory`, `.abi_preserve`, `.noreturn` | stack size; calls | nowhere | nothing to gain: no calls, no stack |
| `__restrict__` | pointers do not overlap, so loads may move past stores; reads through a `const` one count as constant memory | TileLang writes it on every pointer of 95 families. The other 146 wait for an earlier launch and get none. `T.annotate_restrict_buffers` removes it, despite its name; four kernels use that. C++ helpers in `vocab.py`, `indexer.py` and `moe.py` have it on their parameters | must not be added to kernels that wait, see "`__restrict__` and early launches" |
| `[[likely]]`, `__builtin_expect`, `__builtin_assume`, `__builtin_assume_aligned` | facts for the optimizer | once: the exception branch in `gemm.py` | as `"frequency"` |
| `ptxas --opt-level` | default 3 | default | highest already |
| `--fmad=false`, `--use_fast_math` | change rounding or special values | default | ruled out: results change |
| `--extra-device-vectorization`, `--restrict`, `--allow-expensive-optimizations` | more passes in the front end or in ptxas (the last one is on from level 2) | default | whole-build options: TileLang passes one set of flags to all kernels |
| `--def-load-cache`, `--force-load-cache` and the store forms | default cache behaviour of loads and stores | default | our kernels name the cache behaviour on each load that matters |

## Survey

`runs/survey.tsv`: every kernel family still in the package from a node's serving cache (241 families, 242 kernels), compiled under each setting. Columns after `local_bytes` are registers/blocks per SM/instructions. One variant of each family.

- Blocks per SM are limited by shared memory in 31 kernels, and these are the large ones. Expert gate/up, the combine, the 8-bit multiply, residual streams and sparse attention use 57 to 91 KB, so a single block fits. Launch bounds cannot change that.
- 211 are limited by registers or threads. 45 change their code when asked for four blocks, 99 when asked for eight.
- With one decode stream most kernels launch 48 blocks or fewer, one for each SM, so more blocks per SM do nothing there.

| Share of kernel time | Kernels | Limit | Setting left to try |
|---|---|---|---|
| Decode, four Sparks: 24% | expert multiply | shared memory (59 KB), memory bandwidth | `mma_throughput` |
| 17% | L2 prefetch | memory bandwidth | none |
| 14% | 8-bit multiply | shared memory (69 KB), memory bandwidth | `mma_throughput` |
| 11% | allreduce, allgather | network | none |
| 3.8% | residual streams | shared memory | `mma_throughput` |
| 1.6% | attention front | nothing we can set | `__restrict__`: level where timed |
| 0.8% | router | registers | bounds and unrolling: slower |
| 0.25% | index scorer; more with context and requests | registers | launch bounds, timed |
| Prefill, four Sparks: about 25% | expert combine | shared memory (91 KB) | `nounroll`: slower |
| about 20% | expert gate/up | shared memory (79 KB) | `mma_throughput` |
| 1.6% | index scorer | registers | launch bounds, timed |
| One Spark, decode: 31 of 69.5 ms | experts, at 84% of the memory limit | memory bandwidth | `mma_throughput` |
| 24 ms | attention | multiplies at 93 to 97% of the memory limit | none |

## Timings

Kernel tests and drivers on spark-0014, which did nothing else. Numbers are the change in speed with the setting, positive is faster; the range is over the shapes and runs named, each the median of ten blocks. All 848 comparisons of outputs were byte-identical.
The combine numbers its work through counters, so the parts of its output that the plain build does not repeat either are left out of the comparison.

| Kernel | Setting | Shapes | Cold L2 | Warm L2 | Verdict |
|---|---|---|---|---|---|
| `indexer_score_blockmax`, four rows a block | 4 blocks instead of 5 | 12 to 96 rows, 4K to 256K tokens, four runs | -0.5 to +10.4% | -0.5 to +11.6% | dropped: once 0.5% slower at 24 rows and 4K |
| same | no limit | 12 and 24 rows | +1.6 to +6.6% at 12 rows, -17% at 24 rows from 128K | +3 to +5%, -24% | dropped |
| same, six rows a block | no limit instead of 4 | 256 rows | +1.5% at 4K, -8 to -17% from 32K | the same | dropped |
| `drafter_mxfp4_lm_pp256` | 2 blocks | 130 and 160 rows, the most we serve (32 requests, 5 drafts) | -3.4 to +7.2% | -1.8 to +1.7% | dropped: slower at 160 rows in one run of two |
| same | 2 blocks | 240 to 480 rows, not served | +10 to +17% | +13 to +17% | worth having if we ever draft for more than 32 requests |
| three-layer context front (`context_kv_front_3layer`) | `__restrict__` on the inputs | 1 to 192 rows | +5 to +23% | +8 to +19% | not allowed, see below |
| same | same | 512; 4,608 and 18,432 rows | +2 to +3%; level | +26 to +29%; level | same |
| `context_kv_front`, one layer | same | 1 to 256 rows | +3.5 to +20% | level at 1 row, +8 to +19% | same |
| `attention_front`, both forms | same | 1 to 24 rows | level (once -2.2%) | level | no gain |
| `engram_post_gate_blocked` | 3 blocks | 6, 97 and 300 rows, 1 to 4 ranks | -3.9 to +1.4% | -5.4 to +14.3% | dropped: slower at 6 rows on 4 ranks |
| `mhc_post_collapse_norm` | 4 blocks; no limit | 1 to 2,048 rows, 1 to 8 ranks | -18 to +10%; -28 to +3% | -8 to +12%; -13 to +11% | dropped |
| `mhc_finalize_prefill` | 6 blocks; 8; no limit | 128 to 512 rows | -1.4 to +4.9%; -0.9 to +4.1%; -3.4 to +5.9% | -12 to +9%; -7 to +3%; -14 to +6% | dropped: slower at 342 rows |
| `drafter_mxfp8_markov_partials` | 5 blocks; no limit | 4 rows | level; -13% | level; -8% | dropped |
| `router_partials` | `unroll 1`; no limit | 1 to 65 rows | -77 to -31%; -14 to +0.3% | -56 to -49%; -8 to 0% | dropped |
| expert combine (`w2_l2_ticket_band`) | `nounroll` | one and two Sparks | -1.3 to -0.8% | -1.7 to 0% | dropped |
| `norm_forward_and_per_token_cast` | 1 block instead of 5 | 1 to 24 rows | level | level | no gain; the limit stays |

`gemm_bf16` and `vision_attention` were chosen too, but in every configuration the tests launch, two blocks give the same machine code. In the first ticket run (`runs/2-ticket.json`) the launches found their work already handed out, so it says nothing.

The scorer change, should the owner want it in spite of the 4K result: `min_blocks = 4` in `indexer_score_blockmax_v41`, where it is `5 if R <= 4 else 4`.

Not covered: the shapes of three Sparks, a run of the whole engine, and `__restrict__` or launch bounds on the other families in `runs/survey.tsv`.

## `__restrict__` and early launches

146 families, and with them the whole decode chain, are launched while the kernel before them still runs, and wait at their start (`cudaGridDependencySynchronize`). TileLang gives such kernels no `__restrict__` on purpose ("NVCC has issues with `__restrict__` on kernel parameters when using PDL").
The reason shows in the machine code of the context front. With `__restrict__` its reads become `LDG.CONSTANT` (`ld.global.nc` in PTX), which is only allowed for memory that nobody writes while the kernel runs. The kernel before may still be writing the inputs after this one was launched.
The timings here launch one kernel at a time, so equal bytes do not show that this is safe.

**Some of our kernels already do this.** `tools/constant_reads.py` finds `ld.global.nc` in 268 of the 1,249 cached kernels that wait (`runs/constant-reads.txt`). They come from `__ldg` and from `const ... __restrict__` parameters of our C++ helpers.
Reads of weights and their exception tables are fine. Others go to buffers that a kernel shortly before them writes, by their names:

- vocabulary: `x_norm`, `partial_vals`, `partial_idxs`, `refined_vals`, `cut_cols`, `u_buf`, `cand_idx`
- drafter: `A_bf16`, `X_step`, `M_emb`
- index scorer: `Q`, `Lengths`

We have no wrong output that traces back to this, and the order of launches was not checked for each. It is a separate piece of work.

## Shared-memory spilling

`"enable_smem_spilling"` helps only a kernel that spills. It has three conditions in PTX ISA 9.5 (12.3): no dynamically allocated shared memory, no `setmaxnreg`, and whole-program compilation.

- TileLang declares every kernel's shared memory as dynamic (`extern __shared__ uchar buf_dyn_shmem[]`), so its kernels are ruled out as they are generated today.
- The 384-thread expert kernels also use `setmaxnreg`.
- We have no hand-written kernels outside TileLang.
- No kernel spills. Four small ones keep 8 to 64 bytes of stack for arrays indexed at run time.

Compiled with the pragma, 137 of 241 families stop with `ptxas fatal : Pragma 'enable_smem_spilling' is not allowed for dynamic SMEM`. The other 104 use no shared memory, compile, and give the same machine code.
18 families have a fixed `__shared__` array, all of them beside dynamic shared memory: `gemm_bf16`, `gemm_bf16_two`, `gemm_mxfp8`, the expert kernels, three vision kernels and four vocabulary kernels.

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

Shares are of summed kernel time: decode on four Sparks from the candidate-73 trace (one stream), prefill from the records named. One Spark: `2026-12-28-one-spark-step-time`, on its branch.

### Worth a revisit, by what they could gain

| # | Experiment | What was tried, recorded result | Setting that could change it, and why | Kernel's share |
|---|---|---|---|---|
| 1 | `2026-11-21-decode-indexer-multirow-kpool` | Four query rows in registers: 174 registers, two blocks per SM. Dropped for three rows (158 registers, three blocks) | `min_blocks` 3. The limit for three blocks is 168, six registers less. The compiler was asked for one block, so it had no reason to save them | `indexer_score` 0.25% of decode with one stream; it grows with context and rows |
| 2 | `2026-12-22-indexer-eight-queries` | Eight rows a block instead of six in the prefill scorer: 14% slower at 16K, 0.8% at 256K | `min_blocks` 3. The scorer asks for four blocks above four rows, which caps it at 128 registers; the record does not say what eight rows needed. The timing here speaks against it: with no limit the six-row version was 8 to 17% slower from 32K on | 1.6% of prefill, so under 0.5% to win |

`2026-11-06-mhc-project-finalize` (stream 0 of `fn` loaded ahead, "adds register pressure") stood here before the survey. It is out: this kernel holds 82 KB of shared memory (57 KB in the chunked form), so one block fits an SM however few registers it takes. `mma_throughput` remains for it.

### For the `mma_throughput` session

| Experiment | What was tried, recorded result | Kernel's share |
|---|---|---|
| `2026-12-18-tilelang-prefill` | decode expert kernel, unpacking in two steps instead of three: +1.1 to +2.2% and +2.2 to +3.8% | expert kernels 24% of decode |
| same | tiles of 96×384 in the expert kernels: 11.87 against 11.75 ms a layer (+1%) | gate/up about 20% of prefill |
| `TODO.md` | 32-row expert tiles: +1%; the same fused: no gain | expert kernels 24% of decode |
| `2026-11-08-pack12-unconditional-loads-swar` | two or four accumulator chains: 0.91 to 1.00 times. The setting does the same reordering without extra registers in our source | packed BF16 heads, about 2 to 3% of decode |
| `2026-11-06-mhc-project-finalize` | stream 0 of `fn` loaded ahead: level at decode, 1.2% slower at 16,384 rows | 3.8% of decode |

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

## Commands

On spark-0014 under a hold of its own, from a clone at the commits of this branch:

```bash
H=experiments/2026-12-28-compiler-pragmas; T=tests/kernels
bash $H/tools/run.sh survey OUT                                                      # runs/survey.tsv is made from its survey.json
bash $H/tools/run.sh time OUT $H/settings-1.json $T/test_deepseek_v41_tilelang_front.py   # runs 1: front, engram, mhc
bash $H/tools/run.sh time OUT $H/settings-1.json $T/quantization/test_deepseek_v41_tilelang_vocab.py -k "drafter or mxfp"   # runs 2: also ticket, linear, router, vision
bash $H/tools/run.sh scorers OUT $H/settings-2.json                                  # runs 2; front2 is the front and drafter-context tests
PAIRS_SHAPES=28 bash $H/tools/run.sh scorers OUT $H/settings-3.json                  # runs 3 and 4
bash $H/tools/run.sh drafter_head OUT $H/settings-3.json                             # runs 3 and 4
PAIRS_SHAPES=28 bash $H/tools/run.sh context_front OUT $H/settings-3.json            # runs 5
```

`tools/constant_reads.py CACHE` runs in the same image. The two source changes that were tried and taken back are in this branch's history (`eec45bc9806`); the one in `front.py` used `T.annotate_restrict_buffers` and therefore did nothing.
