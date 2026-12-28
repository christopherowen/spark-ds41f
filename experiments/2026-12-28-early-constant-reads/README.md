# Can a waiting kernel read a buffer that the kernel before it still writes?

- Base commit: `3110838d417` (candidate-91 r10).
- Question: the decode kernels are launched while the kernel before still runs and wait at their start (`cudaGridDependencySynchronize`). A read marked constant (`__ldg`, or through a `const ... __restrict__` pointer) may be moved in front of that wait. Does that happen to a buffer the kernel before writes?
- One variable: the constant marking of such reads. Arithmetic, tile sizes, schedules and launch order stay as they are.
- Starting point: `2026-12-28-compiler-pragmas` (commit `77e4e1ee75d`), section "`__restrict__` and early launches". It found constant reads in 268 of 1,249 cached kernels that wait and did not check the order of launches.

## Rule, written before any check

**Which kernel can still be running.** A kernel launches its successor only after its own wait (`pdl.chain`), so when kernel N+1 starts, kernel N-1 and everything before it has finished. Only two kinds of kernel can still be writing: the one launched directly before on the same stream, and the last one of another stream that was joined just before. A buffer that neither of them writes is set aside, with its writer named.

**Verdicts**, for each pair of a waiting kernel and a buffer that such a kernel writes:

1. *Reads too early*: in the machine code of any cached configuration, a read of the buffer stands on a path from the kernel's start to its wait. It is fixed, whatever it costs.
2. *Safe by luck*: every read of it stands after the wait, but at least one is marked constant, so another compiler version or tile size may move it. It is fixed if that costs no measurable time.
3. *Safe*: no read of it is marked constant and none stands before the wait.

**The fix** takes the constant marking off that one parameter. Weights and their exception tables keep it.

**Accepted** if the changed kernel writes the same bytes on every compared launch, and in alternating pairs (ten blocks of eight, cold and warm L2) it is not slower with the whole spread below zero. A *safe by luck* kernel that is slower by that measure is reported with its cost and its share of the step, not changed silently.

**Constant reads after the wait.** The wait makes earlier writes visible to ordinary reads. For constant reads the manual gives no such promise. A small probe checks whether one placed after the wait can return old data.

**Changing answers.** This is named as a possible cause only for a kernel of verdict 1, or if the probe returns old data in a pattern our kernels have.

## Result

- **No kernel reads such a buffer too early today.** In the machine code of all 2,990 waiting kernels of the cache examined, not one read of a buffer from the table below stands before the wait. There is no kernel of verdict 1.
- **37 pairs of kernel and buffer were safe by luck.** The buffer is written by the kernel launched directly before and was read as constant memory. Only the compiler's order kept those reads behind the wait. All of them are fixed.
- **The fix costs no measurable time.** The index scorer needed a second change and is now 0 to 7% faster than before.
- **Changing answers: this does not explain them.** See the last section.

### Which buffers

Machine code: 2,964 distinct sources from the serving cache of one node (TileLang `0.1.16+snapshot.3535ada2`, nvcc 13.5.79, `sm_121a`); 915 kernels have constant reads. "Kernels" is the number of cached builds with that reader. Before the change, every read in the table stood after the wait (`ACQBULK`).

Written by the kernel launched directly before, read as constant memory, **safe by luck, fixed**:

| Reader | Kernels | Buffers | Written by |
|---|---|---|---|
| `vocab_screen_greedy_partials` | 63 | `x_norm`, `cut_cols` (default) | `vocab_x_norm` |
| `vocab_row_thresholds` | 26 | `partial_vals`, `partial_idxs` | `vocab_screen_greedy_partials` |
| `vocab_markov_row_thresholds` | 14 | `partial_vals`, `partial_idxs`, `bias_buf` | `vocab_packed_markov_screen_partials`, bf16 form |
| `vocab_compact_tiles` | 9 | `tile_max_u`, `u_buf` | `vocab_row_thresholds`, `vocab_markov_row_thresholds` |
| `vocab_active_greedy_finish` | 19 | `partial_vals`, `partial_idxs`, `refined_vals` | `vocab_packed_refine_partials`, `vocab_packed_markov_refine_partials` |
| `vocab_greedy_finish` | 7 | `partial_vals`, `partial_idxs` | `vocab_packed_markov_greedy_partials`, bf16 form |
| `finish_packed_markov_top2_exact`, bf16 form | 13, 6 | `partial_vals`, `partial_idxs` | the same |
| `vocab_screen_coupled_partials` | 33 | `x_norm`, `cut_cols` (default), `row_temp`, `row_word_seed` | `vocab_coupled_x_norm` |
| `vocab_coupled_row_thresholds` | 14 | `partial_vals`, `partial_idxs` | `vocab_screen_coupled_partials` |
| `vocab_active_coupled_finish` | 11 | `partial_vals`, `partial_idxs`, `refined_vals` | `vocab_packed_coupled_refine_partials` |
| `vocab_drafter_mxfp8_markov_partials` | 8 | `A_bf16` | `markov_anchor_embed`, `select_first_argmax_embed` |
| `vocab_drafter_select_top16` | 4 | `part_val`, `part_idx` | `vocab_drafter_mxfp8_markov_partials` |
| `vocab_drafter_rescore_cand` | 3 | `cand_idx` | `vocab_drafter_select_top16` |
| `vocab_drafter_pick_top2` | 1 | `exact_score` | `vocab_drafter_rescore_cand` |
| `indexer_score` (dense path) | 36 | `Q` | `indexer_mxfp4_quantize` |
| `moe_w13_fused_swiglu_1bit` | 44 | `Weights` (routing weights) | `moe_dispatch` |
| `moe_grouped_fp8_fp4_gemm` with SwiGLU | 35 | `Weights` (routing weights) | `moe_dispatch` |
| `moe_mega_decode_1bit`, `_roce` | 16, 4 | `Weights` (routing weights) | `moe_dispatch` |

The earlier review counted the `Weights` of the expert kernels as model weights. They are the routing weights that the dispatch kernel has just written.

Read as constant memory but **not written by a kernel that can still run**, so the marking stays:

| Reader | Buffers | Written by |
|---|---|---|
| `vocab_row_thresholds`, coupled and Markov forms | `x_norm`, `row_temp`, `row_word_seed` | `vocab_x_norm` or `vocab_coupled_x_norm`, two launches back or more |
| the three `refine` kernels | `cut_cols`, `row_temp`, `row_word_seed` | three launches back or more, or the runner |
| `vocab_packed_markov_screen_partials`, bf16 form | `x_norm` | `vocab_x_norm`, two launches back |
| the two `active` finish kernels | `active_cols` | `vocab_compact_tiles`, two launches back |
| `vocab_drafter_pick_top2` | `cand_idx` | `vocab_drafter_select_top16`, two launches back |
| `vocab_drafter_rescore_cand` | `M_emb`, `X_step`, `idx_map`, `sample_pos`, `seeds`, `temperature` | three launches back or more, or the runner |
| `vocab_logits_greedy_pairs` | `cut_cols` | two launches back, or a constant |
| `indexer_score` | `Lengths` | two launches back or more, or the runner |
| `vocab_coupled_x_norm` | `idx_mapping`, `pos`, `seeds`, `temperature` | the runner, before the forward pass |
| all | `W`, `W_lm`, `W_mw`, `SFBase`, `row_offsets`, `off_*`, `exception_entries`, `exc_*`, `row_scale`, `row_bound`, `row_mma_tol` | checkpoint weights and tables made from them |

How this was checked: the launch order from the source, and then by recording the launches of the kernel tests (`tests/kernels/deepseek_v41_pdl_launches.py`): for each launch, which buffers it shares with the launch before, and from the compiled PTX which of them the earlier kernel stores to and the later one reads through `ld.global.nc`. Both agree.

**Ordinary reads before the wait** exist by design in some kernels (attention front, compress, rope, index quantizer, sparse attention, mHC finalize, and the cast, down and combine kernels of the experts). `tools/run.sh launches` recorded the launches of 101 kernel tests and looked up the machine code of exactly those builds: 211 buffers were written by the kernel launched just before, and none of them is read before the wait, except by the toy kernel that does so on purpose. The remaining lines in `runs/launches-and-early-reads.txt` are TMA loads whose address the tool cannot trace; the only tensor map those kernels take is `B_desc`, the weights.

### Constant reads after the wait

`tools/probe.cu` launches a slow writer and a reader early, 2,000 rounds for each case (`runs/probe.log`).

- After the wait, ordinary and constant reads never returned old data, whether the writer had read the buffer before or not.
- An ordinary read before the wait returned old data in 1,999 of 2,000 rounds, so the probe does see early reads.
- A constant read written *before* the wait in the source returned none: in the machine code the compiler had moved it behind the wait. So it does move constant reads across the wait. Here it moved them to the safe side.

## The fix

The parameters in the first table lose `__restrict__`, or `__ldg(p)` becomes `*(p)`. Everything else, weights included, keeps its marking. No arithmetic changes.

**Index scorer.** Without the marking alone it was up to 12% slower with a cold cache (6.03 to 6.89 us for 6 rows and a 4K context). The loop reads the query of one row, waits at a barrier, and goes on to the next row. The marking had let the compiler start the reads of all rows together. The source now does that itself: query, scales and weights of every row are read before the first barrier. Four forms were tried:

| Form (all without the marking) | Cases of 16 slower / faster | Runs |
|---|---|---|
| nothing else changed | 7 / 0, 7 / 0, 4 / 0, 4 / 0 | 4 |
| all rows of `Q` first, as `fp4_e2_32_t` | 5 / 0, 6 / 0, 2 / 0 | 3 |
| all rows of `Q`, scales and weights first, as `fp4_e2_32_t` | 8 / 0, 8 / 1, 8 / 2 | 3 |
| all rows of `Q` first, as `uint4` | 0 / 0, 0 / 0 | 2 |
| **all rows of `Q` as `uint4`, scales and weights first** (kept) | **0 / 7, 0 / 8** | 2 |

`fp4_e2_32_t` is a struct of bytes, which the compiler takes apart and puts together again when it is held in registers.

### Bytes and time

`tools/run.sh heads`, `scorers` and `pairs`: each changed kernel against the old one on the same inputs. Alternating pairs, ten blocks of eight, cold and warm L2, on one node with nothing else running. Raw data in `runs/`, one line for each kernel from `tools/summary.py`.

- **Bytes:** no difference on any compared launch of any form. `vocab_compact_tiles` writes its columns in the order its blocks finish, so its list was compared sorted; the old kernel does not repeat the order either.
- **Time:** over all kernels except the scorer, 3 of 694 cases were slower with the whole spread below zero, and 1 faster. By chance alone about one is expected. The three:

| Case | Slower | Other run |
|---|---|---|
| `vocab_screen_coupled_partials`, 48 rows, 129,280 columns, cold | 0.26% [-3.55, -0.01] | 0.12% [-1.5, +1.33] slower: not repeated |
| `vocab_active_coupled_finish`, 6 rows, 129,280 columns, warm | 1.80% [-3.69, -0.25], 0.03 us | 6.7% faster [-36, +52]: too noisy to settle it |
| `vocab_screen_greedy_partials`, a test shape of 1,000 columns, cold | 0.81% [-5.68, -0.36] | run once; none of 32 cases at served shapes is slower |

- `vocab_coupled_x_norm` was tried without the marking as well and is 3 to 7% (0.2 to 0.4 us) slower. Its inputs come from the runner, so it keeps the marking.
- The committed source compiles to the machine code of the measured builds: `tools/same_code.py` found the code of every launched configuration of the heads and of the scorer among the trial builds. For the expert kernels the edit is the same line, but this was not checked.
- Not timed: `moe_mega_decode_1bit_roce`. It needs the network and shares the changed line with `moe_mega_decode_1bit`, which costs nothing.

## Test

`tests/kernels/test_deepseek_v41_tilelang_constant_reads.py` runs the greedy, sampled, Markov, drafter, index and expert chains, records the launches, and fails if a waiting kernel reads through `ld.global.nc` what the kernel launched before it stores to. The last kernel of a joined stream counts as launched before.

- Old kernels: all six chains fail, with 40 findings (`runs/guard-before.txt`). Changed kernels: none, over 72 buffers written just before (`runs/guard-after.txt`).
- A toy kernel with such a read must be found, also across a joined stream, and must not be found one launch later.
- Each chain also names the readers it must have seen, so a chain that no longer runs them does not pass for nothing.
- `tests/kernels/deepseek_v41_pdl_sources.py`, the check over a whole test session, now reports the same findings for every kernel the session launches. `Shared` is no longer allowed ahead of the wait in `moe_combine`: patch `0799` moved it behind.

Memory that was freed since the kernel before was launched does not count as its buffer. Without that rule the attention tests gave two false findings: the allocator had handed the freed output of one kernel to the next test's `Lengths`.

Suites on the changed kernels (`runs/suites.txt`):

| Tests | Result | Findings of the session check |
|---|---|---|
| vocabulary, attention, PDL | 244 passed, 1 skipped | the two false ones; with the rule above none (run again, same result) |
| experts | 434 passed, 1 skipped | none on constant reads; one older one, below |
| drafter, greedy verification, sampling, sink, grammar | 889 passed | none |

`test_reader_waits_for_its_producer[True-eager]` failed once, in the recording run beside two other suites on the same GPU: its deliberately early reader never ran beside its writer. Alone it passes, and it passed in the suite.

Left as it is: `moe_combine_banded` reads `RoutePos` before its wait and is missing from the list of allowed early reads in `deepseek_v41_pdl_sources.py`, so a session that launches it ends with one finding. This change did not cause it. The routes are written by the dispatch, several launches earlier.

## Does this explain changing answers?

**No, not for the builds examined.** For an answer to change this way, a kernel would have to read one of these buffers before its wait, or a constant read after the wait would have to return old data. The first does not occur in any of the 2,990 builds, the second in none of 2,000 rounds for each case. The change removes a risk for the next compiler or tile size; it is not the cure for a fault that was seen.

Limits:
- Only the cache of one Spaceport node and one compiler were examined. Older images with another compiler, and shapes that this node never served, were not.
- The probe tests one buffer size and one pattern of launches.

## Commands

On a node held for the work, from a checkout of this branch:

```bash
export IMAGE=spark-ds41f:exp-candidate-91-r6
CACHE=~/projects/spark-ds41f/cache/spark-ds41f/jit/tilelang/0.1.16_snapshot_3535ada26855650c2700b4ef74f8e3ba704fc258 experiments/2026-12-28-early-constant-reads/tools/run.sh early OUT/cache
experiments/2026-12-28-early-constant-reads/tools/run.sh probe OUT/probe 2000
experiments/2026-12-28-early-constant-reads/tools/run.sh test OUT/guard tests/kernels/test_deepseek_v41_tilelang_constant_reads.py
```

The timings need the old kernels, so they run from commit `6dd7d719`, whose settings hold all the forms:

```bash
experiments/2026-12-28-early-constant-reads/tools/run.sh heads OUT/heads
experiments/2026-12-28-early-constant-reads/tools/run.sh scorers OUT/scorers
PAIRS_SHAPES=12 experiments/2026-12-28-early-constant-reads/tools/run.sh pairs OUT/experts tests/kernels/moe/test_deepseek_v41_tilelang_moe.py -k "test_decode_1bit_parity_deadrows_and_cudagraph_replay or test_slot_map_1bit_decode or test_moe_experts_fold_shared or test_warp0_sfb"
PAIRS_SHAPES=6 experiments/2026-12-28-early-constant-reads/tools/run.sh pairs OUT/markov tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py -k markov_greedy_pairs
```
