# Ways nobody takes any more: state on 29 December

Branch `exp/2026-12-29-only-ways-left`, started on `691166b5d36`, with candidate-91 r19 (`60eac444d41`) merged in. Nothing served should change. Against r19: code -290 +41 lines, tests -44 +91, documents -6 +4.
All work is committed. **Open: three GPU test files, before this goes into a round** (last section).

## 1. The sink's second way to a greedy step's alternates: removed (`0a701b0e62b`)

- `SinkSampler.alternates_of_greedy_top_candidates` was called by two tests only. A step asks the head for one candidate a row since `d8be36a2ec8`.
- Only it used these, so they are gone too: `sink_select_top_rows` and its kernel, `sink_merge_rows` with the `row_indexed` form of `sink_merge_kernel`, and the `top_k` branch of `vocab_parallel_pairs_from_head`. Two kernels fewer are
  compiled at the start.
- `vocab_parallel_topk_from_head` and the `top_k` of `project_head_greedy_pairs` stay: Lite requests use them.
- The two tests stay, because they also prove the pairs from the head under a cut column, on one rank, on four and in a CUDA graph. They now use `vocab_parallel_topk_from_head` and `sink_merge`. **In this form they have not run yet.**

## 2. The KV store's two settings: removed (`305e8e17d9d`)

- `eviction_policy` and `defer_stores_during_expert_io` have one value each. Release 1221, the first to read them, has the same values as defaults. The recipe no longer passes them on. It accepts the value left, or null, and refuses others.
- `acquire_one_slot` lost both parameters. The manager was its only caller in the package.
- **The list by age is needed, rarely.** When one conversation fills the ring and its last block is still being written, no end of a chain can go. The longest unused block goes then; without that, another request's store would wait. The
  random traffic of the tests never got there (651 free slots, 1,269 ends of chains, 0 inner blocks). A ring of 64 GiB has 299,593 slots, so there it should practically never happen (calculated). The new test
  `test_the_oldest_block_goes_while_every_end_of_a_chain_is_in_use` passed on the old code first.

## 3. `dead_rows_tau` and `c1_dinkelbach`: not changed

- The engine only logs them as unused. But all 14 profiles of candidate-91 still pass `dead_rows_tau`, through release 1221's recipe. Refusing it would stop every start.
- No profile of `config/` or candidate-91 names `c1_dinkelbach`; `2026-12-21-1221-stabilization/tp4-c1.json` does. `2026-12-23-draft-controls` says that the recipe must keep accepting both, because profiles for earlier images send them.
- `lite.dead_rows_tau` is another setting and in use.
- Left to do at the next promotion: take `dead_rows_tau` out of the shapes. The log line can go after that.

## 4. Defragmentation at every start: the only way (`6ec5f8777d5`)

- `host.defragment_before_start` was true by default and in every profile of `config/`, the releases and candidate-91. `doctor` and the start refuse any other value. Four finished comparisons say `false` (two of candidate-55, two of
  `2026-12-27-page-kind-sort`); they run from their own commits.
- No shape needs it off: with 4 KiB pages the sweep and `free_memory.py` use 32 MiB pages. A node without `sudo -n` still warns and starts.

`config/cluster.json` still names the three settings (`64e7d18f743`): `test_production_is_the_newest_release` requires it to equal release 1221's recipe. They go with the next promotion.

## Tests

Done, on a machine without a GPU:

- Repository tests on `64e7d18f743`: 1,392 OK, two skipped.
- `doctor` on `64e7d18f743`: OK for the 14 profiles of candidate-91. On `80ea28fdccc`, the commit before: OK for the 12 shapes of `config/cluster.json`.

To do, on one node, untimed, without an engine, with this branch's package mounted in the candidate's image:

- `kernels/quantization/test_deepseek_v41_tilelang_vocab.py` (the two changed tests)
- `v1/worker/test_gpu_sink.py`
- `v1/worker/test_prepare_kernels.py`

`experiments/2026-12-28-weights-in-the-l2/tools/tests.sh` on `exp/2026-12-29-prefetch-rate-on-the-ring` runs them: `IMAGE=... tests.sh OUT.txt FILE ...`. It mounts the package of the checkout it lies in, so copy it into a checkout of this branch.

## Next piece, not started

No step passes cut columns to the head any more. `SinkSampler.cut_cols`, `flags_and_cut_cols`, their kernels and the `cut_cols` arguments seem to be used by tests only. Read all callers before removing them.
