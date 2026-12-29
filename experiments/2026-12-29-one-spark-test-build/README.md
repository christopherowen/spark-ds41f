# One Spark: all changes of 28 and 29 December together

For tests only. Every change keeps its own branch and record; `exp/2026-12-29-changes-by-shape` lists them by cluster shape.
Nothing in this combination has run in an engine yet. Its parts have the state in the table.

**Question:** do the changes work together, with the same answers at temperature 0 as each alone allows, and what do they add up to on one Spark?

**Base:** `exp/2026-12-28-one-spark-safe-stack` at `34852b8acdd`, on candidate-91 r14 with the fixes for it.

| Part | Commit | State when merged (29 December, 01:00 UTC) |
|---|---|---|
| Decode gains, even misses, shared window blocks | in the base | two or more boots each |
| Expert tiles from 96, 192 and 1,280 rows, index of six rows, attention limits | in the base (`47fc2b80e3b`, `dd400c54f34`, `2c7a7ae3682`) | kernels and unit tests, same bytes; no boot |
| Pair counts, copied text, idle reads after an answer, what a prompt evicts | `bd8c19fcc55` | unit tests of the parts; four boots of the prompt order under way |
| Freed memory for more slots | `dc0597a3b74` | short boots with the same answers; timed boots under way |
| Whole window for continued turns | `a297fa10f55` | unit tests of the repair; two boots under way |

**Not in it:** the draft price and the hold of the last step (six boots to come), the eviction rules of 29 December (four boots to come),
less time between a layer's routes and its experts (four code requests decode 1 to 2% slower, being repeated), reading ahead during attention (not run).

**Profile:** candidate-91's `tp1.json` with `kv_cache_memory_bytes` 1148313600 instead of 2751463424 (the window blocks are shared, 5,040 blocks) and
`global_slots` 5,904 instead of 5,640: 176 from the freed memory, 88 from the KV cache. `prefill_memory_slots` as in the boots of the freed memory.

**Rule, before any run:** unit tests first; then one boot that is not timed. It counts as working when it starts with at least 2.71 GiB free, the
answers at temperature 0 repeat within the boot, a prompt just under 4,096 tokens and one of 120,000 pass, and the second turn of a conversation is right.
Only then is it timed, two boots.

## Second build

`f9426257f90` with two changes, on `exp/2026-12-29-one-spark-test-build-2`:

- `5aff3c52cf7` taken out: in four boots on another node the thread that reads experts in idle times ended about 5.5 minutes after the start
  with "io_uring_submit failed: File exists", and nothing was read in idle times after that. Answers stayed right.
- `16c1ccecd16` merged: a slot that a move fills gets no new expert before the move is done.

Same profile: 5,904 slots, 563 of them for prompts, `kv_cache_memory_bytes` 1148313600, and the two tokenizer files mounted.

Unit tests of the first build on one Spark (kernel 7.0.0-1027-nvidia-64k): `test_prompt_memory.py` alone 13 passed, the other 104 files 7,140 passed. Two tests fail only
there, and both are gaps in the tests: `test_prompt_victims.py` uses a pool without the attribute `copied`, and `test_nvme_sparse_kv_levers.py` looks for
`ABI_VERSION 8` where C and Python both say 9.

## Cluster shapes

One Spark only. The parts that act on other shapes are to be judged there from their own branches.
