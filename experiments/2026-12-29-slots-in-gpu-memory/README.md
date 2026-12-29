# The expert slots are in GPU memory on every shape

Status: the unit tests pass. No engine has run it yet; the first one is on 29 December, with the other proven changes.

Base: `ae5f6e51511` (`exp/2026-12-27-candidate-91`, r15). Two commits with the removals, and three that correct tests and this record. What is served stays the same: every profile that keeps experts in slots already has them in GPU memory.

## Commit 1: the setting `slot_memory` and the slots in locked host memory are gone

`expert_offload.slot_memory` had two values. "pinned" put the slots in locked host memory, which the GPU's L2 cache does not keep ([2026-12-26](../2026-12-26-resident-experts-gpu-memory/README.md)), and let the drive write straight into them. "device" puts them in GPU memory; what is read arrives in a small ring of locked memory and is copied from there. Candidate-91 names "device" for one Spark, one Spark with 4 KiB pages, and both shapes of two Sparks. The code's default was still "pinned".

| Part | Change |
| --- | --- |
| `expert_slots/cache.py` | one way to allocate, one way to read; the ring and the copy stream always exist |
| `expert_slots/_reader.c` | no reads straight into the slots; opening it without a ring is refused |
| `cluster_features.py` | "device" is the only value. A profile that names it keeps working, one that names "pinned" is refused |
| `scripts/recipe.py` | the key is still accepted and still written, because older images read it; two checks that asked for "device" are gone |

What else used slots in host memory:

- **The drafter's experts** on one Spark live in the same pool, so they moved with it long ago.
- **Reads by the drive straight into slots** existed only for host memory. They are gone with it.
- **Tests:** a fixture ran the pool's tests with both kinds; now they run once, with the kind that is served. The tests of reads into slots are removed. The reader's own tests keep one without a copy stream, on the CPU.
- **Old records:** `experiments/2026-12-28-tall-prompt-kernels/heights.py` passes `slot_memory` to the pool and needs the code of its time. So does `config/cluster.json` of the promoted release, whose image only knows the old way: it names no `slot_memory` and is not touched.

## Commit 2: leftovers

- **`expert_offload.slots`** (108 for one Spark, 240 for two) was the number of slots a layer, from before all layers shared one pool. Every profile sets `global_slots`, which is what counts; `slots` only said that the offload was on. Now `global_slots` says it, and an `expert_offload` block without it is refused. The recipe still accepts and writes `slots` for older images.
- **`VLLM_DS41_EXPERT_SLOTS`** was set from it. Its one reader is a second copy, in vLLM's own `mxfp4.py` (patch 0004), of the choice which layers keep their experts in slots. Our `SparkMxfp4MoEMethod` makes that choice first and calls vLLM's only for a layer that has no slots, where the copy decides the same with and without the variable. One test used the copy directly; it now tests ours, which is served. The copy itself, and the name in `envs.py` (patches 0001 and 0051), can go with the next image that is built.
- **A slot count worked out from the free memory** (`compute_uma_slot_budget`), which the recipe refuses to ask for.
- **The split of a layer's slots into fixed and changing ones**, which was always "none fixed".

## Every key of `expert_offload` in candidate-91

| Key | One Spark | Two Sparks | Verdict |
| --- | --- | --- | --- |
| `global_slots` | 5,640 | 10,240 | needed: the size of the pool |
| `prefill_memory_slots` | 526 | not set | needed on one Spark: how many of the slots lend their memory to a long prompt |
| `slot_memory` | device | device | leftover, removed here |
| `slots` | 108 | 240 | leftover, removed here |
| `prefill_protect_rows` | 32 | 64 | needed for now: from how many rows on a step counts as a prompt. `exp/2026-12-29-wide-steps-by-answer-rule` works on going by what the rows are instead |
| `offload_dspark` | true | not set | needed: two Sparks keep the drafter's experts in memory |
| `dspark_slots` | 64 | not set | needed only with the key above; the two could be one key |
| `prefill_scratch_in_slots` | true | not set | not run on two Sparks, see below |
| `pair_eviction`, `prefill_next_use` | true | not set | settled on `exp/2026-12-29-expert-slots-one-way` |
| `cache_dir` | the same path | the same path | needed: where the packed experts are |

The other shapes keep all experts in memory and have no such block.

**What a run of `prefill_scratch_in_slots` on two Sparks needs.** It lends the last slots to a prompt step of 1,024 rows or more for its intermediate results. Nothing in the source ties it to one Spark: the network sends from a region of its own, not from this memory. The run needs the key on both ranks, `global_slots` raised by what PyTorch no longer allocates, prompts long enough for 16,432-row chunks (128K tokens of real text), decode right after such a prompt, `test_the_ranks_need_not_hold_the_same_experts` with lent slots, and the same answers in two boots.

## Worth trying next

- **The drafter's experts in slots on two Sparks.** They take about 10 GB on each node, room for about 1,000 more half experts (calculated).
- **More slots on two Sparks as they are.** Candidate-91 serves there with 8.7 to 10.7 GiB of memory free. Half of that is about 500 slots (calculated).

## Tests

`run.sh DIRECTORY [COMMIT]` on a node without another container. Nothing was timed: a served profile runs the same code as before.

dgx4, 2026-12-29, 01:17 to 01:29 UTC, image r12 with the code of each commit mounted. The change has fewer tests because the ones that ran for both kinds of slots now run once.

| Tests | Base `ae5f6e51511` | Change |
| --- | --- | --- |
| slots and reader (`test_deepseek_v41_expert_slots.py`) | 34 passed | 15 passed, 1 failed; that one passes at `a1aa7372ee8` |
| pool: first fill, idle reads, fast decode, eviction, prompt plan, start without reading (8 files) | 101 passed, 1 skipped | 60 passed, 1 failed; its file passes at `8ef009ec35a` (15 passed) |
| settings, model, Engram, runner, native reader | 197 passed, 2 failed | 190 passed, 3 failed |
| of these `test_prompt_memory.py` again, with nothing beside it | 11 passed | 11 passed |
| recipe and undefined names, on the host | not run | OK |

- **The failures in `test_prompt_memory.py`, on the base as well,** come from how it was run. It compares the free memory of the whole node before and after a step (`torch.cuda.mem_get_info`, the same memory that the CPU uses), and ten containers with other tests took and gave back memory meanwhile. Alone, all its tests pass on both.
- **The two tests that failed only with the change** counted on what is gone. One built its layer with vLLM's own method, which goes by the removed variable; it now uses ours, which is served. The other gave the pool a CPU as its device, and with slots in host memory the pool never asked for a GPU stream. No code that is served changed for either.
- **The kernels' own tests** were stopped after a good third on dgx4, base and change without a failure up to there, to free the node. They ran again on dgx2 on `exp/2026-12-29-proven-for-candidate-91`, where this change is merged: `test_deepseek_v41_tilelang_moe.py` 149 passed (at `3d00bb63515`), `_router.py` and `test_tilelang_moe_column_strips.py` 161 passed (at `6ebbef961c1`).

## For the merge

- **Two tests of other branches still asked for slots in host memory** and were repaired where this change is merged with them: `test_expert_pool_moves.py` (`4a164643dcb`) and one case of `test_a_read_without_room_waits_for_its_slot` (`f56dd19caed`). A branch that merges this one with those takes both commits.

Most open branches that change the same files merge as well with this one as with candidate-91 alone, `exp/2026-12-29-proven-for-candidate-91` among them. `git merge-tree`, 01:13 UTC, conflicts that come from this branch:

| Branch | Files | How |
| --- | --- | --- |
| `expert-slots-one-way`, `pair-eviction-only-way`, `prompt-plan-only-way` | `cluster_features.py`, `cache.py`, `model.py`, `test_expert_pool_optimizations.py` | take both deletions; `_open_reader` in the test has to give the reader one staging piece instead of `S, 0, 0, 0` |
| `two-chunks-a-layer`, `two-chunks-on-read-ahead`, `prompt-stack`, `prompt-stack-r13`, `copies-during-prompts` | `model.py`, `recipe.py`, `_reader.c`, tests | keep their change, without the branch for pinned slots |
| `late-copies`, `prompt-gaps`, `two-spark-test-build`, `one-eviction-rule`, `wide-steps-by-answer-rule`, `window-by-step-width`, `hold-last-step`, `kv-memory-for-experts`, `send-guesses-well` | tests, `recipe.py` | the tests' pools have one kind of slots |
| `draft-price-boots`, `eviction-boots`, `fix-draft-price` | `adaptive_verification.py` | the check whether the offload is on goes by `global_slots` |

**Order:** `expert-slots-one-way` first if both are ready, since it removes more of the same lines; else either way round.

Taking the setting out of a profile changes the fingerprint that names its kernel cache, so the first start after that compiles its kernels again. Leaving it in costs nothing.

## Cluster shapes

- **Acts on:** one and two Sparks, the only shapes with expert slots.
- **Measured on:** no shape; the tests use one GPU. One Spark needs one boot: the engine starts, its log names 5,640 slots, and the answers equal those of candidate-91.
- **To test on two Sparks:** one boot of `tp2-direct` and one of `tp2-switched`, with the profile as it is: the engine starts, its log names the same number of slots as before, and the answers of a fixed set of prompts at temperature 0 equal those of candidate-91.
- **Three and more Sparks:** nothing to test, they hold every expert in memory.
