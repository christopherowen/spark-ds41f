# The expert slots are in GPU memory on every shape

Status: TESTS_PENDING

Base: `ae5f6e51511` (`exp/2026-12-27-candidate-91`, r15). Two commits, both removals. What is served stays the same: every profile that keeps experts in slots already has them in GPU memory.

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

`run.sh DIRECTORY [COMMIT]` on a node without another container. It fits no timing; nothing in a served profile was sped up or slowed down.

TESTS_RESULT

## For the merge

Of about 90 open branches that change the same files, most merge as well with this one as with candidate-91 alone. `git merge-tree`, 01:13 UTC:

MERGE_RESULT

Taking the setting out of a profile changes the fingerprint that names its kernel cache, so the first start after that compiles its kernels again. Leaving it in costs nothing.

## Cluster shapes

- **Acts on:** one and two Sparks, the only shapes with expert slots.
- **Measured on:** no shape; the tests use one GPU. BOOT_RESULT
- **To test on two Sparks:** one boot of `tp2-direct` and one of `tp2-switched`, with the profile as it is: the engine starts, its log names the same number of slots as before, and the answers of a fixed set of prompts at temperature 0 equal those of candidate-91.
- **Three and more Sparks:** nothing to test, they hold every expert in memory.
