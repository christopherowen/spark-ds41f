# Proven changes, ready for candidate-91

This branch is the way from the experiments into the candidate. It starts at the candidate's tip and takes a change as soon as it is proven, one merge
each, so that proven work does not wait for the rest. Every change also keeps its own branch and record (`exp/2026-12-29-changes-by-shape`).

**A change comes in when**

1. two boots with it and two without show the gain, or, for a fix, a test fails without it and passes with it and one boot has run with it;
2. answers at temperature 0 are the same, or differ only where the fix says so;
3. its unit tests pass on this branch, on top of the candidate's newest commit;
4. its record says which cluster shapes it acts on and which have not run it.

| Change | Commit | Acts on | Proof | Not tested |
|---|---|---|---|---|
| Decode: experts in memory start first, the first read starts before its slot is chosen, experts of rejected drafts are kept | `9e6aa4fc667` | one and two Sparks | one Spark: +7.6 to +9.9% with one request, +4.8 to +6.1% with four | two Sparks: boots on 29 December |
| Long prompts: the missing experts are spread evenly over the layers | `45182f57d33` | one Spark | one Spark, two boots against three: first token 4.6 to 8.2% sooner above 100,000 tokens, else level | nothing, it acts on no other shape |
| Start check: a start whose image has another `spark_ds41` than the checkout is refused, or the package is mounted; the code that runs is in the plan, on the container and in a benchmark's record | `eaddb98d868` | all shapes, before the engine starts | 1,393 host tests, among them the refusal and the mounted package | no engine started with it yet: the first will be the two-Spark window's |
| Continued turns: the new rows of a next turn see the whole window in layers 20 to 39, as the model's own code gives it; before, they saw only what lies past the turn's own replay floor | `b6ea48ddfba` | all shapes | the attended positions equal those of the checkpoint's `inference/model.py` for every new row, without the fix for 1 of 15; 18 of the file's 50 tests fail without it, all pass with it; two boots on one Spark at the same speed. It changes answers of next turns | two and more Sparks; a comparison with the model computed whole follows on 29 December |
| Shared window blocks, and the ends of finished requests on the drive: all groups of window layers take turns with one set of blocks for the prompt being read, and a conversation whose end has left memory comes back from the drive | `ccae1396575` | all shapes; one Spark turns the memory into 88 more expert slots, the others have 0.6 to 0.8 GiB more of their pool free | one Spark, two boots each with 64 KiB pages: decode +0.7 to +1.2% with one request, +1.8 to +2.6% with four, first tokens 1 to 2% sooner, a chat that returns after a full prompt 54% sooner, no answer changed. One Spark's profile has to change with it: `kv_cache_memory_bytes` 1,148,313,600 instead of 2,751,463,424, and 88 more `global_slots`. The code alone frees nothing there | an engine with this merge; two Sparks (arm `all`), four (`ring.sh four`) |
| The two-phase load of saved conversations is removed: 1,407 lines of code that every profile had switched off. A profile that names its settings is refused | `e22e926fca2` | all shapes that save conversations on the drive; nothing served changes | 301 unit tests, the recipe's too, alone; 376 merged with the window blocks | no engine yet with this alone |
| **No engine yet.** The row of a start token that the model wrote itself is no longer taken for a collapsed row and computed again; decoded and as part of a prompt it is now the same row. Collapsed rows go through again as before | `37a959b6c05` | all shapes; only text after the end token, so benchmarks that ignore the end | unit test with start tokens and collapsed rows in one step; the fault itself shown with an engine on one Spark | every shape with an engine: one Spark on 29 December, about 05:40 UTC |
| **No engine yet.** Expert slots only in GPU memory: `slot_memory`, `slots` and the code for slots in locked host memory are removed. A profile that asks for "pinned", or for the offload without `global_slots`, is refused | `74b3f5010d3` | one and two Sparks; nothing served changes, every profile already has its slots there | unit tests as on the base, `test_prompt_memory.py` alone on both | one boot of one Spark; one each of `tp2-direct` and `tp2-switched` |
| **No engine yet.** Expert slots: a newly read expert goes into a slot only after the move that fills it, and empty slots are not moved. Before, a late move could overwrite the new expert, and the slot kept a wrong one | `16c1ccecd16` | one Spark (`prefill_scratch_in_slots`); the fault is in the candidate since `bae5b789e48`, 26 December | the new test fails without it and passes with it; the wait is on the GPU's copy stream | speed; one boot of one Spark |
| Tests: they wait for the GPU before they let go of memory that kernels still use; `unmap_tails` waits by itself | `4f74fddee2c` | the tests, on every shape; the one wait on one Spark | beside a GPU load 0 of 216 cases failed, 48 of 54 before | nothing served changes but a second wait where the engine has already waited |
| Start: free memory that waits on the lists of single CPUs goes back to the memory all share, before more compile processes start and before the memory for conversations is measured | `a34616dabea` | all shapes, during the start only | one Spark, two boots: 0.55 to 1.0 GiB more free at the lowest point, a first start 62 s shorter, the 13 answers the same | a second boot without it is missing; two and more Sparks |
| **No engine yet.** The slot count is right when taking memory from the last slots fails half way: those slots count as without memory before it goes | `3a95a3b2cfe` | one Spark (`prefill_memory_slots`), only after such a failure | a test fails without it and passes with it | one boot of one Spark |
| **No engine yet.** A prompt buffer that is dropped waits for the GPU before its memory goes; before, kernels that still used it stopped the engine with an illegal address | `3651ab80de7` | one Spark (`prefill_memory_slots`) | a test fails without it and passes with it | one boot of one Spark |

**State:** the first two are merged on candidate-91 `ae5f6e51511` (r15). The one conflict was a flag in a test script; the candidate's version stays.
The unit tests on this merge are still to run. Hand it over only after them.

**Next in line** (proof under way on 29 December): the draft price, the eviction rules, locked host memory for two and more Sparks.

## Cluster shapes

See the table. Three and four Sparks keep all experts in memory, so what changes the slots does not act there: the decode gains, the missing experts of long prompts, and the slots in GPU memory. The other changes do.
