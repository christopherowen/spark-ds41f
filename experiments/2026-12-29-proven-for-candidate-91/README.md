# Proven changes, ready for candidate-91

> **Before the first start of this tip: build a new image and run `bin/spark build prepare --lock`.** The freed memory adds vLLM patch 0061
> (`experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/`), and the package changes. An image of an earlier candidate does not have the patch, and the
> start check refuses a package that is not the checkout's. The profile `tp1.json` has 5,781 slots, so the first start compiles all kernels again.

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
| The two-phase load of saved conversations is removed: 1,407 lines of code that every profile had switched off. A profile that names its settings is refused | `e22e926fca2` | all shapes that save conversations on the drive; nothing served changes | 301 unit tests, the recipe's too, alone; 376 merged with the window blocks | no engine yet with this alone |
| **No engine yet.** The row of a start token that the model wrote itself is no longer taken for a collapsed row and computed again; decoded and as part of a prompt it is now the same row. Collapsed rows go through again as before | `37a959b6c05` | all shapes; only text after the end token, so benchmarks that ignore the end | unit test with start tokens and collapsed rows in one step; the fault itself shown with an engine on one Spark | every shape with an engine: one Spark on 29 December, about 05:40 UTC |
| **No engine yet.** Expert slots only in GPU memory: `slot_memory`, `slots` and the code for slots in locked host memory are removed. A profile that asks for "pinned", or for the offload without `global_slots`, is refused | `74b3f5010d3` | one and two Sparks; nothing served changes, every profile already has its slots there | unit tests as on the base, `test_prompt_memory.py` alone on both | one boot of one Spark; one each of `tp2-direct` and `tp2-switched` |
| **No engine yet.** Expert slots: a newly read expert goes into a slot only after the move that fills it, and empty slots are not moved. Before, a late move could overwrite the new expert, and the slot kept a wrong one | `16c1ccecd16` | one Spark (`prefill_scratch_in_slots`); the fault is in the candidate since `bae5b789e48`, 26 December | the new test fails without it and passes with it; the wait is on the GPU's copy stream | speed; one boot of one Spark |
| Tests: they wait for the GPU before they let go of memory that kernels still use; `unmap_tails` waits by itself | `4f74fddee2c` | the tests, on every shape; the one wait on one Spark | beside a GPU load 0 of 216 cases failed, 48 of 54 before | nothing served changes but a second wait where the engine has already waited |
| Start: free memory that waits on the lists of single CPUs goes back to the memory all share, before more compile processes start and before the memory for conversations is measured | `a34616dabea` | all shapes, during the start only | one Spark, two boots: 0.55 to 1.0 GiB more free at the lowest point, a first start 62 s shorter, the 13 answers the same | a second boot without it is missing; two and more Sparks |
| **No engine yet.** The slot count is right when taking memory from the last slots fails half way: those slots count as without memory before it goes | `3a95a3b2cfe` | one Spark (`prefill_memory_slots`), only after such a failure | a test fails without it and passes with it | one boot of one Spark |
| **No engine yet.** A prompt buffer that is dropped waits for the GPU before its memory goes; before, kernels that still used it stopped the engine with an illegal address | `3651ab80de7` | one Spark (`prefill_memory_slots`) | a test fails without it and passes with it | one boot of one Spark |
| **No engine yet.** Vocabulary tables may lie in several blocks of the display's reserve, and only what does not fit goes to ordinary memory | `5e13a3d8015` | one, two and three Sparks (`display_carveout_weights`), on a node with a connected screen | on dgx1 with its real screen all three tables fit, before 442 MiB did not; a used screen changes no word of them and stays as it is; 399 unit tests | one boot of one Spark with the screen; two and three Sparks |
| What a prompt evicts: experts of layers still to run stay. With it the expert pairs counted by row, with a memory of 8,192 rows, and the most common experts held | `8262b18c686`, `6a06432fe29`, `602feeb9b19`, `840ec68f5be`, merged as `2fe5b7949ad` | one Spark; two Sparks for prompts without a chunk plan | one Spark, one boot without against two with: first token 13 to 17% sooner at 1,500 to 4,000 tokens, decode level, 48 of 48 answers the same | a pair on this branch; four requests that copy were 5.2% slower with the pair counts in an earlier form; answers after prompts of 4,000 and 12,000 tokens 4 and 6% slower; two Sparks |
| Memory that one Spark had wasted goes to 141 more expert slots: 5,781 instead of 5,640, 563 of them for prompts | `48d4f7a4829`, joined with the display's reserve as `f507af7bfe9` | one Spark; the shared row readers and the packed vocabulary act on other shapes too, the record (`2026-12-28-one-spark-gains`) names them commit by commit | on r16: one boot on dgx4 with an empty kernel cache, 11 answers equal, lowest free memory 3.60 GiB in the start and 3.81 while serving; 303 unit tests. Speed measured on the combined branch with 5,816 slots, not on this base: two boots each, +1.2 to +4.3%, 46 answers equal | speed on candidate-91 itself; a boot joined with the changes above; two, three and four Sparks |

**State:** on candidate-91 r17 (`50d5ef3e3d9`). Hand a tip over only after the experts' list has run on it.

**Next in line** (proof under way on 29 December): shared window blocks, the draft price, the eviction rules, locked host memory for two and more Sparks.

## Cluster shapes

See the table. Three and four Sparks keep all experts in memory, so nothing about slots, moves or reads acts there.
