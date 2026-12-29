# One Spark: spread a long prompt's missing experts evenly over the layers

- **Date:** 2026-12-28
- **Status:** kept. Prompts of 100K, 108K and 350K tokens start 5.7, 4.6 and 8.2% sooner; everything else is level and all answers are the same.
- **Base commit:** f952a8872d0 of `exp/2026-12-28-one-spark-gains-no-memory` (candidate-91 r13 with that day's decode changes and the 96-row prompt kernels). The change is 45182f57d33.
- **One variable:** which experts give up their slots while a long prompt runs.

## Question

A steady 32K chunk uses about 7,300 of the 7,680 experts of its 20 layers, and about 4,900 slots hold experts, so it reads 2,600 to 2,900 of them again. The order in which slots are given up
(`prefill_next_use`) keeps that number small, but puts all of it into few layers. The marks (`2026-12-27-one-spark-limits/runs/chunk-64k-1`) show 9 to 10 layers that miss nothing and
10 to 11 that miss 230 and more. Such a layer reads 4 to 5 GB, 350 to 400 ms for the drive, and the GPU waits for it. In the other layers the drive has nothing to do.

If each layer missed about 130 instead, 185 ms for the drive, its reads would fit beside the layer's own work of 430 ms.

## Change

Among experts that the next chunk almost surely uses, the first to go are now those of layers that have run in this chunk and hold more than an equal share of the slots, the fullest
layer first. Then as before those whose layer comes last. After the first chunk the first layers are complete and the last ones nearly empty. In the second chunk the last layers
take slots from the first, and from then on all hold about as many. The number of experts read stays the same; experts of layers that are still to come in the chunk are not taken for this.

The change is in `_next_use_order` (`expert_slots/cache.py`). It acts only with `prefill_next_use` and while a prompt's plan runs, so three and four Sparks are not touched.

## Expected

`layers.py` models the slots, the drive and the GPU with the times of the marks (`runs/layers.txt`, calculated, nothing measured):

| | Steady chunk | of it waiting |
|---|---:|---:|
| today | 9.6 to 9.8 s | 0.5 to 0.8 s |
| misses spread evenly | 9.1 s | 0.06 s |
| up to 160 experts read ahead instead of 14 (`exp/2026-12-28-copies-during-prompts`) | 9.0 to 9.2 s | 0 to 0.1 s |
| both | 9.0 s | 0 |

The marks show 1.35 to 1.8 s of waiting, more than the model, as the real misses are in fewer layers. The first chunk reads everything and gains only from reading ahead. So a prompt of 110K tokens has two chunks
that can gain, one of 380K tokens ten.

More slots leave fewer misses to spread, so less to gain. The model for 64 KiB pages (`runs/layers-more-slots.txt`, calculated):

| Slots | of them for experts in a long prompt | Read again a chunk | Waiting today | Waiting with the change |
|---:|---:|---:|---:|---:|
| 5,472 (4 KiB pages) | 4,946 | 2,460 to 2,500 | 0.6 to 0.75 s | 0.06 s |
| 5,640 (64 KiB pages) | 5,114 | 2,290 to 2,335 | 0.45 to 0.6 s | 0.04 s |
| 5,898 (and freed memory) | 5,335 | 2,070 to 2,115 | 0.3 to 0.35 s | 0 s |

## Where it could cost something

- **The last chunk** runs all 40 layers, without a plan. It finds layers 0 to 19 each with about 250 experts, where today some have all and some few. It reads as many in all, but
  where they fall differs. Marks (`MARKS=1`) count what each layer misses there.
- **The first tokens after a long prompt** depend on what is in memory when decode starts. The marks list the experts of each layer at that point, and the requests of 30K, 50K and 110K tokens
  are answered with 192 tokens.
- **Prompts of one chunk** (up to 32K tokens) have no plan, so nothing changes. From 37K tokens on, the first chunk has a plan. Its last layers already take their slots from the full
  first layers, so the change acts from the second chunk on.
- **Several prompts at once:** a plan runs only for a prompt that is alone, while nobody decodes. Three prompts of 40K and four of 10K at once are measured.

## Cluster shapes

- **Acts on:** one Spark. It needs `prefill_next_use` and slots for fewer experts than a long prompt's 20 layers have. Three and four Sparks hold all experts.
- **Measured on:** one Spark, 64 KiB pages.
- **To test on two Sparks:** nothing.


Nothing would change. The slots of two Sparks (10,240) hold all 7,680 experts of the 20 layers, so once a plan runs there (`prefill_next_use`, not on today; `exp/2026-12-28-two-spark-prompt-plan`)
no layer loses an expert the next chunk needs, and there is nothing to spread (`runs/layers-two-sparks.txt`, the same lines with and without). Without the plan the code is not reached.

## Rule, written before any run

Two boots with the change and two without, alternating, on one node, with the requests of `2026-12-28-prompt-gaps` (`node.sh`, branch `exp/2026-12-28-prompt-gaps`). It stays if prompts of some length start sooner
in both boots with it than in both without, nothing else is slower beyond the spread of the boots without (other lengths, the tokens after a prompt, decode with one and four requests),
and all answers at temperature 0 are the same. There is no smallest gain.

## Result

dgx4, 5,640 slots, boots in the order without, with, (prompt gaps twice), with, without, (marks), without (`2026-12-28-prompt-gaps/runs`, `compare.py runs base-1,base-2,base-3 even-1,even-2`):

| Prompt tokens | First token without | with | |
|---:|---:|---:|---:|
| 1,849 to 48,105 | 10.5 to 22.5 s | the same | -0.7 to +0.2% |
| 100,360 | 37.8, 37.6, 37.8 s | 35.5, 35.6 s | -5.7% |
| 108,287 | 38.8, 38.8, 38.9 s | 37.1, 37.1 s | -4.6% |
| 349,550 | 106.1, 105.7, 106.3 s | 97.3, 97.4 s | -8.2% |

- **base-3** shared the drive with a file search for some minutes. The 350K prompt may have been touched in its last seconds; without base-3 it is -8.1%. Details in `2026-12-28-prompt-gaps`.
- **Other groups:** three prompts of 40K and four of 10K at once, decode with one and four requests, the start and the lowest memory available are level.
- **The first 48 tokens** after the 100K prompt are 1.5% slower (18.1 and 18.2 against 18.5 and 18.4 tok/s, 0.04 s in all). After 108K and 350K tokens they are 1.6 and 2.5% faster.
- **Reads:** 0.4 to 0.9% more before the first token of the long prompts.
- **Per layer** (boots with marks, `runs/marks-base` without either change and `runs/marks-gaps` with both): a steady chunk missed 14 to 90 experts in layers 0 to 10 and 220 to 270 in layers 12 to 18. Now
  each layer misses 113 to 137. The model had said 100 to 116, and 210 in the last layer, which came out like the others.
- **The last chunk** (4,000 and 13,801 tokens): its layers 0 to 19 miss 94 to 198 each where it was 34 to 116 in the first eleven and about 250 in the others. It takes as long as before, 4.2 and 6.1 s for these layers.

## Commands

```bash
D=experiments/2026-12-28-even-misses
$D/layers.py [CHUNKS [SLOTS]]      # the model
$D/unit.sh ~/even-runs/unit.txt    # the unit tests, on a Spark without an engine
```
