# Two Sparks: one rule for the last chunk of a planned prompt

Status: joined on 2026-12-29 from two branches; its unit tests have not run yet, and no engine has.

Base: `exp/2026-12-28-prompt-victims` (6a85d14204f) and `exp/2026-12-28-two-spark-prompt-plan` (653cf0ef7ee), merged.

## Question

Both branches change which experts give up their slots in the last chunk of a long prompt, when `prefill_next_use` is on. The plan let the layers that are done go first; the
prompts' order lets go what the rest of the step and the answer need least. The plan also reads the experts of layers 20 to 39 ahead while layers 0 to 19 run.

## Decision

- **The order** is the one of the prompts, `_prompt_order`. The plan's own order for the last chunk is gone.
- **The reading ahead** stays, `_experts_to_read_back`, chosen by the use in decode.
- **An expert read ahead for a later layer** takes a slot by the order for the layer that *runs*. `allocate_slots` has the argument `running` for this. Without it the
  running layer's own experts would be the first to go.
- **Only where the plan's layers fit:** the reading ahead starts if the slots can hold all experts of the layers that the plan serves: 7,680 on both shapes, against 10,240 slots on
  two Sparks and 5,640 on one. So one Spark behaves as without this merge.

The plan's branch also brings its fix for the shared expert's rows: `_run_stripped` waits for their second half before a sum that is not deferred to the exchange. That one acts
on every shape that runs a layer's experts in one wave.

## Why (simulated, no engine has run it)

Two Sparks, 10,240 slots, 13,500 rows in two chunks, from the routes recorded on one (`2026-12-28-prompt-victims/runs/two-rules.txt`):

| last chunk | experts waited for | read ahead | missing in each of the next 40 answer steps |
| --- | ---: | ---: | ---: |
| candidate-91 r12 | 1,758 | 0 | 58.5 |
| the plan's order and its reading ahead | 994 | 1,280 | 86.5 |
| the prompts' order alone | 1,510 | 0 | 58.7 |
| **the prompts' order and the reading ahead** | **964** | 1,280 | **59.7** |

One Spark, 5,114 slots (`runs/one-spark.txt`): 4,000 rows wait for 5,980 experts without reading ahead and for 5,940 with 1,200 experts read ahead. The reason, traced in the
simulation: layers 0 to 19 miss more than 4,000 experts themselves, so what was read early is evicted and read again. The 1,200 reads fetch 563 different experts, 339 of them are still there when
their layer runs, and it uses 99.

## Rule, written before any run

On two Sparks, one prompt at a time of 30,000, 60,000 and 120,000 tokens, with the plan on, without and with this merge: without, with, with, without. Kept if the prompts start
sooner in both boots with it, the answers after them are not slower, and all answers at temperature 0 are the same.

## Unit tests

`tests/kernels/moe/test_expert_pool_prefill_plan.py`:

- `test_the_last_chunk_reads_back_what_the_later_layers_lack`: what is read, how much, and when not;
- `test_the_running_layer_keeps_its_experts_while_a_later_ones_are_read`;
- `test_the_last_chunk_waits_for_fewer_experts_and_computes_the_same`: with a GPU, against the reference;
- `test_a_planned_prompt_reads_less_and_computes_the_same`: a pool that the plan's layers do not fit into, so nothing is read back.

## Cluster shapes

- **Acts on:** two Sparks, once `prefill_next_use` is on there. It is off in today's profile of two Sparks.
- **Measured on:** no shape.
- **To test on two Sparks:** the rule above. The plan's record explains from the source why the two nodes may hold different experts during a prompt.
- **On one Spark:** no reading ahead in the last chunk. To test: that prompts with a plan start as before, and with the fix for the shared expert's rows give the same answers.
- **On three and four Sparks:** all experts are in memory. Only the fix for the shared expert's rows could matter, where a layer runs in one wave.
