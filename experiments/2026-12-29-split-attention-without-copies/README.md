# Steps without a copied draft split their attention up to more rows

**Status: built on 29 December 2026. Unit tests not run yet, no boot.** Base commit: `0693e83bc79` (`exp/2026-12-29-kernels-for-the-ring`).

**One variable:** which attention kernel the indexed layers launch for steps of 12 rows on one Spark, 24 on two, 30 and 36 on three, when no request of the step continues a copied draft.

## Why

`exp/2026-12-29-attention-pair-for-candidate-91` timed the splitting kernel (`decode`) against the scanning one for every number of live rows, twice. Weighed by the live rows of recorded steps, `decode` gains in both runs, in us a layer on prose / code:

| Sparks | Rows | Gain | Of a step |
|---|---:|---|---|
| one | 12 | +6.4 / +3.8 | 0.1 to 0.2% |
| two | 24 | +8.9 / +7.3 | 0.5 to 0.6% |
| three | 30 | +11.5 / +8.2 | 0.6 to 1.3% |
| three | 36 | +10.1 / +6.0 | 0.6 to 1.3% |

It loses where every row is live, by up to 15 us a layer on one Spark, 21 on two and 11 to 22 on three. Copied text is live in nearly every row, so a plain higher limit would slow it down.

## Change

The host knows before a step which requests continue a copied draft: they have more rows than the drafter's drafts give (`num_uniform_spec_tokens` + 1). A graph fixes its kernels when it is captured, so such steps need a graph of their own. The model state already keeps
several graphs for one size (`cudagraph_capture_cases`, for lite and ultra); this adds one more case at the row counts above. While it is captured, `SparseMlaV41Plan.drafted_step` lets the plan take `decode` there. No change in vLLM, no setting.

A step takes the new graph only if all of this holds: no lite, ultra or steered request, no prompt rows, exactly the rows of a captured graph and no more requests than it holds, no request with more rows than the drafter gives, and no draft left out by the
adaptive verification (what is left then is likelier to be live). Every other step runs the graph it ran before.

All ways write the same bytes: the plan's kernels share one arithmetic.

## What stays open

- **A step of the drafter's drafts in which every row is live still loses the amounts above.** The host cannot see it, the device drops rows after the launch. The gains in the table are means that include such steps, and also copied ones, which no longer count.
- **How often it acts is not known.** With several requests the adaptive verification may leave drafts out on the host; such steps keep the old graph. A boot has to count the steps.
- **Memory of the extra graphs** (one on one and two Sparks, two on three) has to be measured: on one Spark it costs expert slots. The mean there is about 20 MiB a graph. The attention's scratch grows by up to 3 MB where it is the largest user.

## Tests

- `test_sparse_mla_plan_routes_right_sizes_head_block_and_decode_waves`: the kernel of every row count from 1 to 64 with and without the flag, for 64, 32, 24 and 16 heads.
- `test_model_state_cudagraph_specialization_with_lora_and_steering`: the cases, their sizes, the flag during capture, and which steps take the new graph.

## Cluster shapes

| Shape | Acts at | Left |
|---|---|---|
| One Spark | 12 rows: two requests | boot: steps that take it, memory of the graph, answers |
| Two Sparks | 24 rows: four requests | the same |
| Three Sparks | 30 and 36 rows: five and six requests. The rank with 16 heads keeps its kernels, its graphs are captured twice to stay in step with the others | the same |
| Four Sparks and more | nowhere: at 16 heads the plan splits up to 32 rows anyway | nothing |
| Other GPUs than 48 SMs | nowhere, not timed | |
