# Steps without a copied draft split their attention up to more rows

**Status: built on 29 December 2026, unit tests passed, no boot.** Base: `exp/2026-12-29-kernels-for-the-ring`, last merged at `6389ff79eaf`.

**One variable:** which attention kernel the indexed layers launch for steps of 24 rows on two Sparks and of 30 and 36 on three, when no request of the step continues a copied draft.

## Why

`exp/2026-12-29-attention-pair-for-candidate-91` timed the splitting kernel (`decode`) against the scanning one for every number of live rows, twice. Weighed by the live rows of recorded steps, `decode` gains in both runs, in us a layer on prose / code:

| Sparks | Rows | Gain | Of a step |
|---|---:|---|---|
| one, not built | 12 | +6.4 / +3.8 | 0.1 to 0.2% |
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
- **Memory of the extra graphs** (one on two Sparks, two on three) has to be measured. The attention's scratch grows by up to 3 MB where it is the largest user.

## Why one Spark is left out

The graphs there take about 20 MiB each (1.0 GiB for 52), the room of two expert slots. By `exp/2026-12-28-lend-kv-memory`, 96 more slots are worth 1.0% with one request and 2.7% with four, so two slots are worth about 0.02 and 0.06%.
The gain acts in steps of exactly 12 rows, that is with two requests: 0.1 to 0.2% there and nothing with one or four. One and four requests would lose. This is a calculation, no run.

## Tests

- `test_sparse_mla_plan_routes_right_sizes_head_block_and_decode_waves`: the kernel of every row count from 1 to 64 with and without the flag, for 64, 32, 24 and 16 heads.
- `test_model_state_cudagraph_specialization_with_lora_and_steering`: the cases, their sizes, the flag during capture, and which steps take the new graph.

Run on dgx2 in the r12 image on 29 December: at `caf320271ed` the attention's file and four files of the model and worker, 406 passed, 2 skipped; at `2d29c0da85c`, the last commit with code, the attention's file and the model state's, 149 passed, 1 skipped.

## Cluster shapes

| Shape | Acts at | Left |
|---|---|---|
| One Spark | nowhere, see above | nothing |
| Two Sparks | 24 rows: four requests | boot: steps that take it, memory of the graph, answers |
| Three Sparks | 30 and 36 rows: five and six requests. The rank with 16 heads keeps its kernels, its graphs are captured twice to stay in step with the others | the same |
| Four Sparks and more | nowhere: at 16 heads the plan splits up to 32 rows anyway | nothing |
| Other GPUs than 48 SMs | nowhere, not timed | |
