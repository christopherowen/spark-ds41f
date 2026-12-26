# The drafter's experts on one Spark

Base commit: `b40f7011ef6` (`exp/2026-12-26-expert-read-options`), profile
`experiments/2026-12-26-expert-read-options/tp1.json`.

On `tp1` the pool holds 192 of the drafter's 384 experts. A draft step that needs one of the
others leaves it out and queues it for a later step, so the draft differs from the drafter's own.
The question: does a drafter with all its experts save more target steps than it costs?

Two arms, each with one variable against the base profile:

| Profile | Variable |
| --- | --- |
| `waits.json` | `expert_offload.dspark_waits`: the drafter reads a missing expert and waits for it. It then runs without a captured graph. |
| `all-in-memory.json` | `dspark_slots` 128 per layer: all 384 stay in memory, and the rest of the model has 192 fewer slots. |

The base is the recorded `final-f1` and `final-f2` runs of the 2026-12-26 read options. Same
client, prompts and node type.

The branch also turns on the pool's `[expert_pool_timing]` line, one every 256 decode steps, with
the drafter's misses and waits added to it.
