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

## Results

One boot per arm, against the two recorded boots of the base. Decode in tok/s, reads in MB per
output token. All 32 answers of each arm are the same as the base's.

| | Base f1 / f2 | `waits` (sp8) | `all-in-memory` (sp7) |
| --- | ---: | ---: | ---: |
| prose, 1 stream | 16.84 / 16.77 | 16.71 | 16.60 |
| code, 1 stream | 21.61 / 21.51 | 21.47 | 21.14 |
| prose, 4 streams | 25.78 / 25.59 | 25.54 | 24.42 |
| code, 4 streams | 24.88 / 24.54 | 24.81 | 23.98 |
| tokens per step, prose, 1 stream | 1.96 / 1.96 | 1.97 | 1.95 |
| tokens per step, code, 1 stream | 3.55 / 3.55 | 3.57 | 3.54 |
| reads, prose, 1 stream | 536 / 536 | 532 | 549 |
| reads, code, 4 streams | 530 / 538 | 529 | 548 |

- The drafter rarely misses. At one stream it needs 23 experts per step and 0.2 of them are not in
  memory; at four streams 1.4 of 53 (`runs/waits-w1.timing.txt`).
- Waiting for those changes nothing that can be measured.
- Keeping all 384 takes 192 slots from the rest of the model, which then reads 1 to 6% more.

A first boot of `waits` at `e5dce5d2902` stopped at startup: the drafter's graph was still captured,
which the waiting path does not allow. `2400d0aefc6` fixed that. The second boot of each arm was
not run, because the first ones left no gain to confirm.

## Conclusion

Reject both. 64 slots per draft layer without waiting stay. `dspark_waits` does not go into the
profile or the code; the timing line does.

Commands: `bin/spark --cluster-config experiments/2026-12-26-drafter-experts/<arm>.json cluster start
--apply --replace --change-shape --empty-kv-cache --unqualified-shape`, then `client.py` of the read
options with `ONLY='warm|prose-c1|code-c1|prose-c4|code-c4'`, at `2400d0aefc6` for `waits` and
`e5dce5d2902` for `all-in-memory`.
