# Constrained requests on the fast sampling path

Base commit: `01a738b523c`, image `spark-ds41f:exp-vllm-0-36-0-r7`
(`experiments/2026-12-26-vllm-0.36.0-r7`).

## Hypothesis

A request with a constraint (a grammar, `top_p`, `top_k`, `min_p`) takes its step off the path that
draws from each rank's vocabulary shard, and this costs time worth removing. Drawing first and
doing the full-vocabulary work only for the rows whose token the constraint refuses would remove it.

The first half was measured before anything was built. The second half was then changed for grammars:
a grammar can mask each rank's shard before the draw, so no row has to be drawn again.

## Intended delta

`packages/spark_ds41/spark_ds41/runner/mixin.py` only: with more than one rank, a step with a grammar
masks this rank's shard of the logits with this rank's words of the bitmask and stays on the shard
paths. There is no switch. The arms of the A/B differ by one mounted file (`mixin.py` of this branch
over the image's, which equals the base commit's).

## What each constraint costs on the base

Sampling is the GPU time of the head's sampling call; a step is the time between two of them. Only
steps that decode every stream, with no prefill in the batch, count. Both arms of a pair send the
same prompts, lengths and seeds in the same boot. The table is the constrained arm minus the
unconstrained one, in ms: sampling, step.

| | base boot 1 | base boot 2 |
| --- | ---: | ---: |
| one Spark, 1 stream, `greedy-any` | +1.10, +8.1 | +1.11, -11.3 |
| one Spark, 1 stream, `greedy-json-schema` | +1.09, +6.0 | +1.11, +5.9 |
| one Spark, 4 streams, `greedy-json-schema` | +1.22, -6.9 | +1.16, +1.6 |
| four Sparks, 1 stream, `greedy-any` | +0.51, +1.1 | +0.52, +0.3 |
| 1 stream, `greedy-json-schema` | +0.52, +1.2 | +0.53, +1.0 |
| 1 stream, `sampled-top-p-0.95` | +0.49, -0.1 | +0.50, +0.5 |
| 8 streams, `greedy-any` | +0.97, +0.6 | +0.98, +0.8 |
| 8 streams, `greedy-one-any` | +0.95, -0.1 | +0.94, -0.3 |
| 8 streams, `greedy-json-schema` | +2.00, +3.3 | +1.93, +3.9 |
| 8 streams, `sampled-json-schema` | +2.01, +3.1 | +2.05, +2.9 |
| 8 streams, `sampled-top-p-0.95` | +1.16, -2.3 | +1.19, -0.1 |
| 8 streams, `sampled-top-k-40` | +1.08, -0.9 | +1.09, +0.2 |
| 8 streams, `sampled-min-p-0.05` | +1.05, -0.6 | +1.04, +0.4 |
| 8 streams, `sampled-one-top-p` | +0.68, +0.5 | +0.67, +1.0 |
| 32 streams, `greedy-any` | +16.15, +16.3 | +16.11, +14.9 |
| 32 streams, `greedy-one-any` | +3.07, +2.3 | +3.03, +0.9 |
| 32 streams, `greedy-json-schema` | +14.49, +17.0 | +14.50, +19.2 |
| 32 streams, `sampled-json-schema` | +12.93, +17.6 | +12.77, +18.3 |
| 32 streams, `sampled-top-p-0.95` | +3.63, -8.3 | +3.67, -5.0 |
| 32 streams, `sampled-one-top-p` | +0.49, +3.1 | +0.48, +1.1 |

Every arm and boot is in `runs/<boot>.txt` and `.json`; `pairs.py` prints all pairs.
The raw rounds, probe records and logs (8 MB) are on `sp5`,
`~/spark-lab/agents/redraw-refused-tokens/raw.tar.xz`.

- `any` is a grammar that allows any text, so its replies equal the unconstrained ones token for
  token and the pair differs by the constraint's work alone. `json-schema` is compared with the same
  prompt without the schema. `one` constrains only the first stream.
- On one Spark a constraint adds about 1.1 ms of sampling to a step of 110 to 145 ms, less than the
  step varies by.
- On four Sparks it adds 0.5 ms of sampling with one stream and 1 to 2 ms with eight. With a JSON
  schema on all eight streams the step is 3 to 4 ms longer (4%).
- With 32 streams one grammar adds 3 ms of sampling. 32 schemas add 13 to 15 ms of sampling, and the
  step is 17 to 19 ms longer (12%).
- `top_p`, `top_k` and `min_p` add 1.0 to 1.2 ms of sampling at eight streams and 3.3 to 3.7 ms at
  32. The step does not show it. Most of their replies differ from the unconstrained ones, so their
  steps carry other drafts.
- A single `top_p` in a batch already leaves the other requests on the shard path and costs 0.5 to
  0.7 ms of sampling.
- A step with a grammar also waits until the reply before it is processed before it samples, and
  brings the drafts to the host. That is part of the step's cost and is not touched here.
- The step times of sampled prose at 32 streams are not a safe measure: `sampled` and
  `sampled-one-top-p`, which the change does not touch, read 3 and 9 ms lower on the candidate's
  boots at the same tok/s. The JSON arms hold still (under 1 ms).

### Where the time of 32 schemas goes

Not in the gather or the mask. The mask kernel takes 0.3 ms at 192 rows. The head of the engine sends
every rank every constrained row of the bitmask, 16 KB each, over the management network: about 191
rows, 3.1 MB, to three nodes in a step. At the 2.5 Gb/s of the head here that is 30 ms on the wire.
The first rank to reach the first collective waits for the last mask. Medians, greedy arms
(`runs/tp4-by-rank.txt`; the nodes' clocks agree to 1 to 3 ms):

| 32 streams | head's sampling, ms | the other ranks' | they start after the head, ms |
| --- | ---: | ---: | ---: |
| no grammar, base | 1.6 | 1.6 | 2 to 4 |
| one grammar, base | 4.0 | 4.0 | 2 to 5 |
| 32 schemas, base | 15.8 | 6.5 to 13.5 | 20 to 28 |
| 32 schemas, shard mask | 11.4 | 2.1 to 6.9 | 18 to 27 |

Of the 191 rows of a step 19 are distinct, and 0.3 or fewer were not sent before (`tp4-refuse32`).
Sending each distinct row once, and later only its name, would take nearly all of it off the network.
That is a separate change and is not built here. The management network of the nodes that serve
production was not looked at, so the wait there is unknown.

### How often a draw is refused

The unconstrained draw of each verified token, checked against the constraint:

| | tokens refused | steps with a refusal |
| --- | ---: | ---: |
| JSON schema, 1 stream, one Spark | 0 of 766 | 0 of 191 |
| JSON schema, 8 streams | 0 of 3,558 | 0 of 110 |
| JSON schema, 32 streams | 0 of 13,177 | 0 of 108 |
| `top_k=40`, 8 and 32 streams | 0 of 8,521 | 0 of 217 |
| `top_p=0.95`, 1 stream, one Spark | 5 of 385 | 5 of 178 |
| `top_p=0.95`, 8 streams | 16 of 1,633 | 16 of 91 |
| `top_p=0.95`, 32 streams | 59 of 6,250 | 46 of 106 |
| `min_p=0.05`, 1 stream, one Spark | 5 of 383 | 5 of 193 |
| `min_p=0.05`, 8 streams | 24 of 1,683 | 24 of 94 |
| `min_p=0.05`, 32 streams | 81 of 6,620 | 54 of 111 |

The JSON prompts ask in words for what the schema demands. Prompts that do not would be refused more
often.

## Exactness

A redraw after a refusal, or a mask on a shard, gives the token of the old path only where a token's
noise depends on nothing but the seed, the position and the token's id. Path by path, from the code:

| path | noise | same token |
| --- | --- | --- |
| greedy | none; ties go to the lowest id, within a shard and between ranks | yes |
| seeded | Philox keyed by seed, position and global token id; the largest `logit / T + noise` wins | yes |
| unseeded | the same; the request gets a seed of its own when it is added | yes |
| coupled verification | the draft is kept only if it equals the target's own draw | yes |
| one uniform over the cumulative distribution (FlashInfer) | not keyed by token | no; off wherever the sink detector is on, which is every shape |
| block verification without shared noise | accepts with a uniform, then draws afresh | no; left on the old path |

A bitmask clears single tokens, so clearing them on the shards and drawing over the shards is the
draw over the masked vocabulary. There is no refusal to detect, no second draw, no wait for the host
and no collective whose size depends on the data. The order stays that of the old path: the mask
comes first, before bias, penalties, bad words, the thinking budget and the temperature. The sink
detector's alternates also come from the masked logits, as before.

### Covered

Greedy and coupled verification, steps without drafts, and mixed batches in which another request
has `top_p`, `top_k`, `min_p` or a penalty (the existing split). Any number of the requests may have
a grammar.

### Left on the old path

- **One rank.** There is no gather to save, and masking the "shard" was 0.1 to 0.2 ms slower than
  the old path on both boots.
- **A batch in which most rows belong to requests with `top_p`, `top_k` or `min_p`.** Whether a drawn
  token is allowed can be decided from the count, the mass or the maximum above it, summed over the
  shards. But the detector's three alternates have to be allowed too, and with `top_p` or `min_p` one
  of them often is not, so a request's last row would be redrawn at many steps; how many was not
  measured. A draft refused in the middle also cuts the block. The step time shows nothing to win.
  Not built.
- **Block verification without shared noise**, as above.
- **Log-probabilities, and `min_tokens` with a grammar.** They need the full vocabulary for other
  reasons (`min_tokens` restores a row whose tokens are all masked).
- **`masked_token_ids`, and a shard that does not start on a bitmask word.** The padded shard is
  32,320 wide on four ranks and 43,136 on three, both multiples of 32 (by arithmetic from the
  vocabulary and its padding).

## Quality and safety gates

- Replies equal the base's token for token in every arm. A new unit test compares each step with the
  old path and with each row's own masked draw: refusals at the first token and inside a draft, sunk
  drafts, dead rows, one to three allowed tokens, ties over a shard border, mixed batches.
- No request may fail.

## Workloads

`load.py`: fixed prompts, seeds and lengths, end-of-sequence ignored. Four Sparks (`sp5` to `sp8`,
4 KiB pages, kernel 7.0.0-1027, driver 580.196.07, switched), 256 tokens at 1, 8 and 32 streams, two
rounds a boot (three at 1 and 8 streams on `tp4-boot1`). One Spark (`sp5`), 192 tokens at 1 and 4
streams, two rounds a boot (three and one on `tp1-boot1`). Every boot after the first two begins with
a short warm-up of the same arms. The base boots ran more arms than the candidate's.

```
bin/spark --cluster-config experiments/2026-12-27-redraw-refused-tokens/<profile>.json cluster start --replace --change-shape --empty-kv-cache --apply
python3 load.py http://127.0.0.1:8000 <boot>.jsonl --label <boot> --streams 1,8,32 --rounds 2 --tokens 256 --arms <arms>
python3 analyze.py <boot>.jsonl <boot>.probe.jsonl --json runs/<boot>.json
python3 pairs.py runs/<boot>.json...
python3 same_tokens.py <base boot>.jsonl <candidate boot>.jsonl
```

`probe/` times the sampling call with GPU events and is mounted in both arms. Profiles:
`tp1-probe.json` and `tp4-probe.json` (base), `tp1-shard-mask.json` and `tp4-shard-mask.json`.
`mask_cost.py` times the mask kernel alone.

## Acceptance criteria

Same tokens, and with a grammar on four Sparks less step time on both candidate boots than on either
base boot, with the unconstrained arms within the spread of the base. A shape that gains nothing
keeps the old path.

## Result

Four Sparks, two boots each, in ms: base boots 1 and 2, candidate boots 1 and 2. The last column is
the difference of the means.

| | sampling, base | sampling, mask | step, base | step, mask | step |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 stream, `greedy` (unchanged path) | 0.88, 0.88 | 0.89, 0.88 | 28.16, 28.44 | 28.12, 28.03 | -0.2 |
| 1 stream, `greedy-any` | 1.40, 1.40 | 1.30, 1.28 | 29.29, 28.76 | 28.01, 28.37 | -0.8 |
| 1 stream, `greedy-json-schema` | 1.41, 1.42 | 1.34, 1.31 | 32.00, 31.46 | 30.70, 30.53 | -1.1 |
| 8 streams, `greedy-json` (unchanged) | 1.02, 1.03 | 1.02, 1.02 | 86.14, 84.87 | 85.20, 84.62 | -0.6 |
| 8 streams, `greedy-json-schema` | 3.02, 2.95 | 1.56, 1.52 | 89.45, 88.73 | 86.41, 86.33 | -2.7 |
| 8 streams, `sampled-json` (unchanged) | 1.09, 1.09 | 1.08, 1.08 | 87.63, 88.43 | 88.56, 87.44 | 0.0 |
| 8 streams, `sampled-json-schema` | 3.10, 3.14 | 1.60, 1.57 | 90.74, 91.33 | 88.93, 88.86 | -2.1 |
| 8 streams, `greedy-one-any` | 1.91, 1.90 | 1.40, 1.41 | 78.87, 78.41 | 77.12, 77.75 | -1.2 |
| 32 streams, `greedy` (unchanged) | 1.21, 1.22 | 1.22, 1.22 | 147.13, 147.48 | 146.25, 146.95 | -0.7 |
| 32 streams, `greedy-one-any` | 4.29, 4.25 | 1.59, 1.57 | 149.40, 148.43 | 145.73, 144.86 | -3.6 |
| 32 streams, `greedy-json` (unchanged) | 1.68, 1.67 | 1.67, 1.69 | 149.83, 147.51 | 148.53, 148.30 | -0.3 |
| 32 streams, `greedy-json-schema` | 16.17, 16.17 | 11.66, 11.47 | 166.83, 166.67 | 161.94, 161.99 | -4.8 |
| 32 streams, `sampled-json` (unchanged) | 1.83, 1.83 | 1.84, 1.84 | 153.58, 152.74 | 152.52, 152.35 | -0.7 |
| 32 streams, `sampled-json-schema` | 14.76, 14.60 | 10.68, 9.86 | 171.17, 171.03 | 165.71, 165.87 | -5.3 |

- With a schema on every request a step is 2 to 3 ms shorter at eight streams (2 to 3%) and 5 ms at
  32 (3%). In every grammar arm at 8 and 32 streams both candidate boots are below both base boots.
- The unchanged arms also read up to 1 ms lower on the candidate's boots at one and eight streams.
  Against them the gain with eight schemas is 2.1 ms, and at one stream it is within the noise.
- One grammar among 32 requests now costs 0.4 ms of sampling, not 3.1.
- tok/s, base then candidate: 32 greedy schemas 634, 637 then 658, 657 (+3.5%); 32 sampled ones 632,
  634 then 643, 650 (+2.2%); eight greedy ones 323, 334 then 338, 342, while the arm without a schema
  read 346, 354 then 355, 358; eight sampled ones 337, 332 then 335, 331. At eight streams the gain
  does not stand out in tok/s.
- What is left with 32 schemas is mostly the wait for the masks above.
- One Spark with the shard mask forced (`tp1-mask-b1`, `-b2`): 4.52 to 4.58 ms of sampling with a
  grammar at one stream, 4.41 to 4.46 on the base. The final code keeps the old path there.
- Same tokens: on four Sparks the 896 replies that a base boot and a candidate boot share are equal,
  for both pairs of boots, and so are the 48 and 80 on one Spark (hashes in `runs/replies.json`). No
  request failed.

The candidate's boots on four Sparks ran `13035d8614c` and `8271e54d888`, whose `mixin.py` is the
same. The final code adds only the check for more than one rank and was not booted on four Sparks.
One boot of it on one Spark (`tp1-final`, `da489945061`, one round) takes the old path, samples in
4.43 to 4.45 ms with a grammar at one stream, and gives the base's 30 replies.

## Tests

On `sp6`, in the image with this branch's `mixin.py` over it:

- `tests/v1/worker`, `tests/v1/structured_output` and `tests/test_lite.py`: 3,546 passed, 4 skipped.
  This was before the check for more than one rank.
- With the check: `test_gpu_shard_grammar.py` (new) 50 passed; `test_gpu_sampler_extensions.py`,
  `gpu/test_greedy_verification.py`, `test_gpu_tilelang_structured.py`, `test_gpu_sink.py`,
  `test_dead_rows.py`, `test_worker_and_cudagraph_seams.py`, `structured_output` and `test_lite.py`
  284 passed, 3 skipped.
- `bin/spark doctor`: configuration OK.

Not run: two and three Sparks, the ring, the 64 KiB kernel, tool calls with `strict`, and
regular-expression and choice constraints (they reach the sampler as the same bitmask).
