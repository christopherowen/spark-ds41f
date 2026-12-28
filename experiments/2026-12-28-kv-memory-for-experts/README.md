# KV memory for experts

Status: steps 1 and 3 measured with one boot each on 2026-12-28 (profile `shared`), step 2 closed by
simulation, step 4 written and unit tested but never run in an engine. See Conclusion.

- Base commit: `3110838d417` (candidate-91 r10), profile
  `experiments/2026-12-27-candidate-91/tp1-4k.json`, one Spark.
- One variable: how many blocks the KV pool of one Spark needs. The memory it no longer needs
  becomes expert slots.

## Question

The KV pool of one Spark has 12,076 blocks of 227,840 bytes (2.56 GiB). A request at the full
context of 1,048,576 tokens keeps 4,142 of them. The other 7,680 are window blocks of the two
prompt chunks in flight, and they are idle whenever no long prompt is being read. One expert slot
is about 17 MiB, or 78 blocks. `experiments/2026-12-28-lend-kv-memory` measured what more slots
give: 96 slots for good make decoding 0.7% (prose) and 1.4% (code) faster with one request, 2.3%
and 3.1% with four, and the first token comes 2 to 2.6% sooner.

How small can the pool be, for good or most of the time, without losing the full context or an
earlier conversation that can be continued today?

## Rules

- No request fails for lack of blocks that runs today. The full context stays.
- A conversation that can be continued from the cache today can still be continued without
  computing it again, from memory or from the drive. If it comes from the drive, its first token
  comes later by that read only, and that time is reported here.
- Answers at temperature 0 stay the same, byte for byte.
- The lowest available memory stays within the profile's floor.

## What counts as a gain

Any gain in decode speed or time to first token that shows in both boots with the change and costs
nothing elsewhere beyond the spread. There is no smallest gain.

## Where the 7,680 blocks go

A pool block holds 256 tokens of the compressed caches or 128 tokens of three layers' window
caches. The 43 window layers (20 encoder, 20 decoder, 3 drafter) make 15 groups, and each group
has its own blocks for every position of a chunk: 256 positions of a 32,768-token chunk, 15
groups, two chunks in flight.

A window row is needed

1. by its own layer while the chunk runs through that layer. Layers run one after the other, and so
   do chunks;
2. by the next chunk, but only the last 127 rows of a chunk;
3. by a later request that continues from here: one block of 128 rows for every 1,024 tokens
   (`prefix_cache_retention_interval`), and the rows before the prompt's end;
4. in the decoder and drafter groups, only from 128 rows before the prompt's end on.

So nearly every block of point 1 can be shared: all 15 groups can use the same block for the same
position, and the next chunk can use the same blocks again. What stays for each group is the end of
each chunk, the end of the prompt and the encoder's one block in eight.

| Blocks for a prompt at the full context | today | shared |
|---|---|---|
| Compressed caches | 4,096 | 4,096 |
| Window rows used while their layer runs | in the next line | 256 |
| Two chunks in flight, 15 groups | 7,680 | about 660 |

That is a pool of about 5,000 blocks instead of 12,076, or about 90 more expert slots, with no
lending at all. (Arithmetic, not a measurement.)

## Steps

1. Share the window blocks that only one layer at a time needs, and make the pool smaller.
2. Smaller window blocks (`--swa-block-size` 64 or 32): fewer groups, and less waste at the ends of
   short prompts and answers.
3. Keep the ends of prompts and answers on the drive as well, so that an evicted end costs a short
   read.
4. Lend the part of the pool that only a very long context needs, and take it back when one comes.

Each step is a separate change with its own runs.

### Step 2: smaller window blocks

- Question: a window block of 128 rows is kept whole for a tail of 127 rows that starts anywhere, so
  most tails take two blocks. With 64 or 32 rows a block holds 6 or 12 layers and a tail takes three
  or five, but there are fewer groups. Does the pool keep more ended conversations, or can it be
  smaller for the same number?
- One variable against step 1: `--swa-block-size`. Profiles `shared-64.json` and `shared-32.json`.
- Gain: more slots, or more conversations kept, with the same answers and no slower prompt.

### Step 3: ends of finished requests on the drive

- Question: a smaller pool evicts the ends of finished conversations sooner. An end is about 31
  blocks (7 MB). When a request finishes, its prompt's end and its answer's end are written to the
  drive through the KV offload that already stores whole blocks. How long does the first token of a
  returning conversation take from memory, from the drive with its exact end, and from the drive as
  today (from the last boundary of 1,024 tokens)?
- One variable against step 1: `SavedEnds` gets the drive as a second home. The scheduler asks for
  the read and passes the request over until the blocks are there.
- Gain: a returning conversation whose end was evicted starts sooner than today, and nothing else
  gets slower. The time that the read adds is reported next to the time from memory.

### Step 4: the blocks that only a long context needs are lent

- Question: after step 1 the pool has 5,040 blocks, and only a context near a million tokens, or
  several long ones, use more than a fifth of them. With `kv_memory_kept_bytes` the first 1,000
  keep their memory, and the memory of the other 4,040 (0.86 GiB) belongs to 52 more expert slots.
  It is lent in seven parts of 128 MiB, about eight slots each. The scheduler takes the next part
  when an allocation would fail without it, so a context of 400,000 tokens costs 15 slots and not
  all 52. The workers move the memory before the step runs, as they already do for the buffers of
  long prompts. 16 steps after the last request that held a block of a part it goes back.
- One variable against steps 1 and 3: `kv_memory_kept_bytes` with the 52 slots (`lent.json`).
- Gain: faster decoding between long requests; no later first token for a long prompt, and none
  of the long conversations lost (their blocks are on the drive by then).

`tests/v1/core/test_lent_blocks.py` runs the real KV manager against workers that empty the lent
blocks in every step for which the scheduler does not ask for them.

## What the smaller pool holds

While a long prompt is being filled, today's pool has 12,076 - 7,680 = 4,396 blocks for text. The
shared one has 5,040 - 883 = 4,157, and the full context needs 4,096 of them, in both cases for one
such request. What the smaller pool holds less of is ended conversations between long prompts,
and those are what step 3 keeps on the drive. `scripts/kv_capacity.py --shared-windows` computes
these figures for any recipe. (Arithmetic. The surveys below ran the full context.)

The change is not only for one Spark: every shape sizes its pool for two chunks in flight. For the
shapes of `config/cluster.json` the window blocks for the prompt being filled go from 4,320 to 352
on `tp4-ring` (0.84 GiB on each node), from 3,840 to 531 on `tp2-direct` (0.70 GiB) and from 3,600
to 719 on `tp3-triangle` (0.61 GiB). Nothing was run on those shapes.

## Commands

On the node, in the checkout, with the node held (`~/spark-hold.json`):

```bash
X=experiments/2026-12-28-kv-memory-for-experts
bash $X/arm.sh NAME PROFILE GROUPS OUTDIR            # one boot
WATCH=1 bash $X/arm.sh survey-full shared full ~/kvm-runs/1
bash $X/arms.sh OUTDIR GROUPS base shared shared base # several, one after the other
```

`keep.py` runs in the image, with the package's folder on `PYTHONPATH`. The profiles `base`,
`shared` and `lent` are for 4 KiB pages (`tp1-4k`), `tp1-base`, `tp1-shared` and `tp1-lent` for
64 KiB pages. They need `config/nodes-tp1.local.json` on the node.

## Simulation: which conversations each pool can continue

`keep.py`, the real KV cache manager without an engine. Of 60 next turns, how many go on from
memory / from the drive / must be computed again:

| Others in between | 20 | 60 | 120 | 250 |
|---|---|---|---|---|
| today, 12,076 blocks | 60/0/0 | 46/0/14 | 0/0/60 | 0/0/60 |
| shared, 5,040 | 60/0/0 | 0/0/60 | 0/0/60 | 0/0/60 |
| shared, 64-row blocks, 5,312 | 60/0/0 | 0/0/60 | 0/0/60 | 0/0/60 |
| shared, 32-row blocks, 5,792 | 60/0/0 | 4/0/56 | 0/0/60 | 0/0/60 |
| shared and ends on the drive, 5,040 | 60/0/0 | 0/46/14 | 0/6/54 | 0/0/60 |

| With a prompt of 100,000 tokens right before the next turn, others in between | 20 | 60 |
|---|---|---|
| today, 12,076 blocks | 2/0/58 | 0/0/60 |
| shared, 5,040 | 2/0/58 | 0/0/60 |
| shared and ends on the drive, 5,040 | 2/58/0 | 0/27/33 |

So the smaller pool alone would lose conversations (0 instead of 46 of 60). With the ends on the
drive none that goes on today is lost, and after a long prompt 58 of 60 go on that today are
computed again. What is still computed again has left the table of ends, which holds
`MAX_ENDS` entries.

Step 2 is closed without a boot. With 64 or 32 rows a block belongs to 6 or 12 layers, so the
blocks that layers share are larger and the full context needs 5,312 or 5,792 blocks instead of
5,040. They keep hardly more conversations. It would come back if the ends could not go to the
drive.

## Runs of 2026-12-28 on sp4 (4 KiB pages, kernel 7.0.0-1027)

One boot with the change and one without, one after the other. The access to the node ended before
the second pair, so there is no confidence interval yet. The figures are in `results/`.

| | base (12,076 blocks, 5,472 slots) | shared (5,040 blocks, 5,560 slots) | |
|---|---|---|---|
| Decode, 1 request, prose | 17.35 tok/s | 17.54 | +1.1% |
| Decode, 1 request, code | 20.91 | 21.26 | +1.7% |
| Decode, 4 requests, prose | 26.16 | 26.65 | +1.9% |
| Decode, 4 requests, code | 26.57 | 27.30 | +2.7% |
| First token, 1 request, prose / code | 1.860 / 1.619 s | 1.826 / 1.576 s | -1.8 / -2.7% |
| First token, 4 requests, prose / code | 4.033 / 4.159 s | 3.968 / 4.052 s | -1.6 / -2.6% |
| First token, 6,000 tokens | 11.14 s | 11.09 s | -0.4% |
| First token, 35,000 to 38,000 tokens | 21.46 s | 21.31 s | -0.7% |
| First token, 100,000 tokens and more | 45.80 s | 45.55 s | -0.5% |
| First token, 1,047,000 tokens | 358.1 s | 355.8 s | -0.6% |
| Next turn from memory, first token | 0.71 s | 0.67 s | -5% |
| Next turn after the 1,047,000 tokens, four conversations of 6,000 tokens | 4.50 s | 0.59 s | -87% |
| Next turn after them, two short questions | 4.93 s | 1.00 s | -80% |
| Decode after them, 1 request, prose / code | 18.15 / 22.55 | 18.39 / 22.62 | +1.3 / +0.3% |
| Lowest available memory | 2.95 GiB | 3.03 GiB | |

- `survey-shared`, an earlier boot of the change with the recorder of `kv_watch.patch` on: 17.43 and
  21.16 tok/s with one request, first token 1.822 and 1.576 s. So the gain with one request shows in
  both boots with the change, against one without.
- `survey-full`: a prompt of 1,047,000 tokens used 4,894 of the 5,039 blocks at most, no request was
  preempted, and its next turn came from memory (1,047,004 cached tokens, first token 1.22 s).
- Today a long prompt drops the ends of all other conversations. The next turn then goes on from
  the last whole block that the drive has, and the 189 to 377 tokens after it take 4 to 5 seconds here. A
  short question starts afresh. With the ends on the drive both go on from where they were.
- The survey boot stopped early in its last group: the prompt was longer than the context (error of
  the client, corrected).
- A second boot without the change was stopped while it started, to use its time for the comparison
  below. The first try of that one ended at once, because the stopped start still held the lock.
- 76 of the 78 answers are the same in both boots. The two others are next turns after the long
  prompt, where base goes on from 189 and 377 tokens before the end and the change from 13.

### The same next turn from memory, from the drive and without a cache

`same-1` (one boot of `shared`, group `same`): nine conversations, each opened twice with the same
answer under two cache salts. The next turn ran from memory for one, then three prompts of about
200,000 tokens took the pool, then it ran from the drive for the other, then a third time without any
cache.

| | first token | same answer as from memory (96 tokens) |
|---|---|---|
| From memory, seven of 850 to 5,800 tokens | 0.83 s | |
| From the drive | 0.74 s | 7 of 7 |
| Without a cache | 9.57 s | 4 of 7 |
| Two short questions (82 and 84 tokens), from memory | 0.89 s | |
| after the long prompts, computed again | 3.49 s | 2 of 2 |

- The rows that come back from the drive give the same answers as those in memory. An answer that
  is computed from another start can differ: 3 of 7 do without a cache. So the two
  answers above differ because base had to start elsewhere. That the base engine alone shows the
  same dependence on the start was not run.
- The two short questions were not read from the drive, for a read had to spare 128 tokens. Computing
  their 82 tokens again took 2.6 s longer than from memory. The limit is 16 tokens since
  `e9eecfcd3da`; that commit passed the unit tests and was not run in an engine.

## Unit tests

On sp4 in the image `spark-ds41f:exp-candidate-91-r6`, with the branch's package:

| Tests | Commit | Result |
|---|---|---|
| shared window blocks | `e9eecfcd3da` | 42 passed |
| saved ends, prefix restore and hits | `e9eecfcd3da` | 71 passed |
| ends on the drive | `e9eecfcd3da` | 28 passed |
| lent blocks, KV memory, prompt memory | `bfa1287b` | 24 passed (at `e9eecfcd3da` two failed on wrong expectations of the tests) |
| KV cache, offload, block zeroing | `53102506ad3` | 1,771 passed, 1 skipped |
| rest of the scheduler tests | `53102506ad3` | 1,934 passed |
| expert pool, cluster features | `53102506ad3` | 64 passed, 1 skipped |
| `tests/test_recipe.py` | `1f8d8483` | 68 passed, 2 failed because the image has no `git` |
| `tests/test_kv_capacity.py`, `test_undefined_globals.py` | `3311ff49d` | 11 passed |

In the first runs, at `d6e6210db24`, ten tests failed and two could not start. Most were errors of
the tests. One was the code's: short requests could keep the lent blocks busy after the long one had
ended (`8a14f8996a0`, and `53102506ad3` since then). At `53102506ad3`, the commit of the timed boot
`shared-1`, 40 tests of the shared blocks, 14 of the lent ones and 7 of the drive failed because
their stand-in for the engine's configuration lacked a field. The code under them did not change
until `e9eecfcd3da`.

## Conclusion

- The KV pool gives up 7,036 of its 12,076 blocks for good, 88 expert slots. With the ends of
  finished requests on the drive no conversation that goes on today is lost (simulation), and the
  full context still runs (engine).
- Decoding is 1.1 to 2.7% faster (0.3 to 1.3% right after the full context), the first token 0.4 to
  2.7% sooner, and the next turn after a very long prompt starts in 0.6 s instead of 4.5 s. This is one pair of boots, so it needs a second.
- Slower: the tokens behind the first one of a turn right after the long prompt. They take 2.95
  instead of 2.64 s for the conversations and 2.26 instead of 1.55 s for the short questions (table
  below). Base has just computed 189 to 377 tokens and with them read experts that the answer uses.
  The whole turn is still 3.2 to 3.6 seconds shorter. (Corrected 2026-12-28, 20:45 UTC: this said
  20.6 instead of 21.2 tok/s, and 20.4 instead of 21.4, which are averages over the turns before
  and after the long prompt.)
  The first token of two short questions took 1.526 instead of 1.514 s, within the spread.
- Each finished request writes its ends, about 7 MB, to the drive.
- Step 4 would give 52 more slots (140 in all) while no request needs more than about 1,000 blocks.
  It is off unless `kv_memory_kept_bytes` is set.

The whole returning turn of 64 tokens (`back` and `back-short`), first token + the others:

| | base | shared | whole turn |
|---|---|---|---|
| Four conversations of 6,000 tokens, everything in memory | 0.71 + 3.31 = 4.02 s | 0.67 + 3.16 = 3.83 s | -5% |
| The same after the 1,047,000 tokens | 4.50 + 2.64 = 7.15 s | 0.59 + 2.95 = 3.53 s | -51% |
| Two short questions, everything in memory | 0.92 + 4.33 = 5.25 s | 0.86 + 3.91 = 4.78 s | -9% |
| The same after the 1,047,000 tokens | 4.93 + 1.55 = 6.47 s | 0.99 + 2.26 = 3.26 s | -50% |

## Next

Steps 1 and 3 without step 4 are on `exp/2026-12-28-shared-kv-blocks`, on the day's one-Spark gains.

1. The second pair, `tp1-base` and `tp1-shared`, on a Spark with 64 KiB pages, 25 minutes a boot.
2. The first boot of `tp1-lent`, with the group `full`, to see the parts go and come back.
3. A larger table of ends. It holds `MAX_ENDS` entries, and that is why the simulation still computes
   14 of 60 next turns again after 60 others, and 54 after 120, although the drive has the room.
4. The same shared blocks on the other shapes, where they free 0.6 to 0.8 GiB on each node.
