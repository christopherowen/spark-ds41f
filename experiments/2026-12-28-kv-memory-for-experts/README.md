# KV memory for experts

Status: started 2026-12-28. Nothing measured yet.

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
