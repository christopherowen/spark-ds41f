# Shared window blocks, and the ends of finished requests on the drive

- **Date:** 2026-12-28
- **Status:** measured on one Spark, two boots each with 64 KiB pages: +0.7 to +2.6% decode, first tokens 1 to 2% sooner, a chat that returns after a full prompt 54% sooner, no answer changed by it.
  The test on the ring is written and has not run
- **Base commit:** `f952a8872d0` (`exp/2026-12-28-one-spark-gains-no-memory`: candidate-91 r13 with the day's decode gains, without the freed memory). `exp/2026-12-28-shared-kv-blocks` has the
  same ten commits on `22cf6915478`, which also has the freed memory
- **One variable:** how many blocks the KV pool of one Spark needs. The change is only complete with both parts, since a small pool alone loses conversations. What the pool gives up becomes expert slots.

These are the two measured steps of `exp/2026-12-28-kv-memory-for-experts`, whose record has the plan, the closed step (smaller window blocks) and the step
that has not run in an engine (lending blocks to the experts, not part of this branch).

## The change

1. **Shared window blocks** (`model/shared_window.py`). Every group of window layers had its own blocks for every position of a prompt chunk, for two chunks: 7,680 of the pool's 12,076
   blocks on one Spark. A window row is read by its own layer while the chunk runs through it, and later only by the next chunk (its last 127 rows), by a request that continues from here
   (one block for every retention interval, and the rows before the prompt's end). Layers run one after the other, so all groups take turns with one set of blocks for the chunk, and the
   next chunk uses it again. A full context of 1,048,576 tokens then runs in 5,040 blocks. The other 7,036 (1.49 GiB) are 88 more expert slots.
2. **Ends on the drive** (`kv_offload/ends.py`, `kv_offload/end_transfers.py`, `model/saved_ends.py`). The last, partly filled blocks of a prompt and its answer, and everything of a short
   question, existed in memory only. When a request finishes they are written to the KV offload's file, about 7 MB, and come back when the conversation goes on. A read happens if it
   spares at least 16 tokens.

On more Sparks the same code runs. Their pools stay as large as they are, and more of them is free for conversations while a prompt is read (arithmetic, `scripts/kv_capacity.py --shared-windows`):

| Shape | Window blocks for the prompt being read, before / now | Free for others, on each node |
|---|---|---|
| `tp4-ring` | 4,320 / 352 | 0.84 GiB |
| `tp2-direct` | 3,840 / 531 | 0.70 GiB |
| `tp3-triangle` | 3,600 / 719 | 0.61 GiB |

## What counts as a gain

Any gain in decode speed or time to first token that shows in both boots with the change against both without, and costs nothing elsewhere beyond the spread. There is no smallest gain.
No request may fail that runs today, a conversation that goes on from the cache today must still do so, answers at temperature 0 stay the same byte for byte, and the lowest available
memory stays within the profile's floor.

## Which conversations go on (a simulation)

`keep.py` of `exp/2026-12-28-kv-memory-for-experts`: the real KV cache manager without an engine. Of 60 next turns, how many go on from memory / from the drive / are computed again:

| Others in between | 20 | 60 | 120 | 250 |
|---|---|---|---|---|
| before, 12,076 blocks | 60/0/0 | 46/0/14 | 0/0/60 | 0/0/60 |
| shared blocks alone, 5,040 | 60/0/0 | 0/0/60 | 0/0/60 | 0/0/60 |
| shared blocks and ends on the drive, 5,040 | 60/0/0 | 0/46/14 | 0/6/54 | 0/0/60 |

| With a prompt of 100,000 tokens right before the next turn, others in between | 20 | 60 |
|---|---|---|
| before | 2/0/58 | 0/0/60 |
| shared blocks and ends on the drive | 2/58/0 | 0/27/33 |

What is still computed again has left the table of ends, which holds `MAX_ENDS` entries.

## First pair: one Spark, 4 KiB pages, on candidate-91 r10

One boot with the change and one without on sp4, 5,472 and 5,560 slots, code of `53102506ad3` with lending off (`results/sp4`). No confidence interval. A read from the drive had to spare
128 tokens then; 16 has not run in an engine.

| | before | with the change | |
|---|---|---|---|
| Decode, 1 request, prose / code | 17.35 / 20.91 tok/s | 17.54 / 21.26 | +1.1 / +1.7% |
| Decode, 4 requests, prose / code | 26.16 / 26.57 | 26.65 / 27.30 | +1.9 / +2.7% |
| First token, 1 request, prose / code | 1.860 / 1.619 s | 1.826 / 1.576 s | -1.8 / -2.7% |
| First token, 4 requests, prose / code | 4.033 / 4.159 s | 3.968 / 4.052 s | -1.6 / -2.6% |
| First token, 6,000 to 1,047,000 tokens | 11.14 to 358.1 s | 11.09 to 355.8 s | -0.4 to -0.7% |
| Lowest available memory | 2.95 GiB | 3.03 GiB | |

The whole returning turn, first token + the other 63 tokens:

| | before | with the change | |
|---|---|---|---|
| Four conversations of 6,000 tokens, everything in memory | 0.71 + 3.31 = 4.02 s | 0.67 + 3.16 = 3.83 s | -5% |
| The same after the prompt of 1,047,000 tokens | 4.50 + 2.64 = 7.15 s | 0.59 + 2.95 = 3.53 s | -51% |
| Two short questions, everything in memory | 0.92 + 4.33 = 5.25 s | 0.86 + 3.91 = 4.78 s | -9% |
| The same after the long prompt | 4.93 + 1.55 = 6.47 s | 0.99 + 2.26 = 3.26 s | -50% |

Slower: after the long prompt the tokens behind the first one take 0.31 s longer, 12% (0.71 s, 46%, for the short questions). Without the change the engine has just computed 189 to 377 tokens again and with them
read experts that the answer uses.

76 of the 78 answers are the same. The two others are next turns after the long prompt, where the engine goes on from 189 and 377 tokens before the end without the change and from 13 with it.
In a third boot (`results/sp4/same-1`) the same next turn gave the same answer from memory and from the drive in 7 of 7 conversations, and another one without any cache in 3 of the 7.

## Runs with 64 KiB pages, written before the first one

`node.sh` on dgx2, image of candidate-91 r12 with each arm's `spark_ds41` mounted over it. Four boots in the order without, with, with, without (`base-1`, `shared-1`, `shared-2`, `base-2`), at most
80 minutes with the unit tests. Without the change 5,640 slots, the number of candidate-91's own profile, 526 of them for prompts; with it 5,728 and a pool of 5,040 blocks.

- All four: one and four requests, chats, short questions, prompts of 30,000 and 100,000 tokens, next turns.
- `base-1` and `shared-1` also run the prompt of 1,047,000 tokens with the next turns after it. `base-2` and `shared-2` run the same next turns without it. So the answers of `base-1` and `base-2`
  show whether an answer depends on where the engine starts without any part of this change.
- At the end of all four a new prompt of 100,000 tokens takes the blocks in memory, and every next turn of a chat is sent once more as it was. Its answer must be the same as the first time; each is
  counted. On this kernel the GPU may read wrong words from memory that CUDA did not allocate, and conversations travel to the drive and back through such memory.
- All four also run seven next turns from memory and once more without a cache: the check of `same-1`. (Planned for `base-2` only. A line missing in `client.py` made it part of `again` in the first three, and
  `base-2` was given it too, so all four are alike.)
- Two of the short questions go on for the first time after the long prompt, from about 80 tokens. That is the read of an end that spares 16 tokens or more.
- `compare.py` gives each group's boots side by side and every returning turn as a whole.
- All four start with `PYTHONPROFILEIMPORTTIME=1`, which logs every import, to see what the first requests import (`exp/2026-12-28-drive-save-imports`).

### Written after `base-1` and before the results of `shared-1` (dgx2, 22:58 UTC)

In `base-1`, without the change, 10 of 22 next turns differ the second time. All 10 are turns of chats that came back from the drive in the meantime: the drive had their blocks only up to a multiple
of 256 tokens, and up to 322 tokens after that, which decoding had computed the first time, were computed again as a prompt. Of 16 such turns 6 have the same answer. The other 6 of the 22 used the same blocks both times, and all 6 have
the same answer. So these differences come from what was computed again, not from wrong words, if this is right:

- With the change the drive gives back the exact end of a conversation. Nothing is computed again, and the second answers of `shared-1` and `shared-2` have to be the same, all 22 and all 18.
- `base-2` has to show the same kind of difference as `base-1`.

A different answer in a boot with the change, where the number of cached tokens is the same both times, would be a fault to look for.

## Four boots with 64 KiB pages

dgx2, 2026-12-28 22:36 to 23:57 UTC, `7.0.0-1027-nvidia-64k`, code `f952a8872d0` without and `eca1c296bc8` with the change (`results/dgx2`; `compare.txt` has every group). The drive did not throttle in any boot.
Each column is one boot; they ran in the order 1, 3, 4, 2.

| | without | | with | | |
|---|---:|---:|---:|---:|---:|
| Decode, 1 request, prose, tok/s | 19.33 | 19.33 | 19.46 | 19.47 | +0.7% |
| Decode, 1 request, code | 23.55 | 23.52 | 23.81 | 23.84 | +1.2% |
| Decode, 4 requests, prose | 28.97 | 28.67 | 29.55 | 29.59 | +2.6% |
| Decode, 4 requests, code | 29.17 | 28.96 | 29.63 | 29.55 | +1.8% |
| Decode in next turns of chats | 22.38 | 22.33 | 22.75 | 22.80 | +1.9% |
| First token, 1 request, prose, s | 1.810 | 1.808 | 1.779 | 1.780 | -1.6% |
| First token, 1 request, code | 1.578 | 1.572 | 1.542 | 1.544 | -2.0% |
| First token, 4 requests, prose | 3.970 | 3.975 | 3.896 | 3.915 | -1.7% |
| First token, 4 requests, code | 4.053 | 4.123 | 4.053 | 4.074 | within the spread |
| First token, chats of 6,000 tokens | 10.96 | 10.96 | 10.89 | 10.92 | -0.5% |
| First token, 120,000 characters | 20.39 | 20.43 | 20.21 | 20.25 | -0.9% |
| First token, 400,000 characters | 40.99 | 41.09 | 40.65 | 40.53 | -1.1% |
| First token, 1,046,941 tokens | 319.6 | | 316.1 | | -1.1%, one boot each |
| Lowest available memory while serving, GiB | 2.33 | 2.72 | 2.35 | 2.87 | |
| Lowest available memory while starting, GiB | 3.58 | 3.78 | 3.62 | 3.79 | |

The decode rate behind the two long prompts and the first token of four code requests are within the spread. No group is slower in both boots with the change.

**The whole returning turn**, first token + the other 63 tokens, mean:

| | without | with |
|---|---|---|
| Four chats, everything in memory (two boots each) | 0.67 + 2.85 = 3.52 s | 0.66 + 2.79 = 3.45 s |
| The same after the prompt of 1,046,941 tokens (one boot each) | 4.45 + 2.36 = 6.81 s | 0.56 + 2.54 = 3.10 s |
| Two short questions after it | 4.81 + 1.34 = 6.15 s | 0.94 + 2.12 = 3.05 s |
| Two short questions that go on for the first time after it | 3.90 + 2.59 = 6.49 s | 0.82 + 2.90 = 3.72 s |

**Are the 63 tokens behind the first one slower with the change?** Beside `base-1` they take 0.2 to 0.8 s longer in the last three rows. The boots without a full prompt show that nothing is lost there:

| The same 8 turns, s for the 63 tokens, mean | after a full prompt | without one |
|---|---:|---:|
| without the change | 2.16 (`base-1`) | 2.64 (`base-2`) |
| with the change | 2.52 (`shared-1`) | 2.61 (`shared-2`) |

With the change they are as fast after the full prompt as if there had been none, every single turn within 0.02 s or faster. All expert slots were back ("stay without memory" does not appear in its log). `base-1` is faster than normal because it has
just computed the last 179 to 377 tokens again. That reads 27 to 48 GB more a turn (64 to 78 GB beside 29 to 39), all of it before the first token, and some of those experts serve the answer too. It pays 2.9 to 4.5 s for them and saves 0.0 to 1.0 s.

**Written to the drive:** 4.0 and 4.8 GB with the full prompt, 1.4 and 2.1 GB without it. The ends add 0.7 to 0.8 GB a boot.

### Answers

- **Between the two boots without the change, 16 of 114 answers differ.** Between the second one and the two boots with the change, 1 and 2 of 114. So the difference does not come from this change.
- **The odd case is the same in all four boots, with and without the change.** The next turn of 6,063 tokens gets answer A when it goes on from 6,050 cached tokens (`base-2`, `shared-1`) and answer B from 6,048 (`base-1`,
  `shared-2`, and `shared-1` the second time). 6,050 is the answer's end and 6,048 the block boundary before it; which of them is found differs from boot to boot.
- **The same next turn a second time**, after a prompt that pushes it out: 12 of 22 the same in `base-1`, 22 of 22 in `base-2`, 21 and 22 of 22 with the change. The one of `shared-1` is the odd case.
- **What was written before the runs, and what came:** `shared-1` and `shared-2` were to give the same answers, all 22. One did not, and its cached tokens were not the same both times (6,050 and 6,048), which had not been
  expected. `base-2` was to show the same kind of difference as `base-1` and showed none: it had no full prompt, so its chats never left the memory and nothing was computed again. That fits the cause but is not the check that was announced.
- **From memory against no cache at all:** 4 of 7 the same, in all four boots.

The cause is the decoder's window in continued turns, a fault that is older than this change, and next to it DeepSeek's own bounded replay: `exp/2026-12-29-prompt-against-decode`.

### What does not count

- **The times of the last four of the seven questions with and without a cache, in all four boots.** In `base-2` a search over the whole file system ran beside the fourth to sixth (23:55:20 to 23:56:52), on the
  same drive. In `base-1` 526 slots that had been lent to a prompt of 4,105 tokens stayed without memory from 22:58:41 on ("9.63 GiB is available and they need 6.66"), so the last three ran with 5,114 slots. That is a known
  fault of the lent slots; `exp/2026-12-29-memory-of-middle-prompts` repairs it. The rows for these questions in `compare.txt` include these times. No table above uses them; the answers count.
- A shorter search of some seconds ran a minute or two earlier. The groups of the tables had ended at 23:52:12.

### Imports after the start

All four boots logged every import. After the server was ready 7 modules were imported, 5.8 to 7.2 ms together: six with the first request, and `zmq.utils.garbage` after about 465 s. None of the packages that the Python drive
engine imports is among them. So the fault of `exp/2026-12-28-drive-save-imports` does not act in a server, as its record says from the source.

### For the merge

- **Two numbers in one Spark's profile belong to the change:** `kv_cache_memory_bytes` 1,148,313,600 instead of 2,751,463,424, and 88 more `global_slots`. The code alone frees nothing.
- **The 88 slots add to those of the freed memory** (`exp/2026-12-28-one-spark-gains-64k`: 5,816), which makes 5,904. The tightest point of a start is the second in which the server becomes ready, 13 s after the KV pool was
  taken, so what the pool gives up is free there: 3.58 and 3.78 GiB were available at that point without the change, 3.62 and 3.79 with it and with 88 slots more. The two together have not been booted.
- 5,040 blocks are for 1,048,576 tokens, chunks of 32,816 tokens and 8 requests at once. `scripts/kv_capacity.py --shared-windows` gives the number for another profile.

### Decision

Taken with 5,040 blocks and the ends on the drive. The shared window blocks without the ends would need about 9,000 (+38 slots instead of +88) to keep most next turns that go on today; that is only simulated.

## One allocation or pieces

Read from the source (image r12 and this branch), not measured:

- **The KV memory is one allocation, made once at the start.** vLLM asks for `kv_cache_memory_bytes` in one `torch.zeros` call, and every layer and every group of the cache is a view into it. Nothing is added, given back
  or mapped while serving. vLLM also has a cache that grows in mapped pieces; it is off as soon as a profile gives the size, and the serve command of every shape does.
- **The shared window blocks allocate nothing.** They are ordinary blocks of that memory, taken from the free list while a prompt is read. Which blocks a chunk gets follows from that list, so its blocks need not lie
  side by side. With the change a chunk uses far fewer of them, and the next chunk uses the same ones again.
- **The ends on the drive** go through the drive engine's ring of 32 MiB, which exists from the start.
- **Not known:** how many physical pieces Linux and the driver give the one allocation. It is made after the weights and the expert slots, from what is left. The step that takes large free pieces first is for the weights only.

## Unit tests

On dgx1 at 21:39 UTC, without an engine, on `2d91ecdd6d3` of `exp/2026-12-28-shared-kv-blocks` (`results/dgx1-tests`): 42 + 71 + 1,771 (1 skipped) + 263 + 11 + 33 passed. One of the 33,
`test_blocks_come_back_as_they_were`, took 236 s and is not counted as passed: a debug script had been attached to it seconds before it ended. The cause is older than this change and only acts in tests: the Python drive engine imported 902 modules on
its own thread (`exp/2026-12-28-drive-save-imports`, 269 s before and 0.016 s after the fix).

The engine reserves 16 GB of the drive for saved conversations. Everything a boot sends would fill about a quarter of it: at most 4,096 blocks of the full context, seven window blocks for every
1,024 tokens, and 60 ends of 7 MB, together below 4 GB (arithmetic; the client records what is written).

On the node, whose hold names `kv-memory-for-experts`:

```bash
main=~/projects/spark-ds41f; work=~/shared-kv-blocks; mkdir -p $work
git -C $main fetch -q origin exp/2026-12-28-shared-kv-blocks-no-memory
[[ -d $work/repo ]] || git clone -q --shared --no-checkout $main $work/repo
git -C $work/repo checkout -q --detach COMMIT && cp $work/repo/experiments/2026-12-28-shared-kv-blocks/node.sh $work/
setsid -f bash $work/node.sh all SLOTS PROMPT_SLOTS > $work/node.txt 2>&1 < /dev/null      # or: node.sh tests
```

## Cluster shapes

- **Acts on:** every shape with the KV cache on the drive. One Spark: the pool shrinks from 12,076 to 5,040 blocks, and 1.49 GiB become 88 expert slots. Two, three and four Sparks keep their pool; 0.70, 0.61 and
  0.84 GiB of it on each node are no longer needed for the prompt being read and hold conversations (table above). The ends on the drive act on all of them.
- **Measured on:** one Spark, with 4 KiB and with 64 KiB pages.
- **To test on four Sparks:** `ring.sh four`, about 12 minutes: the full context, the ends on four drives at once, and that every node takes the same decision. On three: `ring.sh three`. The commands are in the next section.
- **To test on two Sparks:** nothing is written that starts a pair. `ring.sh served` asks a pair that runs a build with this change, in about 5 minutes. Whether two Sparks gain from a smaller pool and more
  expert slots, as one Spark does, is open: they hold 10,240 slots a Spark.

## Three and four Sparks, written before the first run

- **Without the ring:** `test_a_full_context_fits_and_every_conversation_goes_on` (`tests/v1/core/test_ends_on_drive.py`) runs the real KV cache manager with the engine's 17 groups and the chunk
  length and retention interval of one, two, three and four Sparks. The pool has no block more than the engine asks for one request at the full context. A prompt of 1,047,000 tokens has to
  fit, its next turn has to come from memory, and conversations of 90 to 40,000 tokens from before it have to go on from the drive.
- **On the ring:** `ring.sh four` (about 12 minutes) starts candidate-91 r12's ring with this branch's `spark_ds41` and one Spark's pool, 5,040 blocks instead of 77,759, so that the long prompt
  really takes every other conversation's blocks. `ring.py` then checks: the full prompt is answered, also with a short question beside it, no request is preempted, every next turn goes on
  from its end, and it gives the same answer right after the first turn and after the long prompt. `ring.sh three` is the same on three neighbours of the ring (`tp3-chain`).
- **For the build that goes out:** `ring.sh served` sends the same questions to the running engine, whatever its pool, in about 5 minutes.

On the ring's head, with holds on all its nodes that name `shared-kv-blocks` or `kv-memory-for-experts`:

```bash
mkdir -p ~/shared-kv-blocks && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-28-shared-kv-blocks-no-memory
git show FETCH_HEAD:experiments/2026-12-28-shared-kv-blocks/ring.sh > ~/shared-kv-blocks/ring.sh
setsid -f bash ~/shared-kv-blocks/ring.sh four > ~/shared-kv-blocks/ring.txt 2>&1 < /dev/null
```
