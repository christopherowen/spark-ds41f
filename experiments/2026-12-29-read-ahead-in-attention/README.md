# Reading the next layer's experts while the GPU computes its attention

- **Date:** 2026-12-29
- **Status:** verified in two pairs of boots on one Spark (`dgx4` and post-reboot `dgx3`): first token 16% sooner at 41,400 tokens (`-15.3 to -17.3%`) and 8% at 138,400 (`-7.6 to -8.4%`), all 14 answers the same in every boot, 487 unit tests passed on `aae0007ffbc` (plus 838 on `b7dc675ec39` joined with r20). Ready to merge into `exp/2026-12-27-candidate-91`; two Sparks follow next.
- **Branch:** `exp/2026-12-29-read-ahead-in-attention-for-candidate-91`. The change alone, on the common boot's tip and line 3 of the proven changes (84301477269), with the L2 marks taken off inside the stream, ends at cfe81d9cc81. After it the
  branch contains rounds four and five (ccfd78ff9b5), where a plan for long prompts is the only way: one line met, `read_ahead` no longer asks whether there is a plan. The first boot measured that. Then it was merged with
  rounds four to six (ac488f6223c) without a conflict; the second pair and the hand-over are of that. The first version, on
  `1ffdec0efaa` (`exp/2026-12-28-even-misses-r13`), is `exp/2026-12-29-read-ahead-in-attention`
- **One variable:** how many of a prompt's next layer's missing experts the drive reads during that layer's attention, and what happens to those that are not there in time.

## Question

On one Spark a layer of a long prompt misses about 149 of 384 experts. Its attention takes 182 ms, in which the drive could read about 125. It reads about 14: 4 of the 43 GB of a chunk
(`2026-12-28-prompt-gaps`, "Where a chunk's time goes"). Then the GPU waits 0.9 to 1.1 s of a 7.7 s chunk for the rest, about 3 s of the first chunk's 10, and 2.8 of the 15.3 s of a prompt of 27.6K tokens.

Three things keep it at 14:

1. The number follows what was read in time, and the staging was filled once per attention: 192 pieces of 1 MiB, 11 experts. Why its copies finish late is recorded in `2026-12-29-late-copies`.
2. When attention ends, the CPU waits for everything that was read ahead. So reading more than fits costs time.
3. A prompt of one chunk reads at most 8 ahead, and only experts that decode has used.

## The change

- After a layer's last wave has arrived, the next layer's missing experts are queued, up to 128 (`READ_AHEAD_EXPERTS`): the most used first, each one whole before the next. The slots come from the experts that the prompt
  needs last (`2026-12-28-even-misses`). The slots of the wave that still runs are left alone. Everything before that wave has finished on the GPU.
- They go through the reader's queue for reads that nobody waits for, as a kind of their own: 96 MiB at once like a layer's own reads (above about 128 MiB submitting them would block the CPU),
  and the CPU never waits for staging while it has kernels to launch.
- `read_until_mark` waits for the end of attention without the interpreter's lock. It collects what arrives, copies it, frees the staging of finished copies and starts the next reads. It does not make the main stream wait
  for the copies each time, as every poll did before. Once, when the layer knows its routes, is enough.
- When attention ends, nobody waits. What has arrived counts as in memory and runs first. What is on its way or queued, and is used, becomes the layer's next wave, ahead of its other misses. What is not used and
  has not started is dropped, and its slot goes back to the expert that was there.
- A prompt's first chunk of 8,192 rows or more reads any missing expert, since it uses about nine of ten. A smaller one, and every later chunk, asks for a chance of 0.6 from the chunks before (`start_chunk`, since 1add62ead3e;
  until then every chunk of 8,192 rows read any). Why: "Two Sparks" below.
- A prompt of one chunk does the same for the layers that run all of its rows, but only in slots of waves that are done. The later layers and prompts below 8,192 tokens stay as they are.

Layers 20 to 39 of the last chunk are left out on purpose. A replay of one recording on one Spark (5,114 slots, the victims of `2026-12-28-prompt-victims`, made for that experiment) reads 128 ahead for them: with 4,000 rows 5,932 instead of 5,980
waits, with 13,500 rows 6,367 instead of 6,445, for 2,560 more reads. On two Sparks, where layers 0 to 19 miss few experts, the same replay with 64 ahead gives 964 waits; reading ahead there belongs to `2026-12-28-two-spark-prompt-plan`.
- A layer of 16,384 rows or more starts with the experts it has if it misses more than 8. These lines are the same as in `2026-12-28-prompt-gaps`: without them, a layer that now misses 40 would wait for all 40.

**A fault in the reader that this would have met:** taking over more than 64 queued reads at once dropped the others without a word and still reported their slots as ready. The kernels would have read
the experts that were there before. It could not happen until now: `prefetch_async` queues at most 8 guesses a call, 12 for the drafter, and a layer is guessed once. Now there is room for the whole queue.

## Rule, written before any run

- Every answer is the same as without the change, in every request. Otherwise it does not go in.
- Keep it if the first token comes sooner at 48K and above in both boots, by whatever amount, and no size below gets slower by more than its runs differ.
- Decode, one and four at a time: no slower than the runs without it differ among themselves.
- Bytes read per prompt may grow by the experts read ahead and not used, about 6% of 60 to 128 a layer. More than that needs an explanation.

## How to run it

`unit.sh`, `arm.sh` and `client.py` of `2026-12-28-prompt-gaps`, on a dgx node that its `node.sh` has prepared. The boots are part of `window.sh` in `2026-12-29-late-copies`:

    window.sh ahead-unit ahead-1        # unit tests, then a boot with the prompts of 2K to 350K tokens

The runs without the change are `base-1` to `-3` and `even-1`, `-2` of `2026-12-28-prompt-gaps`: same node, profile and requests.

## What the first boot has to show, written before it

`boot.sh` runs the variants in one engine, forwards and backwards (`ahead.py`): with and without the read-ahead, each with the marks taken off in the stream and with the old reset. `variants.patch` logs for every layer of a prompt what
`layers.py` adds up.

- **The floor.** In a probe of one prompt of 120,000 tokens the GPU was busy for 27.7 s of 38.0 s. Reading ahead and earlier starts can only shorten the 10.3 s without GPU work. The GPU's work is the same in all variants, so the
  difference between two first tokens is what the change takes from that time. To be given for each of the two changes, alone and together.
- **What is left of each gap.** There the drive rested about 0.14 s in nearly every layer, 60 times, 8.0 s together. At 8 GB/s that is 63 experts. For each layer: how long the drive still rests, and in how many layers it had read all 128
  experts it may read ahead and then rested.
- **How many of the experts read ahead are used.** The change takes for granted that a full chunk uses nearly every expert of a layer. For each layer: read ahead, and of these used.

## Results: the first boot, and one without the change (dgx4, 2026-12-29, 06:53 to 07:25 UTC)

`runs/one-engine`: this branch with rounds four and five and `variants.patch`. `runs/without-1`: ccfd78ff9b5, the same without this change and without the patch. r12 image, 5,869 slots.

| Recorded prompts, first token | Without | With | |
|---|---:|---:|---:|
| 1,400 to 2,900 tokens, six | 6.01 s | 6.01 s | - |
| 41,400, two | 19.05, 18.61 s | 16.13, 15.43 s | -16% |
| 138,400, two | 42.48, 42.25 s | 39.09, 39.03 s | -8% |

- **Answers:** 14 of 14 as recorded in both boots, and in the one engine the same for all variants. No error, no slot without memory, lowest free memory 4.20 and 4.17 GiB.
- **Decode after the long prompts:** 20.29, 18.75, 20.02 and 17.50 tok/s with it, 20.40, 18.94, 20.16 and 17.57 without: 0.4 to 1.0% less. The boot with it also ran the measurement patch, so the next pair runs without it.

### Second pair of boots, without the measurement patch (dgx3, 2026-12-29, 11:28 to 11:42 UTC)

`runs/without-2`: `ac488f6223c` (rounds four to six), `runs/with-2`: `aae0007ffbc` (`exp/2026-12-29-read-ahead-in-attention-for-candidate-91`), both after the restart of `dgx3` (`2026-12-29T09:47:56Z`), `7.0.0-1027-nvidia-64k`, `r12` image, 5,869 slots.

| Recorded prompts, first token | `without-2` | `with-2` | Change |
|---|---:|---:|---:|
| 1,400 to 2,900 tokens, ten (`warm` + `mid`) | 0.95 to 6.32 s | 0.95 to 6.33 s | -0.3 to +0.1% |
| 41,400 tokens, two (`long`) | 19.02, 18.57 s | 16.09, 15.36 s | **-15.4%, -17.3%** |
| 138,400 tokens, two (`longer`) | 42.37, 42.08 s | 38.79, 38.84 s | **-8.4%, -7.7%** |

- **Answers and memory:** 14 of 14 answers identical to the recorded ones in both boots, 0 errors, 0 slots without memory, `MemAvailable >= 4.42 GiB` while serving in both (`3.29` and `3.26 GiB` lowest during start).
- **Decode after the long prompts, and why the 41,400-token prompts read 1.7 to 2.6% more during decode:**
  - After `138,400` tokens (`longer`, four full chunks plus 7,502 rows): `20.27` vs `20.18 tok/s` (`+0.4%`, `56.12` vs `56.45 GB` read, `-0.6%`) and `17.58` vs `17.69 tok/s` (`-0.6%`, `53.79` vs `54.00 GB`, `-0.4%`) — level.
  - After `41,400` tokens (`long`, one full chunk plus 8,666 rows): `20.49` vs `20.64 tok/s` (`-0.7%`, `55.35` vs `54.40 GB` read, `+1.7%`) and `18.99` vs `19.19 tok/s` (`-1.0%`, `61.36` vs `59.81 GB`, `+2.6%`). Cause: a prompt's first chunk reads any missing expert up to 128 a layer before the prompt's cross-chunk counts exist (`1add62ead3e`), displacing about 53 to 87 experts used in the following answer (`0.95` to `1.55 GB`, within the spread of single boots); in a four-chunk prompt (`longer`), chunks 1 to 3 restrict read-ahead to experts seen in earlier chunks, so no extra decode reads remain.

**One engine, each variant twice** (`ahead.txt`), first token in seconds:

| | 30,200 tokens | 41,400 | 138,600 |
|---|---:|---:|---:|
| 128 ahead, marks taken off in the stream | 11.25, 11.28 | 16.49, 16.54 | 39.68, 39.74 |
| none ahead, marks in the stream | 13.64, 13.81 | 20.03, 20.23 | 44.61, 44.52 |
| 128 ahead, old reset | 13.12, 13.19 | 19.35, 19.49 | 43.08, 43.23 |
| none ahead, old reset | 13.75, 13.87 | 20.17, 20.22 | 44.60, 44.59 |
| 128 ahead, limit of the L2 cache left set | 11.29, 11.30 | 16.51, 16.54 | 39.89, 39.79 |
| 128 ahead, any missing expert in every chunk | - | 16.53 | 39.93 |

- **The two changes need each other.** With the old reset the drive brings 3.7 GB during a full chunk's attention, with the marks taken off in the stream 40 to 42. The marks alone change nothing.
- "None ahead" is less than what runs without this change, which reads up to 16 ahead. The pair of boots is the comparison.
- **Experts read ahead and used:** 2,431 of 2,432 in a first chunk, 99% in later full chunks, 98% in a last chunk of 8,666 rows. The old rule for later chunks ("any") adds up to 11 a chunk, of which 3 were used, and is no faster.
- **The limit of 128 is reached** in 19 of 20 layers of nearly every full chunk. In a first chunk the drive then still rests 0.93 of the 3.8 s of attention, in later ones 1.2 to 1.5 s of about 5.
- **The floor.** The seconds are from the routes of layer 0 to those of layer 19. A first chunk takes 7.5 s instead of 10.5, a later one 7.4 instead of 7.8 to 8.0, a last chunk of 8,666 rows 3.9 instead of 4.5. The probe counted 72% of a first chunk's 10.9 s
  as GPU work, 7.85 s; that is more than some first chunks now take in all (7.1 s). So its count of GPU work was too high, and no share of the 10.3 s without GPU work is given here.
- **`cudaDeviceSetLimit`:** the call at the end of a prompt step holds the CPU for 36 ms in the median, the one at the start for 0.02. Without them (limit left set) no prompt is faster, so nothing is changed there.
- **Open: chunks of fewer than 8,192 rows without a plan read nothing ahead.** In the last chunk of 138,600 tokens, 7,502 rows, the drive rests 0.84 of the 0.86 s of attention and the chunk takes 4.5 s either way. Prompts of 1,400 to 2,900 tokens
  leave 0.15 to 0.31 s. `SET=more boot.sh` tries it ("small"), and limits of 256 and 384.

## Tests

- `test_what_is_read_ahead_takes_no_slot_that_is_still_in_use`: the running wave's slots and the next layer's own are left alone, the likeliest comes first, and nothing counts as in memory before it has arrived.
- `test_the_answers_do_not_depend_on_what_is_read_ahead`: 384 experts a layer, 0, 60 and 128 read ahead, with a plan and without one, both kinds of slots. The layer finds none, a part or all of them in its slots. Every
  answer is compared bit by bit with one computed from weights in memory.

- `test_after_the_first_chunk_only_what_the_prompt_uses_is_read_ahead`: a first chunk reads any missing expert, also after a pause and also when the start of the prompt was cached; a later one only those that the prompt used.

## Cluster shapes

| | |
|---|---|
| **Acts on** | shapes that read experts from the drive: one and two Sparks. With `exp/2026-12-29-prompt-plan-for-candidate-91` every long prompt has a plan there, without a setting |
| **Measured on** | one Spark (dgx4), see "Results" |
| **Two Sparks** | meant for them too, see below; one boot is needed. A rank reads half experts, so 128 are half as many bytes |
| **Three and four Sparks** | nothing to read, no effect |
| **To look at elsewhere** | 128 and 8,192 rows come from one Spark's drive (12.5 GB/s) and attention (182 ms for 32K rows) |

### Two Sparks: where there is room

From the boot `plan-1` of `2026-12-29-two-spark-window` (round four of the proven changes with the plan), whose sampler noted the bytes read every 20 ms. For each rest of the drive in the first chunk, the smaller of the rest and of
the time that the next layer's reads take at 12 GB/s, added up: more than this cannot be saved. Both nodes give the same to within 0.1 s.

| Prompt | First token | Experts read on each node | To save in the first chunk, at most | In the chunks after it |
|---:|---:|---:|---:|---:|
| 4,000 (one chunk) | 2.3 to 2.5 s | 2,300 to 2,500 | 0.1 s | - |
| 14,000 (one chunk) | 3.3 s | 2,600 | 0.7 to 0.8 s, 23% | - |
| 45,000 | 8.0 s | 3,850 | 0.5 s, 6% | 0.1 s |
| 100,000 to 110,000 | 15.4 to 17.0 s | 3,750 to 3,900 | 0.5 to 0.6 s, 3 to 4% | 0.3 to 0.4 s |

In the boots before round four, `no-pairs-1`, `all-1` and `all-2`, the first chunk of the longer prompts had more rests: 0.7 to 0.9 s to save at 45,000 and at 100,000.

The 20 bursts counted for a prompt of one chunk may include a few of layers 20 to 39, which this change leaves out. The samples do not name the layer.

**One thing had to change before it runs there.** A chunk of 8,192 rows or more reads any missing expert, because on one Spark it uses nine of ten. On two Sparks that holds for the first chunk only. After it the layers miss
what the prompt did not use: the second chunk reads about 65 experts in all 20 layers, the later ones about 20. Reading all that is missing would fetch several hundred for these few, and take their slots from
layers 20 to 39, which the last chunk needs. So "any missing expert" holds for a prompt's first chunk only; from the second one on the chunks before say what is likely, as they already do for small chunks. That is a rule from what the
pool counts, the same on every shape. On one Spark it should change little, since what a layer misses there was used before. The first boot shows how much: `rare` in `variants.patch` counts the experts read ahead that
only the first rule asks for, and how many of them are used. "any" in `/tmp/ahead` brings the first rule back for every chunk, and the boot ends with two long prompts that way.

`two.sh` is the boot for it, on dgx1 and dgx2, in the r15-locked image (`two.json`, `two.lock.json`): one engine, prompts of 8,000, 14,000, 45,000 and 100,000 tokens, each three times with 128, with none, with none and the old reset, and
with 128 of any missing expert in every chunk. The rule for it is the one above, with 8,000 tokens in place of 48K: the first token has to come sooner at 14,000, and none of the others later by more than the runs differ.

## Unit tests (dgx4, 2026-12-29, 01:35 to 01:52 UTC)

- `runs/unit-ahead-old-reader.txt`: the test of a layer that takes over 100 and 300 queued reads, with the reader of 1ffdec0efaa: all six cases fail, as they have to.
- `runs/unit-ahead.txt`, 82992b43ad4: 197 passed, 2 skipped, 1 failed. `test_a_planned_prompt_reads_less_and_computes_the_same[device-True]`: every result was right, but the prompt read 993 experts with the plan and
  1,054 without, and the test wanted less than 0.9 times as many. That one limit for waits and reads together was from when 14 experts were read ahead. In 62e0600e4c9 the waits have to stay below 0.9 times
  those without a plan, and all reads together below the number without.
- `runs/unit-ahead-2.txt`, 62e0600e4c9, that file again: 22 passed, 1 skipped.

## On the common tip (dgx2, 2026-12-29, 03:21 to 03:28 UTC)

Moved to the common tip commit by commit. By hand in `cache.py`: the routes are counted once, and what was read ahead is the start of the first wave, which the common tip reads in a function of its own. **Git reports only
part of what has to change:** the common tip launches a layer's kernels before its reads if it misses 64 experts or fewer (`KERNELS_BEFORE_READS`). While the drive still reads ahead for the layer, the kernels have to go first
with more missing experts too, since the GPU waits for them and the drive does not (`kernels_first = bool(coming) or ...`).

`test_kernels_start_before_more_reads_while_the_drive_is_busy` holds that: it passes here and fails without `bool(coming)`.

`runs/unit-candidate.txt`: the reader, the prompt plan and the prompt victims, **69 passed, none failed**.

## With the rule for the first chunk (dgx1, 2026-12-29, 05:45 to 05:50 UTC)

`runs/unit-first-chunk.txt`: all 17 files of the experts' list on a112b6501d3, **449 passed, none failed**.

## Joined with rounds four and five (dgx4, 2026-12-29, 06:48 to 06:53 UTC)

`runs/unit-joined.txt`: the experts' list on 2227a7ab173, **450 passed, none failed**. The second group was stopped after a second because the boot had to start; its files passed on `exp/2026-12-29-long-last-chunk`, which contains
this change (`runs/unit-joined.txt` there).

## Joined with rounds four to six and with r20 (dgx1 and dgx3, 2026-12-29, 11:45 to 11:55 UTC)

- `aae0007ffbc` (`exp/2026-12-29-read-ahead-in-attention-for-candidate-91`) in `spark-ds41f:exp-candidate-91-r20` on `dgx1`: `@experts` **457 passed, 0 failed**, and `test_copied_text.py`, `test_prompt_memory.py`, `test_cluster_features.py` **30 passed, 0 failed** (487 in all); `0cc22b238bb` (`exp/2026-12-29-read-ahead-and-dispatch`) `@experts` **470 passed, 0 failed**.
- `b7dc675ec39` (`exp/2026-12-29-closing-best`, r20 `a4c9f246de4` merged with this branch) via `closing-tests.sh` in `spark-ds41f:exp-candidate-91-r20` on `dgx3`: **838 passed, 0 failed** (`prompt-memory` 26, `experts` 460, `mHC` / native reader / prepare / prompt scores / cluster features 352).
