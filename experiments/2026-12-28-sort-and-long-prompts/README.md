# Does the sorted memory slow long prompts on three Sparks?

**Status: the loss is probably real, the cause is not proven. No new run.** Long prompts take 0.7 to 0.9% longer with sorted memory on
three Sparks. Both boots without the sort were in the middle of the series, but a slow drift does not fit the times of the other four. One
explanation fits both signs (decode faster, prompts slower) and is untested: all memory tests so far only read, and prompts also write.
`read_write_halves.sh` tests it in two minutes on one node.

## Question

`cluster start` can put free memory in order by DRAM half (`experiments/2026-12-27-page-kind-sort`). On three Sparks decode got
0.7 to 1.3% faster with it, and long prompts 0.7 to 0.8% slower. On four Sparks long prompts got faster. Why?

## The six boots again

First token in seconds, mean of 3 repeats (lowest to highest), from the `bench.json` files of `runs/tp3-switched/` in the layout
experiment. `halves` and `layers` are both sorted.

| boot | start (UTC) | memory | 32K prompt | 131K prompt |
|---:|---|---|---:|---:|
| 1 | 18:32 | sorted (`layers`) | 2.966 (2.953 to 2.977) | 11.548 (11.539 to 11.563) |
| 2 | 18:40 | sorted (`halves`) | 2.953 (2.937 to 2.970) | 11.544 (11.533 to 11.559) |
| 3 | 18:48 | not sorted | 2.936 (2.929 to 2.945) | 11.458 (11.428 to 11.493) |
| 4 | 18:56 | not sorted | 2.935 (2.930 to 2.939) | 11.503 (11.489 to 11.517) |
| 5 | 19:03 | sorted (`halves`) | 2.968 (2.957 to 2.981) | 11.569 (11.541 to 11.587) |
| 6 | 19:10 | sorted (`layers`) | 2.957 (2.945 to 2.965) | 11.572 (11.557 to 11.589) |

Sorted boots take 0.87% and 0.68% longer on the means. The two unsorted boots are the fastest two of the six at both sizes. If the
sort had no effect, that would happen by luck in 1 of 15 cases for one size; the two sizes were measured in the same boots, so the
second is no independent proof.

## Is it the place in the series?

Every series put one arm in the middle, and in three of four setups the middle arm had the faster long prompts:

| setup | arm in the middle | long prompts with the sort | decode, 1 stream, with the sort |
|---|---|---:|---:|
| four Sparks, 64 KiB pages | sorted | 0.6 to 1.8% faster | 0.6 to 1.0% faster |
| three Sparks, 4 KiB pages | **not sorted** | 0.7 to 0.9% slower | 0.7 to 0.9% faster |
| two Sparks, 4 KiB pages | sorted | about 0.5% faster | 0.4 to 0.7% faster (step time) |
| one Spark (`2026-12-28-sorted-memory-one-spark`) | sorted | 0.43% slower and 0.12% faster | 0.06% ± 0.16% |

The six boots on three Sparks allow a check, because four of them are sorted: two next to the middle (2 and 5) and two at the ends (1 and 6). If the time
of the boot made the difference, boots 2 and 5 would lie between the middle and the ends.

| first token, s | boots 1 and 6 | boots 2 and 5 | boots 3 and 4, not sorted | ends minus next, seen | needed by a smooth curve |
|---|---:|---:|---:|---:|---:|
| 32K prompt | 2.9612 | 2.9603 | 2.9354 | 0.0010 | 0.0254 |
| 131K prompt | 11.5601 | 11.5568 | 11.4805 | 0.0033 | 0.0779 |

They do not. Two boots of the same kind differ by 0.0072 s and 0.0233 s (standard deviation), so a smooth curve misses by 3.4 and 3.2 standard deviations. The times
jump where the sort changes and nowhere else. The loss is there in each of the three repeats at both sizes (0.50 to 0.95%), and it grows with the prompt: 25 ms at 32K, 78 ms at 131K. So it
is no fixed cost of a request.

Two things remain possible: something else changed on the nodes for exactly the 15 minutes of boots 3 and 4, or the other loader in boots 1 and 6 hid a drift by chance.

The series on four and two Sparks have no such check. There the gain on long prompts could be the place in the series, so they do not contradict a loss on three.

## An explanation that fits, untested

The two halves probably are two ranks of the same memory channels. That is an inference from the timings. DRAM loses time when it switches between ranks, which fits the 7 to 9% that mixed
reads lose. It loses time as well when it reads soon after a write **in the same rank**, and less if the read is in the other one.

- A decode step reads expert weights and writes little. Reads from one half are faster: the sort wins.
- A long prompt writes a lot beside its reads: hidden states, the scratch of the experts and KV. On one Spark the buffers for a 32K chunk are 7.7 GiB. With the sort, reads and writes of a layer lie in
  the same half more often, and that could cost more than the pure reads gain.

`read_write_halves.cu` measures it: reads mixed with 0 to 100% writes, with both spread over the halves, both in one half, or in different halves. **It has not been compiled or run yet.**

```bash
./read_write_halves.sh OUTDIR HOLDER    # one node, no engine, about 2 minutes, no setting changed
```

If "same half" is slower than "both mixed" once writes join in, that is the cause, and the way out is known too: weights sorted as today, and the buffers of a prompt in the other half or spread over both.
That would keep the decode gain without the loss. If it is not slower, the explanation is wrong.

## What was looked at and does not explain it

All from the records of the six boots:

- Temperature, power, power limit and the waits for cooling are the same in all boots.
- Lowest `MemAvailable`, the number and size of free blocks, and swap are the same.
- Answers and draft acceptance are identical, so all boots did the same work.
- The GPU clock was not recorded. A single step of it would be about as large as the loss, and prompts depend on it more than decode does. Later series should record it.
- The idea that the buffers allocated last end up in the slower, mixed remainder does not hold: the last parts of the memory pool are
  mixed in both arms, and so are the dense weights at its front.

## The series that decides whether the loss is there

After the two minutes above, and only if they leave a doubt: three Sparks, the same requests, and the sorted boots in the middle, then the unsorted ones: today, halves, halves, today, halves,
today, today, halves. It takes about 65 minutes on three nodes (8 boots of 8 minutes). If the sort slows long prompts, the sorted boots
are slower in both halves of the series. If the place does it, the middle boots of each half are faster in both. The three Sparks with 4 KiB
pages are gone, so it has to run on `dgx1` to `dgx3` with 64 KiB pages; a loss that needs 4 KiB pages would not show there, and would
not matter for these nodes either.

```bash
BENCH="--suites decode,prefill --concurrency 1,8 --prefill-sizes 32768,131072 --prefill-repeats 3" \
  experiments/2026-12-27-layer-memory-layout/tools/ab_driver.sh <output> <other nodes> today halves halves today halves today today halves
```

`ab_driver.sh` is on `exp/2026-12-27-layer-memory-layout`. Its profile `tp3-today.json` needs the image and the nodes of the day, and
without the `overlay/worker` mount where the memory saver is installed.

**For later comparisons:** begin every second series with the other arm. A series today, halves, halves, today cancels a steady drift,
but not a change that comes and goes, and it always gives the middle to the same arm.
