# Sizing the saved-end table

Base `6b3f1078acf9e51efb9d0227a2023f48c324fcd4` on candidate 92 revision 8 with the saved-end repair.
Only the number of saved ends varies. This is arithmetic on the PR's request
schedules. The [six engine runs](README.md) measured the repair at 1,024 entries.
No larger size has been timed here.

## Decision

For 128 chats with one unrelated request per chat per round, the first size
to check above 1,024 is 1,152. It costs another 2.75 MiB per rank for prompt
rows. For 128 chats with two unrelated requests per chat, 1,664 covers all
three orders. With 256 chats and one unrelated request, 2,048 covers 97.9%
and 2,304 covers every return in these orders. The extra space at 4,096 buys
no further returns in these five cases.

The [PR's four-Spark results](../2026-12-31-more-saved-ends/results/chats.json)
show 249/256 exact returns on both serial runs at 1,024 for the 128 + 1 case.
The first round used 32 clients. The PR counted a return as exact when at most
eight old tokens were recomputed. The seven remaining returns per run are the
maximum available to improve by this measure. Other causes of missed returns
include lost blocks and how a chat was tokenized. The simulations below count
previous answers still in the table when a chat returns.

## Estimated share of previous answers retained

Each column names the number of chats and the number of unrelated requests
per chat in each round. The percentages pool three seeds. The memory estimate
uses the ring's 22 KiB per slot, excluding scheduler data and the KV pool.

| Entries | MiB per rank | 64 + 1 | 128 + 1 | 128 + 2 | 256 + 0 | 256 + 1 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 5.5 | 44.3% | 12.8% | 5.3% | 11.6% | 3.1% |
| 512 | 11 | 97.3% | 43.6% | 21.2% | 40.2% | 12.2% |
| 768 | 16.5 | 100% | 79.3% | 46.5% | 71.7% | 25.9% |
| 1,024 | 22 | 100% | 97.7% | 71.9% | 92% | 43.4% |
| 1,152 | 24.75 | 100% | 100% | 82.1% | 97.7% | 53.2% |
| 1,280 | 27.5 | 100% | 100% | 89.8% | 100% | 62.9% |
| 1,536 | 33 | 100% | 100% | 99% | 100% | 78.8% |
| 1,664 | 35.75 | 100% | 100% | 100% | 100% | 85.3% |
| 2,048 | 44 | 100% | 100% | 100% | 100% | 97.9% |
| 2,304 | 49.5 | 100% | 100% | 100% | 100% | 100% |
| 4,096 | 88 | 100% | 100% | 100% | 100% | 100% |

## How the count works

Every completed request inserts two distinct entries, one for its prompt and
one for its answer. A hit moves the previous answer to the newest position.
Count the other entries inserted or moved ahead of an answer before the chat
returns. If that count reaches the capacity, the previous answer drops out.
The [scheduler](../../packages/spark_ds41/spark_ds41/model/saved_ends.py)
also needs the underlying blocks in memory or recoverable from the drive.

With U chats and N requests in a round, a user can return after at most
2(N − 1) intervening requests. Each adds two entries. At most U − 1 other
answers from before the interval can become more recent. A second return by
the same other chat refreshes an entry already counted in the interval.
Allowing one slot for the answer itself gives a sufficient capacity of
4N + U − 4 under these assumptions. For 128 + 1 this is 1,148, rounded to
1,152 for the comparison. For 128 + 2 it is 1,660 and for 256 + 1 it is 2,300.
There is no requirement that the table size be a power of two.

Real people can skip rounds. A shared prefix, a duplicate, a read from storage,
concurrent scheduling or an uncacheable prompt may change these counts. In
the [PR's smaller pool calculation](../2026-12-31-more-saved-ends/README.md)
with 20,000 blocks and no drive, the 128 + 1 case reached only 66.1–69.5%
even with no table limit. Increasing the table also increases the number of
entries a search or drive save can visit. Validate first-token latency at the
median and 99th percentile, scheduler time, drive reads, board energy and
agreement of tokens and log probabilities across eviction boundaries
before changing the default.

## Evidence and reproduction

The [calculation](capacity.py) takes the request order from the seeds and draw
counts in [table.py](../2026-12-31-more-saved-ends/table.py) and the serial
workloads in [chats.py](../2026-12-31-more-saved-ends/chats.py). It performs
no inference. The three synthetic seeds reproduce the published minimum and
maximum to one decimal place in all ten cells at 256 and 1,024 for the
77,758-block simulation. This agreement checks the ordering assumptions on
those cases. It cannot establish latency or the availability of KV blocks at
larger sizes.

Run from the root of this checkout using Python 3.15.3.

```sh
python3 -B experiments/2027-01-01-end-retention-92/capacity.py
```

The following counts are hits for seeds 0 / 1 / 2 in eight rounds. The
denominators per seed are 448, 896, 896, 1,792 and 1,792 respectively.

| Entries | 64 + 1 | 128 + 1 | 128 + 2 | 256 + 0 | 256 + 1 |
|---:|---:|---:|---:|---:|---:|
| 256 | 200 / 191 / 204 | 114 / 107 / 122 | 48 / 51 / 43 | 210 / 222 / 192 | 59 / 57 / 49 |
| 512 | 438 / 436 / 434 | 387 / 394 / 390 | 188 / 194 / 189 | 734 / 707 / 718 | 204 / 219 / 234 |
| 768 | 448 / 448 / 448 | 710 / 719 / 703 | 417 / 421 / 411 | 1275 / 1279 / 1301 | 450 / 466 / 474 |
| 1,024 | 448 / 448 / 448 | 874 / 879 / 873 | 640 / 647 / 646 | 1647 / 1654 / 1647 | 767 / 790 / 775 |
| 1,152 | 448 / 448 / 448 | 896 / 896 / 896 | 727 / 732 / 747 | 1746 / 1757 / 1748 | 953 / 946 / 960 |
| 1,280 | 448 / 448 / 448 | 896 / 896 / 896 | 806 / 806 / 801 | 1792 / 1792 / 1792 | 1127 / 1128 / 1124 |
| 1,536 | 448 / 448 / 448 | 896 / 896 / 896 | 886 / 889 / 887 | 1792 / 1792 / 1792 | 1427 / 1402 / 1407 |
| 1,664 | 448 / 448 / 448 | 896 / 896 / 896 | 896 / 896 / 896 | 1792 / 1792 / 1792 | 1535 / 1530 / 1519 |
| 2,048 | 448 / 448 / 448 | 896 / 896 / 896 | 896 / 896 / 896 | 1792 / 1792 / 1792 | 1757 / 1754 / 1750 |
| 2,304 | 448 / 448 / 448 | 896 / 896 / 896 | 896 / 896 / 896 | 1792 / 1792 / 1792 | 1792 / 1792 / 1792 |
| 4,096 | 448 / 448 / 448 | 896 / 896 / 896 | 896 / 896 / 896 | 1792 / 1792 / 1792 | 1792 / 1792 / 1792 |

As a separate check, reconstructing the serial client's submission order
from its seed gives the counts below. The first round's actual completion
order is unavailable. At 1,024 the 128 + 1 order has three table misses.
It would be wrong to assume that more capacity alone recovers all seven
observed misses.

| Entries | 128 + 1, seed 1, of 256 | 64 + 1, seed 3, of 128 | One chat, seed 6, of 7 |
|---:|---:|---:|---:|
| 256 | 33 | 58 | 7 |
| 512 | 115 | 127 | 7 |
| 640 | 175 | 128 | 7 |
| 768 | 211 | 128 | 7 |
| 896 | 240 | 128 | 7 |
| 960 | 248 | 128 | 7 |
| 1,024 | 253 | 128 | 7 |
| 1,056 | 255 | 128 | 7 |
| 1,088 | 255 | 128 | 7 |
| 1,120 | 256 | 128 | 7 |
| 1,152 | 256 | 128 | 7 |
| 1,280 | 256 | 128 | 7 |
| 1,536 | 256 | 128 | 7 |
| 1,792 | 256 | 128 | 7 |
| 2,048 | 256 | 128 | 7 |
| 2,304 | 256 | 128 | 7 |
| 4,096 | 256 | 128 | 7 |

The smallest counts covering every serial submission in these orders are
1,094, 524 and 1 respectively. No new GPU timings were taken. The ring
was reserved and the separate Spaceport relay was unavailable. No cluster
state changed.
