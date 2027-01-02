# The order of waiting prompts: what the cache has does not count

Base: candidate 92 with image r11j (`fdfe60bce68`). Status: one start on one Spark is in, the second and the other shapes are to come.

## What was wrong

When more requests wait than there are seats, `_spark_order_waiting` lets the prompt go first that would be done first if it ran alone: arrival time plus time for the prompt. A test of vLLM's
`cache_aware_admission_window` ([settings](https://github.com/christopherowen/spark-ds41f/tree/exp/2027-01-02-engine-settings/experiments/2027-01-02-engine-settings)) showed that ours
does not favour conversations that go on from the cache, for two reasons:

- The cached part was taken off only for prompts longer than a chunk: 32,768 tokens on one Spark, 16,384 on two. A follow-up of 2,764 tokens with 2,756 in the cache counted as 2,764.
- The time was `tokens / 10,000`, the pace of four Sparks. One Spark needs 7 s for 1,150 tokens, not 0.1, so a later prompt could hardly ever pass.

## Change

The cached part never counts, and one and two Sparks have a small table of their own (`_PROMPT_ALONE_S`, measured 2 January). Three and more Sparks keep 10,000 tokens a second. A prompt can
still be passed only for as long as it could be prefilling itself, so none waits forever. vLLM's window has no such limit.

## One Spark

`waiting.py`, 8 seats, half of the requests with a cached beginning, seconds. Means; r11j and vLLM's window had two starts each:

| | r11j | vLLM's window of 16 | r11l (dgx4) |
|---|---:|---:|---:|
| **24 at once** (three rounds): first token, all | 52.9, 55.0 | 37.1, 38.4 | 37.4 |
| cached beginning | 52.5, 54.6 | 11.5, 12.9 | 12.4 |
| new | 53.4, 55.4 | 62.7, 63.9 | 62.4 |
| answer complete, all | 73.3, 75.6 | 65.5, 65.9 | 65.1 |
| everything over | 102.9, 105.7 | 111.6, 111.7 | 110.0 |
| **32, one a second:** first token, all | 57.5, 57.8 | 34.4, 36.3 | 46.0 |
| cached beginning | 54.8, 55.1 | 7.5, 9.0 | 31.9 |
| new | 60.2, 60.6 | 61.3, 63.6 | 60.2 |
| answer complete, all | 83.2, 82.5 | 59.5, 61.7 | 71.0 |
| everything over | 148.9, 149.6 | 144.0, 145.9 | 144.6 |

With requests that come one after the other nobody pays: new prompts wait as long as before, cached ones 42% less. In a burst the new ones wait 15% longer and the whole takes 5% longer, while the mean answer is
complete 13% sooner. The limit on passing costs part of the gain of vLLM's window, and is the reason why new prompts do not wait longer.

With free seats nothing changes: the order matters only for requests that wait.

## Tests

`test_shortest_prompt_first.py`: with the old code 9 of 17 fail, five of them only because the function for the time is new, and the four that check the order because the order was wrong. With this
one all pass; 190 tests of the scheduler passed.
